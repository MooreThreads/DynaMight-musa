from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from typer import Option
import os
import sys
from ..musa_device import resolve_device
from ..checkpoint_data import reconstruction_half_indices, bind_model, load_checkpoint_cpu

from ..data.handlers.particle_image_preprocessor import \
    ParticleImagePreprocessor
from ..models.blocks import LinearBlock
from ..models.decoder import InverseDisplacementDecoder
from ..utils.utils_new import initialize_dataset, add_weight_decay_to_named_parameters
from ..data.dataloaders.relion import RelionDataset, abort_if_relion_abort, write_relion_job_exit_status, is_relion_abort
from ._optimize_single_epoch import optimize_epoch
from tqdm import tqdm
from .._cli import cli
import numpy as np


@cli.command()
def optimize_inverse_deformations(
    output_directory: Path,
    refinement_star_file: Optional[Path] = None,
    checkpoint_file: Optional[Path] = None,
    batch_size: int = Option(0),
    n_epochs: int = Option(50),
    gpu_id: Optional[int] = Option(0),
    preload_images: bool = Option(False),
    add_noise: bool = Option(False),
    particle_diameter: Optional[float] = Option(None),
    mask_soft_edge_width: int = Option(20),
    data_loader_threads: int = Option(4),
    save_deformations: bool = Option(False),
    pipeline_control=None,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    n_threads: int = 4
):
    try:
        device = resolve_device(device, gpu_id)
        if n_epochs < 1 or data_loader_threads < 0 or n_threads < 1:
            raise ValueError('DYNAMIGHT_INVALID_TRAINING_OPTIONS')
        torch.set_num_threads(n_threads)
        backward_deformations_directory = output_directory / 'inverse_deformations'
        backward_deformations_directory.mkdir(exist_ok=True, parents=True)
        forward_deformations_directory = output_directory / \
            'forward_deformations' / 'checkpoints'
        if not forward_deformations_directory.exists():
            raise NotADirectoryError(
                f'{forward_deformations_directory} does not exist. Please run dynamight optimize-deformations or use a checkpoint file')
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if device.type == 'musa':
                torch.musa.manual_seed_all(seed)
        print(f'Resolved inverse device: {device}')
        if checkpoint_file is None:
            checkpoint_file = forward_deformations_directory / 'checkpoint_final.pth'

        checkpoint = load_checkpoint_cpu(checkpoint_file)

        if refinement_star_file == None:
            refinement_star_file = checkpoint['refinement_directory']

        encoder_half1 = checkpoint['encoder_half1']
        encoder_half2 = checkpoint['encoder_half2']
        decoder_half1 = checkpoint['decoder_half1']
        decoder_half2 = checkpoint['decoder_half2']
        if batch_size == 0:
            batch_size = checkpoint['batch_size']
        else:
            batch_size = batch_size
        poses = checkpoint['poses']

        encoder_half1.load_state_dict(checkpoint['encoder_half1_state_dict'])
        encoder_half2.load_state_dict(checkpoint['encoder_half2_state_dict'])
        decoder_half1.load_state_dict(checkpoint['decoder_half1_state_dict'])
        decoder_half2.load_state_dict(checkpoint['decoder_half2_state_dict'])

        decoder_half1.mask = None
        decoder_half2.mask = None

        n_points = decoder_half1.n_points

        points = decoder_half1.model_positions.detach().cpu()
        points = torch.tensor(points)

        decoder_half1.p2i.device = device
        decoder_half2.p2i.device = device
        decoder_half1.projector.device = device
        decoder_half2.projector.device = device
        decoder_half1.image_smoother.device = device
        decoder_half2.image_smoother.device = device
        decoder_half1.p2v.device = device
        decoder_half2.p2v.device = device
        decoder_half1.device = device
        decoder_half2.device = device
        decoder_half1.to(device)
        decoder_half2.to(device)

        encoder_half1.to(device)
        encoder_half2.to(device)

        encoder_half1 = bind_model(encoder_half1, device)
        encoder_half2 = bind_model(encoder_half2, device)
        poses = poses.to(device)
        if batch_size < 2:
            raise ValueError('DYNAMIGHT_INVALID_BATCH_SIZE')
        latent_dim = encoder_half1.latent_dim

        relion_dataset = RelionDataset(
            path=refinement_star_file,
            circular_mask_thickness=mask_soft_edge_width,
            particle_diameter=particle_diameter,
        )
        particle_dataset = relion_dataset.make_particle_dataset()
        diameter_ang = relion_dataset.particle_diameter
        box_size = relion_dataset.box_size
        ang_pix = relion_dataset.pixel_spacing_angstroms

        if preload_images:
            particle_dataset.preload_images()

        inds_half1, inds_half2 = reconstruction_half_indices(checkpoint, len(particle_dataset))

        dataset_half1 = torch.utils.data.Subset(particle_dataset, inds_half1)
        dataset_half2 = torch.utils.data.Subset(particle_dataset, inds_half2)

        data_loader_half1 = DataLoader(
            dataset=dataset_half1,
            batch_size=batch_size,
            num_workers=data_loader_threads,
            shuffle=True,
            pin_memory=device.type == 'cuda'
        )
        data_loader_half2 = DataLoader(
            dataset=dataset_half2,
            batch_size=batch_size,
            num_workers=data_loader_threads,
            shuffle=True,
            pin_memory=device.type == 'cuda'
        )

        batch = next(iter(data_loader_half1))
        data_preprocessor = ParticleImagePreprocessor()
        data_preprocessor.initialize_from_stack(
            stack=batch["image"],
            circular_mask_radius=diameter_ang / (2 * ang_pix),
            circular_mask_thickness=mask_soft_edge_width / ang_pix
        )

        n_points = int(decoder_half1.model_positions.shape[0])
        if seed is not None:
            # Keep CPU parameter initialization independent of checkpoint backend
            # registration and other optional imports.
            torch.manual_seed(seed)
        inv_half1 = InverseDisplacementDecoder(device, latent_dim, n_points, 6, 96,
                                               LinearBlock, 6, box_size).to(device)
        inv_half2 = InverseDisplacementDecoder(device, latent_dim, n_points, 6, 96,
                                               LinearBlock, 6, box_size).to(device)
        inv_half1_params = list(inv_half1.parameters())
        inv_half2_params = list(inv_half2.parameters())
        inv_half1_params = add_weight_decay_to_named_parameters(
            inv_half1, weight_decay=0.0001)
        inv_half2_params = add_weight_decay_to_named_parameters(
            inv_half2, weight_decay=0.0001)
        learning_rate_h1 = 5e-4
        learning_rate_h2 = 5e-4
        inv_half1_optimizer = torch.optim.Adam(
            inv_half1_params, lr=learning_rate_h1)
        inv_half2_optimizer = torch.optim.Adam(
            inv_half2_params, lr=learning_rate_h2)

        N_inv = n_epochs

        latent_space = torch.zeros(len(particle_dataset), latent_dim)
        if save_deformations == True:
            deformed_positions_h1 = torch.zeros(
                len(particle_dataset), n_points, 3)
            deformed_positions_h2 = torch.zeros(
                len(particle_dataset), n_points, 3)
        else:
            deformed_positions_h1 = 0
            deformed_positions_h2 = 0
        loss_list_half1 = []
        loss_list_half2 = []

        for epoch in tqdm(range(N_inv), file=sys.stdout):

            inv_loss_h1, latent_space, deformed_positions_h1 = optimize_epoch(
                encoder_half1,
                decoder_half1,
                inv_half1,
                inv_half1_optimizer,
                data_loader_half1,
                poses,
                data_preprocessor,
                epoch,
                add_noise,
                latent_space,
                deformed_positions_h1,
                save_deformations=save_deformations
            )

            inv_loss_h2, latent_space, deformed_positions_h2 = optimize_epoch(
                encoder_half2,
                decoder_half2,
                inv_half2,
                inv_half2_optimizer,
                data_loader_half2,
                poses,
                data_preprocessor,
                epoch,
                add_noise,
                latent_space,
                deformed_positions_h2,
                save_deformations=save_deformations
            )

            abort_if_relion_abort(output_directory)

            if len(loss_list_half1) > 3:
                if torch.mean(torch.tensor(loss_list_half1[-3:])) < inv_loss_h1:
                    learning_rate_h1 = learning_rate_h1/2
                    for g in inv_half1_optimizer.param_groups:
                        g['lr'] = learning_rate_h1
                    print('learning rate for half1 halved to:', learning_rate_h1)

            if len(loss_list_half2) > 3:
                if torch.mean(torch.tensor(loss_list_half2[-3:])) < inv_loss_h2:
                    learning_rate_h2 = learning_rate_h2/2
                    for g in inv_half2_optimizer.param_groups:
                        g['lr'] = learning_rate_h2
                    print('learning rate for half2 halved to:', learning_rate_h2)

            loss_list_half1.append(inv_loss_h1)
            loss_list_half2.append(inv_loss_h2)
            if epoch % 20 == 0:
                print('Inversion loss for half 1 at iteration', epoch, inv_loss_h1)
                print('Inversion loss for half 2 at iteration', epoch, inv_loss_h2)
                checkpoint = {'inv_half1': inv_half1, 'inv_half2': inv_half2,
                              'inv_half1_state_dict': inv_half1.state_dict(),
                              'inv_half2_state_dict': inv_half2.state_dict()}
                torch.save(checkpoint, str(output_directory) +
                           '/inverse_deformations/inv_chkpt_' + str(epoch).zfill(3) + '.pth')

        checkpoint = {'inv_half1': inv_half1, 'inv_half2': inv_half2,
                      'inv_half1_state_dict': inv_half1.state_dict(),
                      'inv_half2_state_dict': inv_half2.state_dict(),
                      'optimizer_half1': inv_half1_optimizer.state_dict(),
                      'optimizer_half2': inv_half2_optimizer.state_dict(),
                      'epochs_completed': N_inv, 'device': str(device), 'seed': seed,
                      'indices_half1': inds_half1, 'indices_half2': inds_half2,
                      'loss_history_half1': loss_list_half1,
                      'loss_history_half2': loss_list_half2}
        torch.save(checkpoint, str(output_directory) +
                   '/inverse_deformations/inv_chkpt.pth')

        write_relion_job_exit_status(
            output_directory, 'SUCCESS', pipeline_control)
    except Exception as e:
        print(e)
        if is_relion_abort(output_directory) == False:
            write_relion_job_exit_status(
                output_directory, 'FAILURE', pipeline_control)
        raise
