"""Restore saved training poses without replacing live optimizer parameters."""
from collections.abc import Mapping

import torch


def restore_training_poses(checkpoint, angles, shifts):
    """Copy checkpoint poses into the two tensors already used by training.

    Validate both saved tensors before changing either destination. Keeping the
    existing Parameter objects preserves the optimizers' parameter references.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError('DYNAMIGHT_INVALID_POSES: checkpoint must be a mapping')
    state = checkpoint.get('poses_state_dict')
    if not isinstance(state, Mapping):
        raise ValueError('DYNAMIGHT_INVALID_POSES: missing poses_state_dict mapping')

    pairs = (('orientations', angles), ('translations', shifts))
    for name, target in pairs:
        saved = state.get(name)
        if not isinstance(saved, torch.Tensor) or not isinstance(target, torch.Tensor):
            raise ValueError(f'DYNAMIGHT_INVALID_POSES: {name} must be a tensor')
        if saved.shape != target.shape:
            raise ValueError(f'DYNAMIGHT_INVALID_POSES: {name} shape mismatch')
        if saved.dtype != target.dtype:
            raise ValueError(f'DYNAMIGHT_INVALID_POSES: {name} dtype mismatch')
        if (saved.layout != torch.strided or target.layout != torch.strided
                or saved.is_meta or target.is_meta):
            raise ValueError(f'DYNAMIGHT_INVALID_POSES: {name} requires materialized dense tensors')

    with torch.no_grad():
        angles.copy_(state['orientations'])
        shifts.copy_(state['translations'])

