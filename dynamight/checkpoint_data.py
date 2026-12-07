"""Explicit model binding and disjoint reconstruction particle halves."""
import torch


def load_checkpoint_cpu(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except RuntimeError as error:
        message = str(error)
        if 'musa' not in message or 'device string' not in message or hasattr(torch, 'musa'):
            raise
        # torch.device attributes are pickled independently of tensor storage.
        # Register their name, while keeping every tensor on the CPU at load.
        import torch_musa
        print('Registered MUSA checkpoint device metadata; loading tensors on CPU')
        return torch.load(path, map_location='cpu', weights_only=False)


def reconstruction_half_indices(checkpoint, particles):
    first = torch.as_tensor(checkpoint['indices_half1'], dtype=torch.long).cpu()
    validation = torch.as_tensor(checkpoint.get('indices_val', []), dtype=torch.long).cpu()
    second = checkpoint.get('indices_half2')
    if second is None:
        excluded = set(first.tolist()) | set(validation.tolist())
        second = [index for index in range(particles) if index not in excluded]
    second = torch.as_tensor(second, dtype=torch.long).cpu()
    groups = (first, second, validation)
    if any(group.ndim != 1 for group in groups):
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: expected one-dimensional particle indices')
    joined = torch.cat(groups)
    if (not len(first) or not len(second) or len(joined) != particles
            or not torch.equal(torch.sort(joined).values, torch.arange(particles))):
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: expected disjoint complete half1/half2/validation indices')
    # Match the upstream reconstruction protocol: each half receives half the
    # forward-training validation particles, so reconstruction uses every row.
    middle = len(validation) // 2
    return torch.cat((first, validation[:middle])), torch.cat((second, validation[middle:]))


def bind_model(model, device, dtype=None):
    model = model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    for module in model.modules():
        if hasattr(module, 'device'):
            module.device = device
    return model
