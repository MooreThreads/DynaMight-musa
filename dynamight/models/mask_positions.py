"""Refresh a point partition without losing its optimizer identities or moments."""
import torch


def _invalid(message):
    raise ValueError('DYNAMIGHT_MASK_OPTIMIZER_STATE: ' + message)


def _same(left, right):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (torch.is_tensor(left) and torch.is_tensor(right) and
                left.dtype == right.dtype and left.device == right.device and torch.equal(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _optimizer_plan(optimizers, old, old_indices, new, new_indices, points):
    """Validate and allocate all migration state before modifying any owner."""
    owners = []
    seen = set()
    for optimizer in optimizers:
        if id(optimizer) in seen:
            _invalid('duplicate optimizer')
        seen.add(id(optimizer))
        locations = [[], []]
        for group in optimizer.param_groups:
            for index, parameter in enumerate(group['params']):
                for side, previous in enumerate(old):
                    if parameter is previous:
                        locations[side].append((group, index))
        if not any(locations):
            continue
        if [len(items) for items in locations] != [1, 1]:
            _invalid('each owning optimizer must bind both partition parameters exactly once')
        owners.append((optimizer, locations))
    if len(owners) != 1:
        _invalid('membership change requires exactly one owning Adam optimizer')
    optimizer, locations = owners[0]
    if not isinstance(optimizer, torch.optim.Adam):
        _invalid('membership migration requires Adam')
    options = [{key:value for key,value in items[0][0].items() if key != 'params'} for items in locations]
    if not _same(*options):
        _invalid('partition optimizer options differ')
    states = [optimizer.state.get(parameter, {}) for parameter in old]
    if bool(states[0]) != bool(states[1]):
        _invalid('cannot merge initialized and lazy Adam cohorts')
    migrated = []
    if any(states):
        fields = {'exp_avg', 'exp_avg_sq'}
        if options[0].get('amsgrad', False):
            fields.add('max_exp_avg_sq')
        if any(set(state) != fields | {'step'} for state in states):
            _invalid('unrecognized Adam state layout')
        if not _same(states[0]['step'], states[1]['step']):
            _invalid('partition Adam steps differ')
        for state, parameter in zip(states, old):
            if not torch.is_tensor(state['step']) or state['step'].ndim != 0:
                _invalid('Adam step must be a scalar tensor')
            for name in fields:
                value = state[name]
                if (not torch.is_tensor(value) or value.shape != parameter.shape or
                        value.dtype != parameter.dtype or value.device != parameter.device):
                    _invalid('Adam moment shape, dtype or device mismatch')
        migrated = [dict(step=states[0]['step'].clone()) for _ in new]
        for name in fields:
            full = torch.empty((points, 3), dtype=old[0].dtype, device=old[0].device)
            for indices, state in zip(old_indices, states):
                full.index_copy_(0, indices.to(full.device), state[name])
            for state, indices in zip(migrated, new_indices):
                state[name] = full.index_select(0, indices.to(full.device))
    return optimizer, locations, migrated


def refresh_mask_positions(decoder, optimizers=()):
    """Retain objects for equal partitions; remap equal-age Adam cohorts on change.

    Coordinates and the 0.9 threshold follow the original mask sampling. Original
    point indices define moment identity; optimizer group order and options stay
    intact. Incompatible cohorts and incomplete partitions fail before mutation.
    """
    if decoder.mask is None:
        _invalid('mask is required')
    positions = decoder.model_positions
    points = positions.shape[0]
    if positions.shape != (decoder.n_points, 3):
        _invalid('model point layout changed')
    indices = (decoder.box_size * positions + decoder.box_size / 2).round().long().cpu()
    indices = indices.clamp(0, decoder.box_size - 1)
    sampled = decoder.mask[indices[:, 0], indices[:, 1], indices[:, 2]]
    active = sampled > 0.9
    inactive = sampled < 0.9
    if not bool(torch.isfinite(sampled).all()) or not bool((active | inactive).all()):
        _invalid('sampled mask is nonfinite or exactly 0.9, so the partition is incomplete')
    new_indices = (torch.where(active)[0], torch.where(inactive)[0])
    values = (positions[active.to(positions.device)].detach(), positions[inactive.to(positions.device)].detach())
    previous = getattr(decoder, 'active_indices', None)
    old = (getattr(decoder, 'unmasked_positions', None), getattr(decoder, 'masked_positions', None))
    if all(parameter is None or (isinstance(parameter, list) and not parameter) for parameter in old):
        if optimizers:
            _invalid('initial partition must precede optimizer creation')
        new = tuple(torch.nn.Parameter(value) for value in values)
        migration = None
    else:
        if (not torch.is_tensor(previous) or previous.ndim != 1 or previous.dtype != torch.long or
                not torch.equal(previous.cpu(), previous.cpu().unique(sorted=True)) or
                (previous.numel() and (int(previous.min()) < 0 or int(previous.max()) >= points))):
            _invalid('saved active point identities are invalid')
        previous_active = torch.zeros(points, dtype=torch.bool)
        previous_active[previous.cpu()] = True
        old_indices = (previous.cpu(), torch.where(~previous_active)[0])
        for parameter, identities in zip(old, old_indices):
            if (not isinstance(parameter, torch.nn.Parameter) or parameter.shape != (len(identities), 3) or
                    parameter.dtype != positions.dtype or parameter.device != positions.device):
                _invalid('saved partition parameters do not match point identities')
        if torch.equal(old_indices[0], new_indices[0].cpu()):
            # Original replacement cleared gradients. Keep that behavior without
            # replacing the objects or discarding their Adam history.
            with torch.no_grad():
                for parameter, value in zip(old, values):
                    parameter.copy_(value)
                    parameter.grad = None
            decoder.n_active_points = len(new_indices[0])
            decoder.active_indices = new_indices[0]
            return
        if not optimizers:
            _invalid('membership change requires its bound optimizer')
        new = tuple(torch.nn.Parameter(value, requires_grad=parameter.requires_grad)
                    for value, parameter in zip(values, old))
        migration = _optimizer_plan(tuple(optimizers), old, old_indices, new, new_indices, points)
    # All validation and moment allocations precede the first owner mutation.
    if migration is not None:
        optimizer, locations, states = migration
        for items, previous_parameter, parameter in zip(locations, old, new):
            group, index = items[0]
            group['params'][index] = parameter
            optimizer.state.pop(previous_parameter, None)
        for parameter, state in zip(new, states):
            optimizer.state[parameter] = state
    decoder.unmasked_positions, decoder.masked_positions = new
    decoder.n_active_points = len(new_indices[0])
    decoder.active_indices = new_indices[0]
