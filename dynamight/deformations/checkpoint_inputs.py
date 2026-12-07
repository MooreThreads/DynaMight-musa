"""Validate saved training partitions without importing a tensor framework."""
from collections.abc import Mapping, Sequence
import math
from numbers import Real
from operator import index


def _indices(value, name, particles):
    # Tensor/array metadata may be on a device; tolist returns its saved order.
    if callable(getattr(value, 'tolist', None)):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: {name} must be one-dimensional integer indices')
    result = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: {name} contains a boolean index')
        try:
            particle = index(item)
        except TypeError as error:
            raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: {name} contains a noninteger index') from error
        if not 0 <= particle < particles:
            raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: {name} contains an out-of-range index')
        result.append(particle)
    if len(set(result)) != len(result):
        raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: {name} contains duplicate indices')
    return result


def _regularization(checkpoint, name):
    if name not in checkpoint:
        raise ValueError(f'DYNAMIGHT_INVALID_REGULARIZATION: missing {name}')
    value = checkpoint[name]
    scalar = value
    if not isinstance(value, Real) and getattr(value, 'ndim', None) == 0:
        if callable(getattr(value, 'item', None)):
            scalar = value.item()
    if isinstance(scalar, bool) or not isinstance(scalar, Real) or not math.isfinite(scalar):
        raise ValueError(f'DYNAMIGHT_INVALID_REGULARIZATION: {name} must be a finite real scalar')
    # Do not cast the saved parameter: preserve its precision, type and device.
    return value


def restore_training_inputs(checkpoint, particles):
    """Return saved ordered halves, validation rows and both regularizers.

    Training requires all three index fields. Reconstruction has a separate
    legacy complement/validation allocation policy, which does not apply here.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: checkpoint must be a mapping')
    if isinstance(particles, bool):
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: particle count must be a positive integer')
    try:
        particles = index(particles)
    except TypeError as error:
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: particle count must be a positive integer') from error
    if particles <= 0:
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: particle count must be a positive integer')
    names = ('indices_half1', 'indices_half2', 'indices_val')
    for name in names:
        if name not in checkpoint:
            raise ValueError(f'DYNAMIGHT_INVALID_PARTITIONS: missing {name}')
    first, second, validation = (_indices(checkpoint[name], name, particles) for name in names)
    if not first or not second:
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: both training halves must be nonempty')
    groups = [set(first), set(second), set(validation)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: saved half1/half2/validation indices overlap')
    # Unique, bounded, disjoint indices with this count cover the whole dataset.
    if sum(map(len, groups)) != particles:
        raise ValueError('DYNAMIGHT_INVALID_PARTITIONS: saved partitions do not cover the particle dataset')
    return (first, second, validation,
            _regularization(checkpoint, 'regularization_parameter_h1'),
            _regularization(checkpoint, 'regularization_parameter_h2'))
