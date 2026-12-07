"""Validate completed checkpoint epochs without importing a tensor framework."""
from collections.abc import Mapping
from numbers import Integral


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'DYNAMIGHT_INVALID_EPOCH: {name} must be a nonnegative integer')
    return int(value)


def restore_training_epoch(checkpoint, total_epochs):
    """Return the next epoch, retaining the original absolute training limit.

    Current checkpoints save both a zero-based last epoch and a completed count.
    Legacy checkpoints may save only the last epoch. Accept either field alone,
    but require agreement when both exist. An exactly completed run has an empty
    remaining range; a checkpoint beyond the requested total is an error.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError('DYNAMIGHT_INVALID_EPOCH: checkpoint must be a mapping')
    total_epochs = _nonnegative_integer(total_epochs, 'total_epochs')
    if 'epoch' not in checkpoint and 'epochs_completed' not in checkpoint:
        raise ValueError('DYNAMIGHT_INVALID_EPOCH: missing epoch completion metadata')

    completed = None
    if 'epoch' in checkpoint:
        completed = _nonnegative_integer(checkpoint['epoch'], 'epoch') + 1
    if 'epochs_completed' in checkpoint:
        saved_completed = _nonnegative_integer(
            checkpoint['epochs_completed'], 'epochs_completed')
        if completed is not None and completed != saved_completed:
            raise ValueError('DYNAMIGHT_INVALID_EPOCH: epoch and epochs_completed disagree')
        completed = saved_completed
    if completed > total_epochs:
        raise ValueError('DYNAMIGHT_INVALID_EPOCH: checkpoint exceeds total_epochs')
    return completed
