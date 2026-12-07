"""Restore the recorded output volume box without inferring lost fit state."""
from collections.abc import Mapping
from numbers import Integral


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(
            f'DYNAMIGHT_INVALID_VOLUME_BOX: {name} must be a positive integer')
    return int(value)


def restore_training_volume_box(checkpoint, box_size):
    """Return the saved output box for a compatible particle box.

    MAP fitting starts at the particle box and may repeatedly halve it after
    OOM, stopping at the existing <=16 reference-volume guard. The decoder's
    vol_box is reset before saving, so it cannot recover a missing gpu_box.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError('DYNAMIGHT_INVALID_VOLUME_BOX: checkpoint must be a mapping')
    current_box = _positive_integer(box_size, 'box_size')
    for name in ('box_size', 'gpu_box'):
        if name not in checkpoint:
            raise ValueError(
                f'DYNAMIGHT_INVALID_VOLUME_BOX: missing {name}; '
                'legacy output resolution cannot be inferred')
    saved_box = _positive_integer(checkpoint['box_size'], 'saved box_size')
    output_box = _positive_integer(checkpoint['gpu_box'], 'gpu_box')
    if saved_box != current_box:
        raise ValueError(
            'DYNAMIGHT_INVALID_VOLUME_BOX: saved box_size disagrees with input')
    reachable_box = current_box
    while reachable_box > output_box and reachable_box > 16:
        reachable_box //= 2
    if reachable_box != output_box:
        raise ValueError(
            'DYNAMIGHT_INVALID_VOLUME_BOX: gpu_box is not a supported fit size')
    return output_box
