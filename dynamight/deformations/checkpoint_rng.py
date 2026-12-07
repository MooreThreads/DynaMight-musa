"""Checkpoint the global streams used by single-device training."""
from collections.abc import Mapping
import copy
import importlib.metadata
import math
import os
import platform
import random

import numpy as np
import torch


_ENVIRONMENT = ('TORCH_RNG_ALIGN', 'TORCH_ARCH_MP_COUNT',
                'TORCH_ARCH_MAXTHREADS_PER_MP')
_ALIGNED_RNG_ENV = 'DYNAMIGHT_ALIGNED_RNG'
_ALIGNED_GENERATOR = None


def aligned_rng_enabled():
    value = os.environ.get(_ALIGNED_RNG_ENV, '').strip().lower()
    return value in ('1', 'true', 'yes', 'on')


def configure_aligned_rng(seed):
    global _ALIGNED_GENERATOR
    if not aligned_rng_enabled():
        _ALIGNED_GENERATOR = None
        return False
    if seed is None:
        _invalid('aligned RNG requires an explicit seed')
    _ALIGNED_GENERATOR = torch.Generator(device='cpu').manual_seed(int(seed) + 1000)
    return True


def capture_aligned_rng_state():
    if _ALIGNED_GENERATOR is None:
        return None
    return _ALIGNED_GENERATOR.get_state().clone()


def restore_aligned_rng_state(state):
    if state is None:
        return
    if _ALIGNED_GENERATOR is None:
        _invalid('aligned RNG state present but aligned mode is disabled')
    _ALIGNED_GENERATOR.set_state(state.detach().cpu())


def randn_like(tensor, **kwargs):
    if _ALIGNED_GENERATOR is None:
        return torch.randn_like(tensor, **kwargs)
    if tensor.layout != torch.strided:
        raise TypeError('aligned randn_like requires strided input')
    dtype = kwargs.pop('dtype', tensor.dtype)
    requires_grad = kwargs.pop('requires_grad', False)
    kwargs.pop('memory_format', None)
    kwargs.pop('pin_memory', None)
    if kwargs:
        raise TypeError(
            'unsupported aligned randn_like kwargs: ' +
            ','.join(sorted(kwargs))
        )
    noise = torch.randn(
        tensor.shape,
        generator=_ALIGNED_GENERATOR,
        dtype=dtype,
        device='cpu',
    ).to(tensor.device)
    if requires_grad:
        noise.requires_grad_()
    return noise


def _invalid(message):
    raise ValueError('DYNAMIGHT_INVALID_RNG: ' + message)


def _runtime():
    return {'python': platform.python_version(), 'numpy': str(np.__version__),
            'torch': str(torch.__version__),
            'torch_distribution': importlib.metadata.version('torch')}


def _same_metadata(saved, current):
    if type(saved) is not type(current):
        return False
    if isinstance(current, dict):
        return (set(saved) == set(current)
                and all(_same_metadata(saved[k], value) for k, value in current.items()))
    if isinstance(current, (list, tuple)):
        return (len(saved) == len(current)
                and all(_same_metadata(a, b) for a, b in zip(saved, current)))
    return saved == current


def _backend(device):
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError('DYNAMIGHT_INVALID_RNG: invalid device') from error
    if device.type == 'cpu':
        return torch.device('cpu'), None, {'type': 'cpu', 'index': None}
    if device.type not in ('cuda', 'musa'):
        _invalid('unsupported RNG backend ' + device.type)
    api = getattr(torch, device.type, None)
    if api is None or not api.is_available():
        _invalid(device.type + ' RNG backend is unavailable')
    index = device.index if device.index is not None else api.current_device()
    if index < 0 or index >= api.device_count():
        _invalid('invalid accelerator device index')
    device = torch.device(device.type, index)
    properties = api.get_device_properties(device)
    fingerprint = {}
    for name in ('major', 'minor', 'multi_processor_count',
                 'max_threads_per_multi_processor'):
        value = getattr(properties, name, None)
        if type(value) is int:
            fingerprint[name] = value
    descriptor = {'type': device.type, 'index': index,
                  'device_name': str(api.get_device_name(device)),
                  'properties': fingerprint}
    if device.type == 'musa':
        descriptor['distribution'] = importlib.metadata.version('torch_musa')
        descriptor['module_version'] = str(getattr(api, '__version__', 'unknown'))
        descriptor['rng_environment'] = {
            name: os.environ.get(name) for name in _ENVIRONMENT}
    return device, api, descriptor


def _host_bytes(value, device, label):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.uint8
            or value.layout != torch.strided or value.is_meta
            or value.ndim != 1 or not value.is_contiguous() or value.numel() == 0):
        _invalid(label + ' requires a materialized contiguous byte vector')
    if value.device.type != 'cpu' and value.device != device:
        _invalid(label + ' is on an incompatible device')
    # torch.load(map_location=device) also relocates the saved CPU RNG bytes.
    return value.detach().cpu().clone()


def _python_state(value):
    if (type(value) is not tuple or len(value) != 3 or type(value[0]) is not int
            or value[0] != 3 or type(value[1]) is not tuple or len(value[1]) != 625):
        _invalid('malformed Python RNG state')
    if (any(type(x) is not int or x < 0 or x > 0xffffffff for x in value[1][:-1])
            or type(value[1][-1]) is not int or not 0 <= value[1][-1] <= 624):
        _invalid('invalid Python RNG counters')
    if value[2] is not None and (type(value[2]) is not float or not math.isfinite(value[2])):
        _invalid('invalid Python Gaussian cache')
    try:
        isolated = random.Random(0)
        isolated.setstate(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('DYNAMIGHT_INVALID_RNG: Python generator rejected state') from error
    return value


def _numpy_state(value):
    if (type(value) is not tuple or len(value) != 5
            or type(value[0]) is not str or value[0] != 'MT19937'):
        _invalid('malformed NumPy RNG state')
    keys = value[1]
    if (not isinstance(keys, np.ndarray) or keys.dtype != np.dtype('uint32')
            or keys.shape != (624,) or type(value[2]) is not int
            or not 0 <= value[2] <= 624 or type(value[3]) is not int
            or value[3] not in (0, 1) or type(value[4]) is not float
            or not math.isfinite(value[4])):
        _invalid('invalid NumPy counters, keys or Gaussian cache')
    normalized = (value[0], keys.copy(), value[2], value[3], value[4])
    try:
        isolated = np.random.RandomState(0)
        isolated.set_state(normalized)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('DYNAMIGHT_INVALID_RNG: NumPy generator rejected state') from error
    return normalized


def _validate(schema, device, api, descriptor):
    if (not isinstance(schema, Mapping)
            or set(schema) != {'schema_version', 'runtime', 'python', 'numpy',
                               'torch_cpu', 'accelerator'}):
        _invalid('missing complete RNG state; legacy seeds cannot reconstruct streams')
    if type(schema['schema_version']) is not int or schema['schema_version'] != 1:
        _invalid('unsupported RNG schema version')
    if not _same_metadata(schema['runtime'], _runtime()):
        _invalid('RNG runtime versions disagree')
    saved = schema['accelerator']
    if (not isinstance(saved, Mapping) or set(saved) != set(descriptor) | {'state'}
            or not _same_metadata({k: v for k, v in saved.items() if k != 'state'}, descriptor)):
        _invalid('RNG backend, device or environment disagrees')
    normalized = {'python': _python_state(schema['python']),
                  'numpy': _numpy_state(schema['numpy']),
                  'torch_cpu': _host_bytes(schema['torch_cpu'], device, 'Torch CPU RNG')}
    try:
        torch.Generator(device='cpu').set_state(normalized['torch_cpu'])
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError('DYNAMIGHT_INVALID_RNG: CPU generator rejected state') from error
    if api is None:
        if saved['state'] is not None:
            _invalid('CPU profile cannot contain accelerator state')
        normalized['accelerator'] = None
    else:
        state = _host_bytes(saved['state'], device, 'accelerator RNG')
        try:
            torch.Generator(device=device).set_state(state)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError('DYNAMIGHT_INVALID_RNG: accelerator generator rejected state') from error
        normalized['accelerator'] = state
    return normalized


def _snapshot(device, api, descriptor):
    return {'schema_version': 1, 'runtime': _runtime(),
            'python': copy.deepcopy(random.getstate()),
            'numpy': copy.deepcopy(np.random.get_state()),
            'torch_cpu': torch.get_rng_state().clone(),
            'accelerator': {**descriptor, 'state': (
                _host_bytes(api.get_rng_state(device), device, 'accelerator RNG')
                if api is not None else None)}}


def capture_training_rng(device):
    """Capture parent-process global streams without drawing or reseeding.

    Independent split generators, DataLoader workers/cursors, other devices and
    other processes need separate state. This schema requires the recorded
    runtime versions and logical device/environment to match on restoration.
    """
    device, api, descriptor = _backend(device)
    return _snapshot(device, api, descriptor)


def _apply(states, device, api):
    random.setstate(states['python'])
    np.random.set_state(states['numpy'])
    torch.set_rng_state(states['torch_cpu'])
    if api is not None:
        api.set_rng_state(states['accelerator'], device)


def restore_training_rng(checkpoint, device):
    """Validate all streams before mutation and roll back an unexpected error."""
    if not isinstance(checkpoint, Mapping):
        _invalid('checkpoint must be a mapping')
    device, api, descriptor = _backend(device)
    normalized = _validate(checkpoint.get('training_rng_state'), device, api, descriptor)
    backup = _snapshot(device, api, descriptor)
    backup_states = {'python': backup['python'], 'numpy': backup['numpy'],
                     'torch_cpu': backup['torch_cpu'],
                     'accelerator': backup['accelerator']['state']}
    try:
        _apply(normalized, device, api)
    except Exception as error:
        try:
            _apply(backup_states, device, api)
        except Exception as rollback_error:
            raise RuntimeError('DYNAMIGHT_RNG_ROLLBACK_FAILED') from rollback_error
        raise ValueError('DYNAMIGHT_INVALID_RNG: RNG loader rejected validated state') from error
