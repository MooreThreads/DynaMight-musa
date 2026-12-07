"""State for successful exhausted epochs with ordinary nonpersistent loaders.

Image contents and arbitrary mid-epoch/worker cursors are outside this schema.
Dataset metadata, backing order, calibration values and loader policy are bound;
the caller restores the separately saved parent RNG after initialization.
"""
import copy
import hashlib
import importlib.metadata
import json
import multiprocessing
import operator
from pathlib import Path
import platform

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, Subset
from torch.utils.data._utils.collate import default_collate

_ROLES = ('half1', 'half2', 'validation')
_KEYS = {'version', 'boundary', 'epochs_completed', 'runtime', 'dataset_metadata',
         'indices', 'policy', 'calibration'}


def _invalid(message):
    raise ValueError('DYNAMIGHT_INVALID_LOADER_STATE: ' + message)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        _invalid(name + ' must be an integer')
    try:
        value = operator.index(value)
    except TypeError:
        _invalid(name + ' must be an integer')
    if value < minimum:
        _invalid(name + ' is out of range')
    return int(value)


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        _invalid(name + ' has missing or unknown fields')


def _ids(value, name, limit, *, transport=False):
    if transport and isinstance(value, torch.Tensor):
        if (value.ndim != 1 or value.layout != torch.strided or value.is_meta
                or value.dtype not in (torch.int32, torch.int64)):
            _invalid(name + ' requires a dense integer vector')
        value = value.detach().cpu().tolist()
    elif transport and isinstance(value, (np.ndarray, range, tuple)):
        value = list(value)
    if type(value) is not list:
        _invalid(name + ' must be a list of indices')
    result = [_integer(item, name) for item in value]
    if any(item >= limit for item in result):
        _invalid(name + ' contains an out-of-range index')
    return result


def _partitions(value, size, *, transport=False):
    _keys(value, _ROLES, 'indices')
    result = {role: _ids(value[role], role, size, transport=transport) for role in _ROLES}
    flat = [item for role in _ROLES for item in result[role]]
    if any(not result[role] for role in _ROLES) or len(flat) != size or set(flat) != set(range(size)):
        _invalid('partitions must be nonempty, disjoint and cover the dataset once')
    return result


def _runtime():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'torch': str(torch.__version__), 'torch_distribution': importlib.metadata.version('torch')}


def _metadata(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            _invalid('object arrays are unsupported dataset metadata')
        return ['array', value.dtype.str, list(value.shape), hashlib.sha256(value.tobytes(order='C')).hexdigest()]
    if isinstance(value, np.generic):
        return ['scalar', value.dtype.str, value.tobytes().hex()]
    if isinstance(value, Path):
        return ['path', str(value)]
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            _invalid('dataset metadata keys must be strings')
        return {key: _metadata(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_metadata(item) for item in value]
    if type(value) is float:
        return ['float', value.hex()]
    if value is None or type(value) in (str, int, bool):
        return value
    _invalid('unsupported dataset metadata value')


def _dataset_identity(dataset):
    if not callable(getattr(dataset, 'get_state_dict', None)):
        _invalid('dataset does not export stable metadata')
    metadata = _metadata(dataset.get_state_dict())
    return {'class': type(dataset).__module__ + '.' + type(dataset).__qualname__,
            'size': len(dataset),
            'sha256': hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}


def _backing(dataset, base):
    positions = list(range(len(dataset)))
    while isinstance(dataset, Subset):
        indices = _ids(dataset.indices, 'Subset', len(dataset.dataset), transport=True)
        positions = [indices[item] for item in positions]
        dataset = dataset.dataset
    if dataset is not base:
        _invalid('all loaders must share the same base dataset')
    return positions


def _policy(batch_size, workers):
    return {'batch_size': _integer(batch_size, 'batch_size', 1),
            'num_workers': _integer(workers, 'n_workers'), 'pin_memory': True,
            'pin_memory_device': '', 'drop_last': False, 'prefetch_factor': 2 if workers else None,
            'persistent_workers': False, 'in_order': True, 'timeout': 0,
            'context': multiprocessing.get_context().get_start_method(),
            'generator': None, 'worker_init_fn': None, 'sampler': 'RandomSampler',
            'sampler_generator': None, 'replacement': False, 'collate': 'default_collate'}


def _describe(dataset, loaders):
    _keys(loaders, _ROLES, 'loaders')
    indices, common = {}, None
    for role in _ROLES:
        loader = loaders[role]
        if (type(loader) is not DataLoader or type(loader.sampler) is not RandomSampler
                or type(loader.batch_sampler) is not BatchSampler or loader.collate_fn is not default_collate
                or loader.generator is not None or loader.sampler.generator is not None
                or loader.worker_init_fn is not None or loader.multiprocessing_context is not None
                or loader.sampler.replacement or loader.sampler.num_samples != len(loader.dataset)):
            _invalid('unsupported loader/sampler/generator policy for ' + role)
        expected = _policy(loader.batch_size, loader.num_workers)
        actual = {key: getattr(loader, key) for key in ('batch_size', 'num_workers', 'pin_memory',
            'pin_memory_device', 'drop_last', 'prefetch_factor', 'persistent_workers', 'in_order', 'timeout')}
        if actual != {key: expected[key] for key in actual}:
            _invalid('unsupported loader configuration for ' + role)
        if common is not None and expected != common:
            _invalid('loader roles disagree on effective configuration')
        common = expected
        indices[role] = _backing(loader.dataset, dataset)
    return _partitions(indices, len(dataset)), common


def _calibration(value, indices, *, transport=False):
    _keys(value, ('half1', 'half2'), 'calibration')
    result = {}
    for role in ('half1', 'half2'):
        vector = value[role]
        if transport and (not isinstance(vector, torch.Tensor) or vector.dtype != torch.int64):
            _invalid('calibration requires original int64 tensors')
        vector = _ids(vector, 'calibration ' + role, len(indices[role]), transport=transport)
        if len(vector) != round(len(indices[role]) * 0.1):
            _invalid('calibration count disagrees with the original policy')
        result[role] = vector  # randint samples with replacement; duplicates are valid.
    return result


def capture_training_loader_state(dataset, loaders, calibration_half1, calibration_half2, epochs_completed):
    indices, policy = _describe(dataset, loaders)
    return {'version': 1, 'boundary': 'completed_epoch',
            'epochs_completed': _integer(epochs_completed, 'epochs_completed', 1),
            'runtime': _runtime(), 'dataset_metadata': _dataset_identity(dataset),
            'indices': indices, 'policy': policy,
            'calibration': _calibration({'half1': calibration_half1, 'half2': calibration_half2}, indices, transport=True)}


def restore_training_loader_state(checkpoint, dataset, n_workers):
    if type(checkpoint) is not dict or 'training_loader_state' not in checkpoint:
        _invalid('missing versioned loader state; legacy traversal order cannot be inferred')
    state = checkpoint['training_loader_state']
    _keys(state, _KEYS, 'training_loader_state')
    if type(state['version']) is not int or state['version'] != 1 or state['boundary'] != 'completed_epoch':
        _invalid('unsupported version or checkpoint boundary')
    completed = _integer(state['epochs_completed'], 'epochs_completed', 1)
    if completed != _integer(checkpoint.get('epochs_completed'), 'checkpoint epochs_completed', 1):
        _invalid('checkpoint boundary disagrees with loader state')
    if state['runtime'] != _runtime() or state['dataset_metadata'] != _dataset_identity(dataset):
        _invalid('runtime or dataset metadata mismatch')
    indices = _partitions(state['indices'], len(dataset))
    legacy = _partitions({role: checkpoint.get(key) for role, key in
        zip(_ROLES, ('indices_half1', 'indices_half2', 'indices_val'))}, len(dataset), transport=True)
    if any(set(indices[role]) != set(legacy[role]) for role in _ROLES):
        _invalid('legacy partition membership disagrees with canonical order')
    batch = _integer(checkpoint.get('batch_size'), 'checkpoint batch_size', 1)
    policy = _policy(batch, _integer(n_workers, 'n_workers'))
    _keys(state['policy'], policy, 'policy')
    # JSON-style strict types prevent bool==int from accepting corrupt fields.
    if any(type(state['policy'][key]) is not type(value) or state['policy'][key] != value for key, value in policy.items()):
        _invalid('saved loader policy or n_workers is incompatible')
    calibration = _calibration(state['calibration'], indices)
    result = copy.deepcopy(state)
    result.update(indices=indices, policy=policy, calibration=calibration)
    return result


def validate_training_loaders(state, dataset, loaders):
    """Check the actual constructors before the first resumed iterator is used."""
    indices, policy = _describe(dataset, loaders)
    if indices != state['indices'] or policy != state['policy']:
        _invalid('constructed loaders disagree with the validated checkpoint')
