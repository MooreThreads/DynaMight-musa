"""Versioned phase, loss-history and terminal state for exhausted epochs."""
import copy
import enum
import math
import operator
import platform
from typing import Mapping

import numpy as np
import torch

STATE_VERSION = 1
BOUNDARY = 'completed_epoch'
SCALAR_FIELDS = (
    'finalizing', 'final', 'finalization_epochs', 'old_loss_half1',
    'old2_loss_half1', 'old_loss_half2', 'old2_loss_half2', 'nosub_ind_h1',
    'nosub_ind_h2', 'consensus_update_rate_h1', 'consensus_update_rate_h2',
    'consensus_update_rate', 'regularization_factor_h1',
    'regularization_factor_h2', 'reg_fixed_h1', 'reg_fixed_h2',
)
ENUM_FIELDS = ('regularization_mode_half1', 'regularization_mode_half2')
TENSOR_FIELDS = ('Sig', 'data_normalization_mask')
CONFIG_FIELDS = (
    'n_epochs', 'n_warmup_epochs', 'consensus_update_rate',
    'consensus_update_decay', 'regularization_factor', 'apply_bfactor',
    'use_data_normalization', 'kld_factor', 'initialization_mode',
    'regularization_mode_half1', 'regularization_mode_half2',
)
REQUIRED_KEYS = {
    'version', 'boundary', 'epoch', 'next_epoch', 'configuration',
    'scalars', 'enums', 'tensors', 'post_save',
}


def _invalid(message):
    raise ValueError('DYNAMIGHT_INVALID_PHASE_STATE: ' + message)


def _index(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        _invalid(name + ' must be an integer')
    try:
        value = operator.index(value)
    except TypeError:
        _invalid(name + ' must be an integer')
    if value < minimum:
        _invalid(name + ' is out of range')
    return int(value)


def _strict_mapping(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        _invalid(name + ' has missing or unknown fields')


def _enum(value, name):
    if not isinstance(value, enum.Enum):
        _invalid(name + ' must be an Enum')
    return {'module': type(value).__module__, 'class': type(value).__qualname__,
            'name': value.name, 'value': value.value}


def _enum_restore(value, expected, name):
    if type(value) is not dict or set(value) != {'module', 'class', 'name', 'value'}:
        _invalid(name + ' has an invalid enum record')
    if (value['module'], value['class']) != (type(expected).__module__, type(expected).__qualname__):
        _invalid(name + ' enum type mismatch')
    try:
        restored = type(expected)[value['name']]
    except (KeyError, TypeError):
        _invalid(name + ' enum member mismatch')
    if restored.value != value['value']:
        _invalid(name + ' enum value mismatch')
    return restored


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            _invalid(name + ' must be finite')
        return value
    _invalid(name + ' must be a scalar')


def _same_scalar(actual, expected, name):
    if type(actual) is not type(expected) or actual != expected:
        _invalid(name + ' disagrees with the current run')


def _tensor_snapshot(value, name):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_meta:
        _invalid(name + ' must be a dense tensor')
    return {
        'dtype': str(value.dtype), 'shape': tuple(value.shape),
        'layout': str(value.layout), 'device': str(value.device),
        'requires_grad': bool(value.requires_grad),
        'value': value.detach().to(device='cpu').clone(),
    }


def _tensor_restore(record, expected, device, name):
    if type(record) is not dict or set(record) != {
            'dtype', 'shape', 'layout', 'device', 'requires_grad', 'value'}:
        _invalid(name + ' has an invalid tensor record')
    value = record['value']
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_meta
            or str(value.dtype) != record['dtype'] or tuple(value.shape) != tuple(record['shape'])
            or record['layout'] != 'torch.strided' or type(record['requires_grad']) is not bool):
        _invalid(name + ' tensor metadata does not match its value')
    if not isinstance(expected, torch.Tensor) or expected.layout != torch.strided or expected.is_meta:
        _invalid(name + ' current tensor is invalid')
    if str(expected.dtype) != record['dtype'] or tuple(expected.shape) != tuple(record['shape']):
        _invalid(name + ' tensor shape or dtype mismatch')
    if str(device) != str(expected.device):
        _invalid(name + ' current device disagrees with the target')
    restored = value.to(device=device).clone()
    restored.requires_grad_(record['requires_grad'])
    return restored


def _configuration(configuration):
    _strict_mapping(configuration, CONFIG_FIELDS, 'configuration')
    encoded = {}
    for name in CONFIG_FIELDS:
        value = configuration[name]
        encoded[name] = _enum(value, name) if isinstance(value, enum.Enum) else _scalar(value, name)
    return encoded


def _configuration_restore(saved, expected):
    expected_encoded = _configuration(expected)
    _strict_mapping(saved, CONFIG_FIELDS, 'configuration')
    for name in CONFIG_FIELDS:
        if isinstance(expected[name], enum.Enum):
            _enum_restore(saved[name], expected[name], name)
        else:
            if type(saved[name]) is not type(expected_encoded[name]) or saved[name] != expected_encoded[name]:
                _invalid(name + ' configuration mismatch')


def capture_training_phase_state(state, configuration, epoch, n_epochs):
    """Capture state immediately before ``torch.save`` and encode its tail."""
    if type(state) is not dict:
        _invalid('state must be a mapping')
    _strict_mapping(state, set(SCALAR_FIELDS) | set(ENUM_FIELDS) | set(TENSOR_FIELDS) | {'update_epochs'}, 'state')
    epoch = _index(epoch, 'epoch')
    n_epochs = _index(n_epochs, 'n_epochs', 1)
    scalars = {name: _scalar(state[name], name) for name in SCALAR_FIELDS}
    enums = {name: _enum(state[name], name) for name in ENUM_FIELDS}
    tensors = {name: _tensor_snapshot(state[name], name) for name in TENSOR_FIELDS}
    optional = {}
    if state['update_epochs'] is not None:
        optional['update_epochs'] = _index(state['update_epochs'], 'update_epochs')
    rates = {
        name: 0.0 if epoch > n_epochs else scalars[name]
        for name in ('consensus_update_rate_h1', 'consensus_update_rate_h2', 'consensus_update_rate')
    }
    terminal = scalars['final'] > scalars['finalization_epochs']
    return {
        'version': STATE_VERSION, 'boundary': BOUNDARY, 'epoch': epoch,
        'next_epoch': epoch + 1, 'configuration': _configuration(configuration),
        'scalars': scalars, 'enums': enums, 'tensors': tensors,
        'optional': optional,
        'post_save': {'rates': rates, 'terminal': bool(terminal), 'next_epoch': epoch + 1},
    }


def restore_training_phase_state(checkpoint, expected, device, expected_tensors=None, n_workers=None):
    """Validate and decode state before any phase or loss consumer runs."""
    if type(checkpoint) is not dict or 'training_phase_state' not in checkpoint:
        _invalid('missing versioned phase state; hidden history cannot be inferred')
    state = checkpoint['training_phase_state']
    _strict_mapping(state, REQUIRED_KEYS | {'optional'}, 'training_phase_state')
    if type(state['version']) is not int or state['version'] != STATE_VERSION or state['boundary'] != BOUNDARY:
        _invalid('unsupported phase state version or boundary')
    epoch = _index(state['epoch'], 'epoch')
    if _index(state['next_epoch'], 'next_epoch') != epoch + 1:
        _invalid('next_epoch disagrees with epoch')
    _configuration_restore(state['configuration'], expected)
    _strict_mapping(state['scalars'], SCALAR_FIELDS, 'scalars')
    scalars = {name: _scalar(state['scalars'][name], name) for name in SCALAR_FIELDS}
    _strict_mapping(state['enums'], ENUM_FIELDS, 'enums')
    enums = {name: _enum_restore(state['enums'][name], expected[name], name) for name in ENUM_FIELDS}
    _strict_mapping(state['tensors'], TENSOR_FIELDS, 'tensors')
    if type(expected_tensors) is not dict or set(expected_tensors) != set(TENSOR_FIELDS):
        _invalid('current tensors must be supplied for every saved tensor')
    tensors = {name: _tensor_restore(state['tensors'][name], expected_tensors[name], device, name)
               for name in TENSOR_FIELDS}
    if type(state['optional']) is not dict or set(state['optional']) - {'update_epochs'}:
        _invalid('optional state has unknown fields')
    update_epochs = None
    if 'update_epochs' in state['optional']:
        update_epochs = _index(state['optional']['update_epochs'], 'update_epochs')
        if not scalars['finalizing']:
            _invalid('update_epochs is present before finalization')
    post = state['post_save']
    _strict_mapping(post, {'rates', 'terminal', 'next_epoch'}, 'post_save')
    if type(post['terminal']) is not bool or _index(post['next_epoch'], 'post_save.next_epoch') != epoch + 1:
        _invalid('post-save boundary is inconsistent')
    _strict_mapping(post['rates'], {'consensus_update_rate_h1', 'consensus_update_rate_h2', 'consensus_update_rate'}, 'post_save.rates')
    rates = {name: _scalar(post['rates'][name], 'post_save.' + name) for name in post['rates']}
    if any(value < 0 for value in rates.values()):
        _invalid('post-save rates must be nonnegative')
    result = {**scalars, **enums, **tensors, 'update_epochs': update_epochs,
              'next_epoch': epoch + 1, 'training_complete': post['terminal']}
    result.update(rates)
    return result
