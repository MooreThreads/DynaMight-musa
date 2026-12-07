"""Complete, role-bound checkpoints for the ten live training Adam optimizers."""
import copy
from collections.abc import Mapping
from numbers import Integral, Real
import math

import torch


TRAINING_OPTIMIZER_NAMES = (
    'enc_half1_optimizer', 'enc_half2_optimizer',
    'dec_half1_optimizer', 'dec_half2_optimizer',
    'physical_parameter_optimizer_half1', 'physical_parameter_optimizer_half2',
    'baseline_parameter_optimizer_half1', 'baseline_parameter_optimizer_half2',
    'angles_op', 'shifts_op',
)
_METADATA = 'parameter_metadata'


def _invalid(message):
    raise ValueError('DYNAMIGHT_INVALID_OPTIMIZERS: ' + message)


def training_parameter_map(encoder_half1, encoder_half2, decoder_half1,
                           decoder_half2, angles, shifts):
    """Use model-qualified parameter names, including the two live pose tensors."""
    result = {}
    for prefix, model in (('encoder_half1', encoder_half1),
                          ('encoder_half2', encoder_half2),
                          ('decoder_half1', decoder_half1),
                          ('decoder_half2', decoder_half2)):
        for name, parameter in model.named_parameters():
            result[prefix + '.' + name] = parameter
    result.update(angles=angles, shifts=shifts)
    return result


def _bindings(optimizers, parameters):
    if not isinstance(optimizers, Mapping) or set(optimizers) != set(TRAINING_OPTIMIZER_NAMES):
        _invalid('all ten named optimizers are required')
    if len({id(value) for value in optimizers.values()}) != len(TRAINING_OPTIMIZER_NAMES):
        _invalid('optimizer roles must not alias one instance')
    if not isinstance(parameters, Mapping):
        _invalid('named parameters must be a mapping')
    reverse = {}
    for name, parameter in parameters.items():
        if not isinstance(name, str) or not isinstance(parameter, torch.nn.Parameter):
            _invalid('named parameters must contain Parameters')
        if id(parameter) in reverse:
            _invalid('one Parameter has multiple model-qualified names')
        reverse[id(parameter)] = name
    result = {}
    for role in TRAINING_OPTIMIZER_NAMES:
        optimizer = optimizers[role]
        if type(optimizer) is not torch.optim.Adam:
            _invalid(role + ' requires the training Adam class')
        if role.startswith('enc_'):
            owner = 'encoder_half' + ('1' if 'half1' in role else '2') + '.'
        elif role in ('angles_op', 'shifts_op'):
            owner = 'angles' if role == 'angles_op' else 'shifts'
        else:
            owner = 'decoder_half' + ('1' if 'half1' in role else '2') + '.'
        groups, seen = [], set()
        for group in optimizer.param_groups:
            metadata = []
            for parameter in group['params']:
                name = reverse.get(id(parameter))
                if name is None or (name != owner if owner in ('angles', 'shifts')
                                    else not name.startswith(owner)):
                    _invalid(role + ' has an unknown or wrong-owner parameter')
                if id(parameter) in seen:
                    _invalid(role + ' repeats a Parameter')
                seen.add(id(parameter))
                metadata.append({'name': name, 'shape': list(parameter.shape),
                                 'dtype': str(parameter.dtype)})
            groups.append(metadata)
        result[role] = groups
    return result


def _real(value, name, upper=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        _invalid(name + ' must be a finite nonnegative scalar')
    if upper is not None and value >= upper:
        _invalid(name + ' is outside the optimizer range')


def _group_options(saved, current, role):
    if set(saved) != set(current) | {_METADATA}:
        _invalid(role + ' has incompatible parameter-group options')
    for name in ('lr', 'eps', 'weight_decay'):
        _real(saved[name], role + '.' + name)
    betas = saved['betas']
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        _invalid(role + ' has invalid betas')
    for beta in betas:
        _real(beta, role + '.betas', upper=1)
    for name in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'decoupled_weight_decay'):
        if name in saved and not isinstance(saved[name], bool):
            _invalid(role + '.' + name + ' must be bool')
    for name in ('foreach', 'fused'):
        if name in saved and saved[name] is not None and not isinstance(saved[name], bool):
            _invalid(role + '.' + name + ' must be bool or None')


def _validate(schema, optimizers, parameters, bindings, build_loads=True):
    if not isinstance(schema, Mapping) or set(schema) != {'schema_version', 'optimizers'}:
        _invalid('missing or malformed complete optimizer schema; legacy partial states cannot be inferred')
    if type(schema['schema_version']) is not int or schema['schema_version'] != 1:
        _invalid('unsupported optimizer schema version')
    saved = schema['optimizers']
    if not isinstance(saved, Mapping) or set(saved) != set(TRAINING_OPTIMIZER_NAMES):
        _invalid('checkpoint must contain all ten optimizer roles')
    state_ids, loads = set(), {}
    for role in TRAINING_OPTIMIZER_NAMES:
        entry, optimizer = saved[role], optimizers[role]
        if not isinstance(entry, Mapping) or set(entry) != {'optimizer_class', 'initialized_parameters', 'state_dict'}:
            _invalid(role + ' has malformed state metadata')
        expected_class = type(optimizer).__module__ + '.' + type(optimizer).__qualname__
        if entry['optimizer_class'] != expected_class:
            _invalid(role + ' has a different optimizer class')
        state = entry['state_dict']
        if not isinstance(state, Mapping) or set(state) != {'state', 'param_groups'}:
            _invalid(role + ' has malformed state_dict')
        if id(state) in state_ids:
            _invalid('state_dict objects alias across optimizer roles')
        state_ids.add(id(state))
        groups = state['param_groups']
        if not isinstance(groups, list) or len(groups) != len(optimizer.param_groups):
            _invalid(role + ' has a different parameter-group count')
        ids, parameter_names, amsgrad = [], {}, {}
        for group_index, (group, current) in enumerate(zip(groups, optimizer.param_groups)):
            if not isinstance(group, Mapping):
                _invalid(role + ' has an invalid parameter group')
            _group_options(group, current, role)
            if group[_METADATA] != bindings[role][group_index]:
                _invalid(role + ' has wrong parameter names, order, shapes or dtypes')
            group_ids = group['params']
            if not isinstance(group_ids, list) or len(group_ids) != len(current['params']):
                _invalid(role + ' has a different parameter count')
            for identifier, meta in zip(group_ids, bindings[role][group_index]):
                if isinstance(identifier, bool) or not isinstance(identifier, Integral) or identifier < 0 or identifier in parameter_names:
                    _invalid(role + ' has invalid or repeated parameter IDs')
                ids.append(identifier)
                parameter_names[identifier] = meta['name']
                amsgrad[identifier] = group['amsgrad']
        moments = state['state']
        if not isinstance(moments, Mapping) or not set(moments).issubset(set(ids)):
            _invalid(role + ' has unknown state parameter IDs')
        if any(isinstance(key, bool) or not isinstance(key, Integral) for key in moments):
            _invalid(role + ' has invalid state parameter IDs')
        initialized = [parameter_names[identifier] for identifier in ids if identifier in moments]
        if entry['initialized_parameters'] != initialized:
            _invalid(role + ' is missing recorded initialized state')
        for identifier, values in moments.items():
            required = {'step', 'exp_avg', 'exp_avg_sq'}
            if amsgrad[identifier]:
                required.add('max_exp_avg_sq')
            if not isinstance(values, Mapping) or set(values) != required:
                _invalid(role + ' has incomplete Adam moments')
            step = values['step']
            if (not isinstance(step, torch.Tensor) or step.layout != torch.strided
                    or step.is_meta or step.ndim != 0 or not step.is_floating_point()):
                _invalid(role + ' has an invalid step tensor')
            count = step.item()
            if not math.isfinite(count) or count < 0 or count != int(count):
                _invalid(role + ' has an invalid step count')
            parameter = parameters[parameter_names[identifier]]
            for key in required - {'step'}:
                tensor = values[key]
                if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_meta
                        or tensor.shape != parameter.shape or tensor.dtype != parameter.dtype):
                    _invalid(role + ' has incompatible moment shape or dtype')
        # Descriptive schema fields never enter the live optimizer's group options.
        if build_loads:
            loads[role] = copy.deepcopy({
                'state': moments,
                'param_groups': [{key: value for key, value in group.items() if key != _METADATA}
                                 for group in groups],
            })
    return loads


def capture_training_optimizers(optimizers, parameters):
    """Freeze all role-bound states, retaining legitimate lazy/empty Adam state."""
    bindings = _bindings(optimizers, parameters)
    schema = {'schema_version': 1, 'optimizers': {}}
    for role in TRAINING_OPTIMIZER_NAMES:
        optimizer = optimizers[role]
        state = copy.deepcopy(optimizer.state_dict())
        initialized = []
        for group, metadata in zip(state['param_groups'], bindings[role]):
            group[_METADATA] = metadata
            initialized.extend(meta['name'] for identifier, meta in zip(group['params'], metadata)
                               if identifier in state['state'])
        schema['optimizers'][role] = {
            'optimizer_class': type(optimizer).__module__ + '.' + type(optimizer).__qualname__,
            'initialized_parameters': initialized,
            'state_dict': state,
        }
    _validate(schema, optimizers, parameters, bindings, build_loads=False)
    return schema


def restore_training_optimizers(checkpoint, optimizers, parameters):
    """Validate every role before loading; roll back an unexpected loader failure."""
    if not isinstance(checkpoint, Mapping):
        _invalid('checkpoint must be a mapping')
    bindings = _bindings(optimizers, parameters)
    loads = _validate(checkpoint.get('training_optimizers'), optimizers, parameters, bindings)
    backups = {role: copy.deepcopy(optimizers[role].state_dict())
               for role in TRAINING_OPTIMIZER_NAMES}
    try:
        for role in TRAINING_OPTIMIZER_NAMES:
            optimizers[role].load_state_dict(loads[role])
    except Exception as error:
        try:
            for role in TRAINING_OPTIMIZER_NAMES:
                optimizers[role].load_state_dict(backups[role])
        except Exception as rollback_error:
            raise RuntimeError('DYNAMIGHT_OPTIMIZER_ROLLBACK_FAILED') from rollback_error
        raise ValueError('DYNAMIGHT_INVALID_OPTIMIZERS: optimizer loader rejected validated state') from error
