"""FP32 MUSA reductions with increasing source-index order; CPU uses native ops."""
from collections import OrderedDict
import ctypes
import hashlib
import json
import os
from pathlib import Path
import threading
import weakref

import torch
from torch.autograd.function import once_differentiable

from .musa_build import ABI_VERSION, source_digest

_libraries = {}
_plans = OrderedDict()
_lock = threading.RLock()
_counts = {'gather_forward': 0, 'gather_backward': 0, 'scatter_forward': 0,
           'scatter_backward': 0, 'plan_hits': 0, 'plan_builds': 0}


def diagnostics():
    return {'counts': dict(_counts), 'libraries': [dict(value[1]) for value in _libraries.values()],
            'plan_cache_entries': len(_plans)}


def _library():
    directory = os.environ.get('DYNAMIGHT_MUSA_KERNEL_DIR')
    if not directory:
        raise RuntimeError('DYNAMIGHT_MUSA_KERNEL_DIR_MISSING: explicitly build with python -m dynamight.musa_build --output DIR')
    # Only canonical absolute directories are keys. Relative and symlink paths
    # still resolve before lookup; a new directory still receives full validation.
    with _lock:
        cached = _libraries.get(directory)
        if cached is not None:
            return cached[0]
    directory = Path(directory).resolve()
    key = str(directory)
    with _lock:
        if key in _libraries:
            return _libraries[key][0]
        try:
            manifest = json.loads((directory / 'manifest.json').read_text())
            if manifest['abi_version'] != ABI_VERSION or manifest['source_sha256'] != source_digest() or manifest['arch'] != 'mp_31':
                raise ValueError('source/ABI/architecture mismatch')
            if manifest['library'] != 'source_order.so':
                raise ValueError('unexpected library filename')
            library = directory / manifest['library']
            if hashlib.sha256(library.read_bytes()).hexdigest() != manifest['library_sha256']:
                raise ValueError('library digest mismatch')
            lib = ctypes.CDLL(str(library))
            lib.g170_abi_version.restype = ctypes.c_int
            if lib.g170_abi_version() != ABI_VERSION:
                raise ValueError('C ABI mismatch')
            ptr, integer = ctypes.c_void_p, ctypes.c_int64
            lib.g170_offsets.argtypes = [ptr, ptr, integer, integer, ptr]
            lib.g170_scatter.argtypes = [ptr, ptr, ptr, ptr, ptr, integer, ptr]
            lib.g170_gather_backward.argtypes = [ptr, ptr, ptr, ptr, integer, integer, integer, integer, ptr]
            for name in ('g170_offsets', 'g170_scatter', 'g170_gather_backward'):
                getattr(lib, name).restype = ctypes.c_int
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            raise RuntimeError('DYNAMIGHT_MUSA_KERNEL_INVALID: ' + str(exc)) from exc
        _libraries[key] = (lib, {**manifest, 'loaded_from': str(directory)})
        return lib


def _check(code):
    if code:
        raise RuntimeError('DYNAMIGHT_MUSA_KERNEL_LAUNCH_ERROR_' + str(code))


def _stream(device):
    return torch.musa.current_stream(device)


def _record(stream, *tensors):
    for tensor in tensors:
        tensor.record_stream(stream)


class _Plan:
    pass


def _plan(index, bins, negative, rows=1):
    """Stable source grouping; versioned identity prevents stale mutated-index reuse."""
    owner = index
    while getattr(owner, '_base', None) is not None:
        owner = owner._base
    key = (id(owner), index.data_ptr(), tuple(index.shape), tuple(index.stride()),
           int(index._version), bins, negative, rows, str(index.device))
    with _lock:
        cached = _plans.get(key)
        if cached is not None and cached[0]() is owner:
            plan = cached[1]
            _plans.move_to_end(key)
            stream = _stream(index.device)
            # Creation and reuse on the same stream already have FIFO ordering.
            # Other streams must retain both the event wait and allocator record.
            if stream.musa_stream != plan.creation_stream.musa_stream:
                stream.wait_event(plan.ready)
                _record(stream, plan.indices, plan.order, plan.offsets)
            _counts['plan_hits'] += 1
            return plan
    plan = _Plan()
    if index.numel():
        low, high = int(index.min()), int(index.max())
        if low < (-bins if negative else 0) or high >= bins:
            raise IndexError('DYNAMIGHT_MUSA_INDEX_OUT_OF_BOUNDS')
    plan.indices = (index.remainder(bins) if negative and index.numel() else index).contiguous()
    keys = plan.indices
    if rows != 1:
        keys = keys + torch.arange(rows, device=index.device, dtype=torch.long).reshape(*index.shape[:-1], 1) * bins
    keys = keys.reshape(-1)
    plan.order = torch.argsort(keys, stable=True)
    sorted_keys = keys.index_select(0, plan.order)
    plan.offsets = torch.empty(rows * bins + 1, device=index.device, dtype=torch.long)
    lib, stream = _library(), _stream(index.device)
    _record(stream, sorted_keys, plan.order, plan.indices, plan.offsets)
    _check(lib.g170_offsets(sorted_keys.data_ptr(), plan.offsets.data_ptr(), rows * bins, keys.numel(), stream.musa_stream))
    plan.ready = torch.musa.Event()
    plan.ready.record(stream)
    # Retain the creating stream object so its handle cannot be recycled while
    # this cached plan remains alive.
    plan.creation_stream = stream
    with _lock:
        _plans[key] = (weakref.ref(owner), plan)
        # Bounded in-process tensor cache, never persisted in a checkpoint.
        while len(_plans) > 64:
            _plans.popitem(last=False)
        _counts['plan_builds'] += 1
    return plan


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, index):
        with torch.musa.device(value.device):
            plan = _plan(index, value.shape[1], True)
            ctx.save_for_backward(index, plan.order, plan.offsets)
            ctx.shape, ctx.edges = value.shape, index.numel()
            _counts['gather_forward'] += 1
            return value[:, plan.indices]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        index, order, offsets = ctx.saved_tensors
        batch, points, channels = ctx.shape
        with torch.musa.device(grad.device):
            source = grad.contiguous()
            result = torch.empty(ctx.shape, device=grad.device, dtype=grad.dtype)
            stream = _stream(grad.device)
            _record(stream, source, order, offsets, result)
            _check(_library().g170_gather_backward(source.data_ptr(), order.data_ptr(), offsets.data_ptr(),
                result.data_ptr(), batch, points, channels, ctx.edges, stream.musa_stream))
            _counts['gather_backward'] += 1
            return result, None


def geometry_gather(value, index):
    """Equivalent to value[:, index], with source-order FP32 MUSA backward."""
    if value.device.type != 'musa':
        return value[:, index]
    if value.dtype != torch.float32 or index.dtype != torch.int64:
        raise TypeError('DYNAMIGHT_MUSA_GEOMETRY_REQUIRES_FP32_LONG')
    if value.dim() != 3 or index.dim() != 1:
        raise ValueError('DYNAMIGHT_MUSA_GEOMETRY_REQUIRES_BPC_AND_1D_INDEX')
    if value.device != index.device:
        raise ValueError('DYNAMIGHT_MUSA_GEOMETRY_DEVICE_MISMATCH')
    return _Gather.apply(value, index)


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, index, source):
        with torch.musa.device(base.device):
            bins = base.shape[-1]
            rows = base.numel() // bins if bins else 1
            plan = _plan(index, bins, False, rows)
            ctx.save_for_backward(index, plan.indices)
            base, source = base.contiguous(), source.contiguous()
            result = torch.empty_like(base)
            stream = _stream(base.device)
            _record(stream, base, source, plan.order, plan.offsets, result)
            _check(_library().g170_scatter(base.data_ptr(), source.data_ptr(), plan.order.data_ptr(),
                plan.offsets.data_ptr(), result.data_ptr(), base.numel(), stream.musa_stream))
            _counts['scatter_forward'] += 1
            return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        _, index = ctx.saved_tensors
        _counts['scatter_backward'] += 1
        return grad, None, grad.gather(-1, index)


def source_order_scatter(base, index, source):
    if base.device.type != 'musa':
        return base.scatter_add_(-1, index, source)
    if base.dtype != torch.float32 or source.dtype != torch.float32 or index.dtype != torch.long:
        raise TypeError('DYNAMIGHT_MUSA_SCATTER_REQUIRES_FP32_LONG')
    if not (base.device == source.device == index.device):
        raise ValueError('DYNAMIGHT_MUSA_SCATTER_DEVICE_MISMATCH')
    if source.shape != index.shape or base.shape[:-1] != source.shape[:-1]:
        raise ValueError('DYNAMIGHT_MUSA_SCATTER_SHAPE_MISMATCH')
    return _Scatter.apply(base, index, source)


def frc_scatter_mean(source, index, dim=-1):
    if dim not in (-1, source.dim() - 1):
        raise ValueError('DYNAMIGHT_FRC_REQUIRES_LAST_DIMENSION')
    index = index.expand(source.size())
    size = list(source.size())
    size[dim] = int(index.max()) + 1
    def twice(values):
        output = torch.zeros(size).to(source.device)
        output = source_order_scatter(output, index, values)
        return source_order_scatter(output, index, values)
    return twice(source) / twice(torch.ones(index.size(), dtype=source.dtype, device=source.device))
