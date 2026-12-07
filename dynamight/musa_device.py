"""Explicit device selection for the forward-deformation training command."""
import re

import torch


def resolve_device(requested=None, gpu_id=0):
    if requested is None:
        requested = "cpu" if gpu_id is None else f"cuda:{gpu_id}"
    if requested == "cpu":
        return torch.device("cpu")
    match = re.fullmatch(r"(cuda|musa):(\d+)", requested)
    if match is None:
        raise ValueError("DYNAMIGHT_INVALID_DEVICE: use cpu, cuda:N, or musa:N")
    backend, index = match.group(1), int(match.group(2))
    if backend == "musa":
        import torch_musa  # registers the explicit backend

        if not torch.musa.is_available() or index >= torch.musa.device_count():
            raise RuntimeError("MUSA_DEVICE_UNAVAILABLE: CPU fallback is disabled")
        torch.musa.set_device(index)
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError("CUDA_DEVICE_UNAVAILABLE: CPU fallback is disabled")
        torch.cuda.set_device(index)
    return torch.device(backend, index)


def synchronize_device(device):
    device = torch.device(device)
    if device.type == "musa":
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
