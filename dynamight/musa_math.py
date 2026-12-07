"""Device-local equivalents for observed mixed real/complex multiplication issues.

G042 records zero results for MUSA complex * real-tensor multiplication.
Keep CPU/CUDA operations as upstream; MUSA uses the equivalent real components.
"""
import torch


def multiply(left, right):
    if left.device.type == "musa" and left.is_complex() != right.is_complex():
        value, scale = (left, right) if left.is_complex() else (right, left)
        return torch.complex(value.real * scale, value.imag * scale)
    return torch.multiply(left, right)


def absolute_squared(value):
    if value.device.type == "musa" and value.is_complex():
        return value.real.square() + value.imag.square()
    return torch.abs(value) ** 2


def sum_complex(value, dim, keepdim=False):
    if value.device.type == "musa" and value.is_complex():
        return torch.complex(value.real.sum(dim=dim, keepdim=keepdim),
                             value.imag.sum(dim=dim, keepdim=keepdim))
    return torch.sum(value, dim=dim, keepdim=keepdim)


def divide_real(value, divisor):
    if value.device.type == "musa" and value.is_complex() and not divisor.is_complex():
        return torch.complex(value.real / divisor, value.imag / divisor)
    return value / divisor


def square_complex(value):
    if value.device.type == "musa" and value.is_complex():
        return torch.complex(value.real.square() - value.imag.square(),
                             2 * value.real * value.imag)
    return value ** 2
