# SPDX-License-Identifier: Apache-2.0
"""Prepared linear projection of disjoint BF16 vision windows."""

import torch
from torch import Tensor
from torch.nn import functional as F


def pack(case: str, weight: Tensor) -> Tensor:
    """Pack [O,C,D,H,W] patch or [O,C,H,W] merge filters into [O,K].

    The input window must have the same channel and spatial dimensions.
    """
    if case == "patch":
        rank = 5
    elif case == "merge":
        rank = 4
    else:
        raise ValueError(f"unknown projection case {case!r}")

    if weight.dtype != torch.bfloat16 or weight.layout != torch.strided:
        raise ValueError("weight must be a strided BF16 tensor")
    if weight.ndim != rank or any(size == 0 for size in weight.shape):
        raise ValueError(f"{case} requires a nonempty rank-{rank} filter")

    if case == "merge":
        weight = weight.permute(0, 2, 3, 1)  # O, H, W, C
    return weight.contiguous().flatten(1)


def project(case: str, x: Tensor, packed: Tensor, bias: Tensor | None = None) -> Tensor:
    """Project one patch or window per batch entry, preserving conv rank."""
    if x.dtype != torch.bfloat16 or x.layout != torch.strided:
        raise ValueError("x must be a strided BF16 tensor")

    if case == "patch":
        if x.ndim != 5 or not x.is_contiguous():
            raise ValueError("patch input must be contiguous [M,C,D,H,W]")
        rows = x.flatten(1)
    elif case == "merge":
        if x.ndim != 4 or not x.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("merge input must be channels-last [M,C,H,W]")
        # The permutation exposes the physical storage order.
        rows = x.permute(0, 2, 3, 1).flatten(1)
    else:
        raise ValueError(f"unknown projection case {case!r}")

    if (
        packed.ndim != 2
        or packed.size(1) != rows.size(1)
        or packed.dtype != x.dtype
        or packed.device != x.device
        or packed.layout != torch.strided
        or not packed.is_contiguous()
    ):
        raise ValueError("packed must be contiguous [O, K] BF16 on the input device")

    out_channels = packed.size(0)
    if bias is not None and (
        bias.shape != (out_channels,)
        or bias.dtype != x.dtype
        or bias.device != x.device
        or bias.layout != torch.strided
    ):
        raise ValueError("bias must be strided [O] BF16 on the input device")

    output = F.linear(rows, packed, bias)
    return output.view(x.size(0), out_channels, *([1] * (x.ndim - 2)))
