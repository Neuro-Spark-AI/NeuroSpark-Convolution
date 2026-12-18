# SPDX-License-Identifier: Apache-2.0
"""BF16 linear projection with zero padding along the reduction dimension."""

import torch
import torch.nn.functional as F


def pad_weight(weight, *, alignment=128):
    """Pad [O,K] weights to a multiple of alignment along K."""
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 filter [O,K]")
    if not isinstance(alignment, int) or alignment <= 0:
        raise ValueError("alignment must be a positive integer")
    return F.pad(weight, (0, -weight.size(1) % alignment))


def project(rows, packed, bias=None):
    """Apply a padded filter to BF16 rows [M,K] with optional bias [O]."""
    if rows.ndim != 2 or rows.dtype != torch.bfloat16:
        raise ValueError("expected BF16 rows [M,K]")
    if (
        packed.ndim != 2
        or packed.size(1) < rows.size(1)
        or packed.dtype != rows.dtype
        or packed.device != rows.device
    ):
        raise ValueError("expected a matching BF16 padded filter")
    if bias is not None and (
        bias.shape != (packed.size(0),)
        or bias.dtype != rows.dtype
        or bias.device != rows.device
    ):
        raise ValueError("expected a matching BF16 bias [O]")
    return F.linear(F.pad(rows, (0, packed.size(1) - rows.size(1))), packed, bias)
