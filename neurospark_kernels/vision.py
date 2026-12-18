# SPDX-License-Identifier: Apache-2.0
"""BF16 patch and merge projections with reusable packed weights."""

from math import prod
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn.functional import pad

from ._device import architecture

__all__ = ["CONFIGS", "pack", "project"]


class _Tile(NamedTuple):
    m: int
    n: int
    k: int
    group_m: int
    num_warps: int
    num_stages: int
    mfma_nonkdim: int


CONFIGS = (
    _Tile(16, 64, 64, 4, 4, 2, 16),
    _Tile(32, 64, 64, 4, 4, 2, 16),
    _Tile(32, 128, 64, 8, 4, 2, 16),
    _Tile(64, 64, 32, 4, 4, 2, 16),
    _Tile(64, 128, 64, 1, 4, 2, 16),
    _Tile(64, 128, 64, 4, 4, 2, 16),
    _Tile(64, 128, 64, 4, 4, 2, 32),
    _Tile(64, 128, 128, 4, 4, 2, 16),
    _Tile(128, 128, 64, 4, 8, 2, 32),
)


def _widths(case: str, tensor: Tensor) -> tuple[int, int]:
    if case not in ("patch", "merge"):
        raise ValueError(f"unknown projection case {case!r}")
    rank = 5 if case == "patch" else 4
    if tensor.ndim != rank or min(tensor.shape[1:]) < 1:
        raise ValueError(f"{case} requires rank {rank} and a nonempty window")
    k = prod(tensor.shape[1:])
    # All reduction tiles divide 128. Pad the last weight tile for bulk loads.
    return k, triton.cdiv(k, 128) * 128


def pack(case: str, w: Tensor) -> Tensor:
    """Pack BF16 weights in the activation's physical order.

    Patch filters use [N,C,D,H,W]. Merge filters use [N,C,H,W] and are
    packed with C innermost. The second packed dimension is padded to 128
    elements per tile. The same case and window must be used in project().
    """
    if w.layout != torch.strided or w.dtype != torch.bfloat16:
        raise ValueError("w must be a strided BF16 tensor")
    k, packed_k = _widths(case, w)
    n = w.size(0)
    if n < 1 or n * packed_k >= 2**31:
        raise ValueError("expected at least one filter and 32-bit weight indexing")

    if case == "merge":
        w = w.permute(0, 2, 3, 1)  # N, H, W, C
    weights = w.contiguous().view(n, k)
    if packed_k != k:
        weights = pad(weights, (0, packed_k - k))
    return weights


@triton.jit
def _project_kernel(
    X,
    W,
    Bias,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PACKED_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    num_m: tl.constexpr = (M + BM - 1) // BM
    num_n: tl.constexpr = N // BN
    tl.static_assert(N % BN == 0)

    if GROUP_M == 1:
        tile_m = pid // num_n
        tile_n = pid % num_n
    else:
        group_width: tl.constexpr = GROUP_M * num_n
        first_m = (pid // group_width) * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        in_group = pid % group_width
        tile_m = first_m + in_group % group_m
        tile_n = in_group // group_m

    rm = tile_m * BM + tl.arange(0, BM)
    rn = tile_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # Reuse row zero for inactive lanes in the final M tile.
    # Those lanes are discarded at the store, so bulk loads stay unmasked.
    if M % BM:
        input_row = tl.where(rm < M, rm, 0)
    else:
        input_row = rm

    x_rows = X + input_row[:, None] * K
    w_rows = W + rn[None, :] * PACKED_K
    x_ptrs = x_rows + rk[None, :]
    w_ptrs = w_rows + rk[:, None]

    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    if K % BK:
        tail_start: tl.constexpr = K - K % BK
        a_tail = tl.load(
            x_rows + tail_start + rk[None, :],
            mask=rk[None, :] < K % BK,
            other=0,
        )
        b_tail = tl.load(w_rows + tail_start + rk[:, None])
        acc = tl.dot(a_tail, b_tail, acc)

    if HAS_BIAS:
        bias = tl.load(Bias + rn * BIAS_STRIDE).to(tl.float32)
        acc += bias[None, :]

    out = acc.to(tl.bfloat16)
    out_ptrs = Y + rm[:, None] * N + rn[None, :]
    if M % BM:
        tl.store(out_ptrs, out, mask=rm[:, None] < M)
    else:
        tl.store(out_ptrs, out)


def project(
    case: str,
    x: Tensor,
    packed: Tensor,
    bias: Tensor | None = None,
    config: int | None = None,
) -> Tensor:
    """Project BF16 windows into N output channels, one result per input row.

    Pass contiguous [M,C,D,H,W] patch rows or channels-last [M,C,H,W] merge
    rows. Use weights packed from the same window and case. The channel count
    N must be divisible by the chosen tile width (64 by default).
    """
    arch = architecture(x)
    if config is None:
        config = 1
    if not 0 <= config < len(CONFIGS):
        raise ValueError("invalid projection tile index")
    tile = CONFIGS[config]
    if x.layout != torch.strided or x.dtype != torch.bfloat16:
        raise ValueError("input must be a strided BF16 tensor")
    k, packed_k = _widths(case, x)
    if packed.ndim != 2 or not packed.size(0) or packed.size(0) % tile.n:
        raise ValueError(f"expected packed rows in multiples of {tile.n}")
    m, n = x.size(0), packed.size(0)
    if max(m * max(k, n), n * packed_k) >= 2**31:
        raise ValueError("projection exceeds 32-bit indexing range")
    if case == "patch":
        if not x.is_contiguous():
            raise ValueError("patch input must be contiguous")
        rows = x.view(m, k)
    else:
        if not x.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("merge input must be channels-last")
        rows = x.permute(0, 2, 3, 1).view(m, k)

    if (
        packed.layout != torch.strided
        or packed.dtype != x.dtype
        or packed.device != x.device
        or tuple(packed.shape) != (n, packed_k)
        or not packed.is_contiguous()
    ):
        raise ValueError(
            f"packed must be contiguous BF16 [{n}, {packed_k}] on x.device"
        )
    if bias is not None and (
        bias.layout != torch.strided
        or bias.dtype != x.dtype
        or bias.device != x.device
        or tuple(bias.shape) != (n,)
    ):
        raise ValueError(f"bias must be strided BF16 [{n}] on x.device")

    out = torch.empty(
        (m, n, *((1,) * (x.ndim - 2))),
        dtype=torch.bfloat16,
        device=x.device,
    )
    if m == 0:
        return out

    grid = (triton.cdiv(m, tile.m) * (n // tile.n),)
    with torch.cuda.device(x.device):
        _project_kernel[grid](
            rows,
            packed,
            bias if bias is not None else rows,
            out,
            m,
            n,
            k,
            packed_k,
            bias is not None,
            bias.stride(0) if bias is not None else 0,
            tile.m,
            tile.n,
            tile.k,
            tile.group_m,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            **(
                {"matrix_instr_nonkdim": tile.mfma_nonkdim}
                if arch in ("gfx942", "gfx950")
                else {}
            ),
        )
    return out
