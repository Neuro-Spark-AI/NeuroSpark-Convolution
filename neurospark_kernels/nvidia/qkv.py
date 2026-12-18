# SPDX-License-Identifier: Apache-2.0
"""Single-sequence width-four causal QKV convolution for NVIDIA SM103."""

import torch
import triton
import triton.language as tl

from ..qkv import _prefill_kernel


@triton.jit
def _rolling(
    X,
    W,
    S,
    RD,
    WR,
    INIT,
    Y,
    T: tl.constexpr,
    D: tl.constexpr,
    XT: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    POOL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    ORDER: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER:
        tb = pid % (T // BT)
        cb = pid // (T // BT)
    else:
        tb = pid // (3 * D // BC)
        cb = pid % (3 * D // BC)
    plane = cb // (D // BC)
    channel = cb * BC + tl.arange(0, BC)
    x = X + tb * BT * XT + channel
    out = Y + (plane * T + tb * BT) * D + channel % D
    dst = tl.load(WR)
    if (dst < 0) | (dst >= POOL):
        for i in tl.static_range(BT):
            tl.store(out + i * D, tl.full((BC,), 0, tl.bfloat16))
    else:
        if VEC:
            idx = tl.arange(0, BC * 4)
            taps = tl.load(W + cb * BC * 4 + idx)
            even, odd = tl.split(tl.reshape(taps, (BC, 2, 2)))
            w0, w2 = tl.split(even)
            w1, w3 = tl.split(odd)
        else:
            w0 = tl.load(W + channel * 4)
            w1 = tl.load(W + channel * 4 + 1)
            w2 = tl.load(W + channel * 4 + 2)
            w3 = tl.load(W + channel * 4 + 3)
        if tb == 0:
            src = tl.load(RD)
            active = (src >= 0) & (src < POOL) & (tl.load(INIT) != 0)
            if active:
                p = S + src.to(tl.int64) * SS + channel
                a = tl.load(p).to(tl.float32)
                b = tl.load(p + SH).to(tl.float32)
                c = tl.load(p + 2 * SH).to(tl.float32)
            else:
                a = tl.full((BC,), 0, tl.float32)
                b = tl.full((BC,), 0, tl.float32)
                c = tl.full((BC,), 0, tl.float32)
        else:
            a = tl.load(x - 3 * XT).to(tl.float32)
            b = tl.load(x - 2 * XT).to(tl.float32)
            c = tl.load(x - XT).to(tl.float32)
        for i in tl.static_range(BT):
            v = tl.load(x + i * XT).to(tl.float32)
            acc = tl.fma(v, w3, tl.fma(c, w2, tl.fma(b, w1, a * w0)))
            tl.store(out + i * D, (acc / (1.0 + tl.exp(-acc))).to(tl.bfloat16))
            a, b, c = b, c, v
        if tb == 0:
            tl.debug_barrier()
            tail = S + dst.to(tl.int64) * SS + channel
            for j in tl.static_range(3):
                tl.store(tail + j * SH, tl.load(X + (T - 3 + j) * XT + channel))


def prefill(x, weight, state, read_slot, write_slot, initialized):
    """Convolve a single sequence, split Q/K/V and update its BF16 history.

    x is BF16 [T,C], weight is contiguous FP32 [C,4], and state is a
    BF16 [pool,C,3] view of contiguous [pool,3,C] storage. T must be a
    positive multiple of 8. Each of the three channel groups is a positive
    multiple of 128. An invalid source supplies zero history.
    An invalid destination produces zero output and leaves the pool unchanged.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 x[T,C]")
    t, c = x.shape
    if not c or c % 3 or weight.shape != (c, 4) or weight.dtype != torch.float32:
        raise ValueError(
            "expected FP32 weight[C,4] and three equally sized channel groups"
        )
    if state.ndim != 3 or state.shape[1:] != (c, 3) or state.dtype != x.dtype:
        raise ValueError("expected BF16 state[pool,C,3]")
    if any(
        a.shape != (1,) or a.dtype not in (torch.int32, torch.int64)
        for a in (read_slot, write_slot)
    ):
        raise ValueError("expected one integer read and write slot")
    if initialized.shape != (1,) or initialized.dtype not in (torch.bool, torch.uint8):
        raise ValueError("expected one boolean or uint8 prefix flag")
    if any(
        a.device != x.device or a.layout != torch.strided
        for a in (x, weight, state, read_slot, write_slot, initialized)
    ):
        raise ValueError("all inputs must be strided tensors on one device")
    if (
        max(
            t * c,
            t * x.stride(0),
            c * max(x.stride(1), weight.stride(0), state.stride(1)),
            2 * state.stride(2),
        )
        >= 2**31
    ):
        raise ValueError("sequence exceeds supported indexing range")
    if not x.is_cuda:
        raise ValueError("expected a GPU activation")
    d = c // 3
    if not t or t % 8 or d % 128:
        raise ValueError("expected full tiles of 8 tokens and 128 channels per group")
    use_rolling = t > 128 and d % 256 == 0
    if not use_rolling and t // 8 > 65535:
        raise ValueError("too many token blocks for the second grid dimension")
    if (
        torch.version.hip
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or x.stride(1) != 1
        or not weight.is_contiguous()
        or not state.transpose(1, 2).is_contiguous()
        or state.size(0) == 0
        or state.numel() >= 2**31
    ):
        raise ValueError(
            "requires SM103 single-sequence prefill with channel-contiguous state"
        )
    out = torch.empty((3, t, d), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        if not use_rolling:
            _prefill_kernel[(d // 128, t // 8, 3)](
                x,
                weight,
                state,
                read_slot,
                write_slot,
                initialized,
                out,
                None,
                t,
                d,
                state.size(0),
                *x.stride(),
                *weight.stride(),
                *state.stride(),
                8,
                128,
                num_warps=4,
            )
        else:
            _rolling[(3 * (d // 256) * (t // 8),)](
                x,
                weight,
                state,
                read_slot,
                write_slot,
                initialized,
                out,
                t,
                d,
                x.stride(0),
                state.stride(0),
                state.stride(2),
                state.size(0),
                8,
                256,
                1,
                1,
                num_warps=4,
            )
    return out.unbind(0)
