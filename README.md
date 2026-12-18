# NeuroSpark Convolution Kernels

Standalone inference kernels for AMD and NVIDIA GPUs and Google TPUs. Each module exposes direct tensor operations. Import the backend you use.

## Install

Use a Python 3.10+ environment with the runtime for your accelerator already installed. For AMD or NVIDIA, install a matching PyTorch and Triton build for ROCm or CUDA. SM103 requires an assembler with Blackwell support. For TPU, use a TPU-enabled JAX installation with Pallas.

```sh
python -m pip install --no-deps .
```

## Kernels

| Module under `neurospark_kernels` | Operations | Input contract |
|---|---|---|
| `qkv` | `prefill` | Four-tap causal convolution and SiLU. BF16 tokens, FP32 filters and a mutable BF16 history pool. |
| `video` | `pack`, `causal3d`, `symmetric3d` | BF16 3×3×3 filters. Causal mode uses spatial reflection and channels-last 3D storage. Symmetric mode uses zero padding and contiguous NCDHW. |
| `vision` | `pack`, `project` | BF16 disjoint patch or merge windows. Output channels must be divisible by the selected tile width, 64 by default. |
| `nvidia.qkv` | `prefill` | SM103 full tiles. Token count is a multiple of 8 and total channels a multiple of 384. |
| `nvidia.prepared_linear` | `pack`, `project` | Flattened contiguous patches or channels-last merge windows with optional bias. |
| `nvidia.padded_linear` | `pad_weight`, `project` | Linear projection with a zero-padded reduction dimension. |
| `tpu.kernels` | `prefill`, `project`, `pad_project`, `mxu_project` | JAX history is returned explicitly. The Pallas MXU path requires TPU hardware. |

## Example

A single sequence uses one state slot and three equal channel groups. PyTorch uses the `cuda` device name for both ROCm and CUDA.

```python
import torch
from neurospark_kernels import qkv

device = "cuda"
x = torch.randn(32, 192, device=device, dtype=torch.bfloat16)
weight = torch.randn(192, 4, device=device, dtype=torch.float32)
state = torch.zeros(1, 3, 192, device=device, dtype=x.dtype).transpose(1, 2)
slot = torch.zeros(1, device=device, dtype=torch.int32)
initialized = torch.zeros(1, device=device, dtype=torch.bool)

q, k, v = qkv.prefill(x, weight, state, slot, slot, initialized)
assert q.shape == k.shape == v.shape == (32, 64)
```

For the next chunk of the same sequence, reuse the updated slot with `initialized.fill_(True)`. Repack filters whenever weights change. Check each kernel's dtype, layout and shape requirements before calling it.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
