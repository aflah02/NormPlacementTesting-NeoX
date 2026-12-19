# Sequence-parallel logits gather breaks backward through fused final RMSNorm

Training a default pre-norm GPT-NeoX model on two GPUs fails on the first backward pass with `model_parallel_size: 2`, `sequence_parallel: true`, `norm: rmsnorm`, and `rmsnorm_fusion: true`. The final norm uses its default gain of one. The expected behavior is for both ranks to compute gradients and complete the optimizer update. [Tested upstream main revision](https://github.com/EleutherAI/gpt-neox/commit/f75b29dcea221f8a79f10efcf2902442a2882056)

## Minimal reproduction

Save this as `repro.py` in the root of a GPT-NeoX checkout with Apex and its fused CUDA extension installed. The example calls the same logits function as the tied output head. It needs two GPUs and no dataset or checkpoint.

```bash
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29531 repro.py
```

```python
import os

import torch
import torch.distributed as dist

from megatron import mpu
from megatron.model.fused_layer_norm import MixedFusedRMSNorm
from megatron.model.transformer import parallel_lm_logits

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
mpu.initialize_model_parallel(2)
try:
    torch.manual_seed(12 + rank)
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    norm = MixedFusedRMSNorm(64).to(x)
    weight = torch.randn(16, 64, device="cuda", dtype=x.dtype)
    hidden = norm(x)
    before = hidden._version
    logits = parallel_lm_logits(hidden, weight, parallel_output=True, seq_parallel=True)
    if rank == 0:
        print(f"final RMSNorm output version: {before} -> {hidden._version}", flush=True)
    logits.float().square().mean().backward()
finally:
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
```

Rank 0 prints `final RMSNorm output version: 0 -> 1`. Both ranks raise `RuntimeError` in `FusedRMSNormAffineFunctionBackward` when it reads the saved output. Autograd expected version 0 and found version 1.

## Training impact

I also ran `deepy.py train.py` on two H100 PCIe GPUs with BF16, global attention, tied embeddings and the default pre-norm layout. Each run requested three optimizer updates and used tensor parallel size 2.

| RMSNorm fusion | Sequence parallelism | Result |
| --- | --- | --- |
| On | On | First backward raises the version error. Zero updates complete. |
| Off | On | All three updates complete. |
| On | Off | All three updates complete. |

The test image was `eleutherai/gpt-neox@sha256:8996f97f0e34028a6f4370d8c2c4b2aab737fb761e1713ad1bffaf741c717277`, with PyTorch `2.3.0a0+ebedce2`, CUDA 12.3 and DeepSpeed 0.16.5.

## Cause and suggested fix

The output head gathers hidden states along sequence dimension 1. In `_gather_along_seq_dim`, NeoX allocates a receive tensor for each rank, then replaces the local entry with the input itself (`tensor_list[rank] = input_`). The collective writes into that tensor, incrementing its version. Apex’s memory-efficient fused RMSNorm saved this same tensor for backward. [Logits call](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/model/transformer.py#L1727-L1742) · [Gather implementation](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/mpu/mappings.py#L252-L260)

Keep the already-allocated receive tensor on the local rank. I tested that change in an isolated copy of main by removing the local-rank assignment and its unused rank lookup. The same logits example printed `0 -> 0` and backward completed on both GPUs. Setting `rmsnorm_fusion: false` is a configuration workaround for the current trainer.
