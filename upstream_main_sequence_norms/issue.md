# Sequence parallelism overcounts gradients for wrapped normalization layers

With `sequence_parallel: true` and `model_parallel_size: 2`, the final native LayerNorm gets **2× the correct weight and bias gradients**. The final Transformer Engine LayerNorm and RMSNorm get **4×**. This reproduces in the default pre-norm architecture on upstream main. The native LayerNorm example below also reproduces at the August 2024 commit that introduced sequence parallelism. [Tested main commit](https://github.com/EleutherAI/gpt-neox/commit/f75b29dcea221f8a79f10efcf2902442a2882056) · [Original sequence-parallel commit](https://github.com/EleutherAI/gpt-neox/commit/8b43196fbd832b797be9f3d88d54481171010507)

## Minimal reproduction

Save this as `repro_norm_grad.py` at the root of a GPT-NeoX checkout with its dependencies installed. Run `torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29531 repro_norm_grad.py`. The example uses CPU/Gloo and two tokens, one per rank.

```python
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from megatron import mpu
from megatron.model.transformer import NormPipe
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync

dist.init_process_group("gloo")
mpu.initialize_model_parallel(2)
rank = dist.get_rank()

tokens = torch.tensor([[1.0, 3.0], [4.0, 2.0]])
loss_weights = torch.tensor([[1.0], [2.0]])

reference = nn.LayerNorm(2)
(reference(tokens) * loss_weights).sum().backward()

wrapped = NormPipe(nn.LayerNorm, 2, eps=1e-5)
mark_norms_for_sequence_parallel_grad_sync(wrapped, SimpleNamespace(sequence_parallel=True))
local_output = wrapped(tokens[rank : rank + 1])
(local_output * loss_weights[rank]).sum().backward()

expected = reference.bias.grad
actual = wrapped.norm.bias.grad
if rank == 0:
    print(f"expected {expected.tolist()}, got {actual.tolist()}", flush=True)
mpu.destroy_model_parallel()
dist.destroy_process_group()
torch.testing.assert_close(actual, expected)
```

The two tokens contribute `[1, 1]` and `[2, 2]` to the bias gradient, so each rank should get `[3, 3]`. On main, the script prints `expected [3.0, 3.0], got [6.0, 6.0]` and the assertion fails.

## Scope

A separate FP32 comparison used a transformer block with native projections followed by the final `NormPipe`, on two H100s over NCCL. Forward outputs matched the unsharded reference. The table shows the measured gradient scale relative to that reference.

| Normalization | Inside the transformer block | Final normalization in `NormPipe` |
| --- | ---: | ---: |
| Native LayerNorm | 1× | 2× |
| Transformer Engine LayerNorm | 2× | 4× |
| Transformer Engine RMSNorm | 2× | 4× |

## Cause and suggested fix

Training calls `mark_norms_for_sequence_parallel_grad_sync` once. It visits each module whose class name contains `norm` and calls `named_parameters()` recursively. Both `NormPipe` and its child `LayerNorm` therefore register a sum all-reduce hook on the **same parameter**. The first hook produces `[3, 3]` on both ranks. The second sums those identical results to `[6, 6]`. A final Transformer Engine norm adds another matching wrapper and a third reduction. [Training call](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/training.py#L1202) · [Hook registration and all-reduce](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/model/utils.py#L292-L334) · [Final norm construction](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/model/gpt2_model.py#L356-L363)

Register the synchronization hook once per distinct trainable parameter, preserving the existing `skip_sequence_parallel_grad_sync` opt-out. The two-rank example above can serve as a regression test.
