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
