"""Exercise the sequence gather used by the logits layer immediately after a norm."""
import os

import torch
import torch.distributed as dist

from megatron import mpu
from megatron.model.fused_layer_norm import MixedFusedRMSNorm
from megatron.model.norms import RMSNorm


def check(rank, kernel, dim, clone):
    torch.manual_seed(73 + rank)
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    norm = (RMSNorm(64) if kernel == "native" else
            MixedFusedRMSNorm(64, mem_efficient_rms=kernel == "fused")).to(x)
    output = norm(x)
    before = output._version
    gathered = mpu.gather_from_sequence_parallel_region(output.clone() if clone else output, seq_dim=dim)
    after = output._version
    try:
        gathered.float().square().sum().backward()
    except RuntimeError as exc:
        if not (kernel == "fused" and dim == 1 and not clone and after > before and
                "modified by an inplace operation" in str(exc) and "FusedRMSNormAffineFunctionBackward" in str(exc)):
            raise
        result = "inplace_version_error"
    else:
        for grad in (x.grad, norm.scale.grad):
            assert grad is not None and grad.isfinite().all() and grad.count_nonzero() > 0
        result = "pass"
    if rank == 0:
        print(f"GATHER kernel={kernel} dim={dim} clone={clone} norm_output_version={before}->{after} "
              f"backward={result}", flush=True)
    return int(result != "pass")


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    mpu.initialize_model_parallel(2)
    try:
        cases = [("fused", 1, False), ("fused", 0, False), ("native", 1, False),
                 ("fused_save_input", 1, False), ("fused", 1, True)]
        failed = sum(check(rank, *case) for case in cases)
        if rank == 0:
            print("FUSED_GATHER_BACKWARD_FAILURES", failed, flush=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
    raise SystemExit(int(failed > 0))
