"""Measure sequence-parallel norm gradients against an unsharded reference."""
from contextlib import nullcontext
import os
from unittest.mock import patch

import torch
import torch.distributed as dist

from megatron import mpu
import megatron.mpu.initialize as groups
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import get_norm
from megatron.model.transformer import NormPipe, ParallelTransformerLayer
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
from megatron.neox_arguments import NeoXArgs

class DecoderSlice(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        def init(tensor):
            return torch.nn.init.normal_(tensor, std=0.1)
        self.block = ParallelTransformerLayer(args, gpt2_attention_mask_func, init, init, 0)
        norm, eps = get_norm(args)
        self.head = NormPipe(norm, args.hidden_size, eps=eps)

    def forward(self, x, mask):
        return self.head(self.block(x, mask))

def pair(rank, placement, norm):
    def build(tp):
        settings = dict(global_num_gpus=tp, model_parallel_size=tp, sequence_parallel=tp > 1,
                        num_layers=1, hidden_size=32, seq_length=8, max_position_embeddings=8,
                        num_attention_heads=4, train_micro_batch_size_per_gpu=1,
                        norm=norm, norm_placement=placement, hidden_dropout=0.0, attention_dropout=0.0, pos_emb="none",
                        use_bias_in_mlp=True, use_bias_in_attn_linear=True, bias_gelu_fusion=False,
                        bias_dropout_fusion=False, use_cpu_initialization=True)
        torch.manual_seed(882)
        args = NeoXArgs.from_dict(settings)
        model = DecoderSlice(args).cuda()
        mark_norms_for_sequence_parallel_grad_sync(model, args)
        return model

    torch.manual_seed(17)
    x = torch.randn(8, 1, 32).cuda()
    coeff = torch.randn_like(x, device="cpu").cuda()
    mask = torch.ones(1, 1, 8, 8, device="cuda", dtype=torch.bool).triu(1)
    with patch.object(groups, "_MPU_WORLD_SIZE", 1), patch.object(groups, "_MPU_RANK", 0):
        control = build(1)
        y = control(x, mask)
        (y * coeff).sum().backward()
    shard = build(2)
    z = shard(x.chunk(2)[rank].contiguous(), mask)
    (z * coeff.chunk(2)[rank]).sum().backward()
    torch.testing.assert_close(z, y.chunk(2)[rank], atol=3e-5, rtol=2e-4)
    ref = dict(control.named_parameters())
    mismatch = []
    for key, p in shard.named_parameters():
        if ("layernorm" not in key and not key.startswith("head.")) or p.grad is None:
            continue
        grad = ref[key].grad
        factor = float(torch.sum(p.grad * grad) / torch.sum(grad * grad))
        if not torch.allclose(grad, p.grad, rtol=3e-4, atol=4e-5):
            # Each additional norm wrapper applies another sum of identical TP gradients.
            wrappers = int(key.startswith("head.")) + int(norm.startswith("te_"))
            assert wrappers > 0, (placement, norm, key)
            torch.testing.assert_close(p.grad, grad * dist.get_world_size() ** wrappers,
                                       rtol=3e-4, atol=4e-5)
            mismatch.append(key)
        if rank == 0:
            print("RATIO", placement, norm, key,
                  "actual/reference", f"{factor:.7f}", "hooks", len(p._backward_hooks or {}), flush=True)
    return len(mismatch)

if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl")
    mpu.initialize_model_parallel(2)
    mismatches = 0
    try:
        with patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext):
            sandwich = ("sandwich_norm_inside_residual", "sandwich_norm_outside_residual")
            placements = ["pre_norm", "post_norm_inside_residual", "post_norm_outside_residual", *sandwich]
            for placement in placements:
                norms = (["layernorm", "rmsnorm", "scalenorm", "non_parametric_layernorm", "non_parametric_rmsnorm"]
                         if placement in sandwich else ["layernorm", "te_layernorm", "te_rmsnorm"])
                for norm in norms:
                    mismatches += pair(rank, placement, norm)
                    if rank == 0:
                        print("FORWARD_MATCH", placement, norm, flush=True)
        if rank == 0:
            print("MISMATCHED_PARAMETER_COMPARISONS", mismatches, flush=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
    raise SystemExit(int(mismatches > 0))
