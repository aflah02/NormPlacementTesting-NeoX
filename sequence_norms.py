"""Measure sequence-parallel norm gradients against an unsharded reference."""
import os
import deepspeed

import torch
import torch.distributed as dist

from megatron import mpu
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

def run(rank, placement, norm, tp):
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
    torch.manual_seed(17)
    x = torch.randn(8, 1, 32).cuda()
    coeff = torch.randn_like(x, device="cpu").cuda()
    mask = torch.ones(1, 1, 8, 8, device="cuda", dtype=torch.bool).triu(1)
    if tp > 1:
        x = x.chunk(tp)[rank].contiguous()
        coeff = coeff.chunk(tp)[rank]
    out = model(x, mask)
    (out * coeff).sum().backward()
    params = {key: (p.grad, len(p._backward_hooks or {})) for key, p in model.named_parameters()
              if ("layernorm" in key or key.startswith("head.")) and p.grad is not None}
    return out.detach(), params


def pair(rank, placement, norm, reference):
    y, ref = reference
    z, params = run(rank, placement, norm, 2)
    torch.testing.assert_close(z, y.chunk(2)[rank], atol=3e-5, rtol=2e-4)
    assert params.keys() == ref.keys()
    mismatch = []
    for key, (actual, hooks) in params.items():
        grad = ref[key][0]
        factor = float(torch.sum(actual * grad) / torch.sum(grad * grad))
        if not torch.allclose(grad, actual, rtol=3e-4, atol=4e-5):
            # Each additional norm wrapper applies another sum of identical TP gradients.
            wrappers = int(key.startswith("head.")) + int(norm.startswith("te_"))
            assert wrappers > 0, (placement, norm, key)
            torch.testing.assert_close(actual, grad * dist.get_world_size() ** wrappers,
                                       rtol=3e-4, atol=4e-5)
            mismatch.append(key)
        if rank == 0:
            print("RATIO", placement, norm, key,
                  "actual/reference", f"{factor:.7f}", "hooks", hooks, flush=True)
    return len(mismatch)

if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl")
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    mpu.initialize_model_parallel(1)
    deepspeed.checkpointing.configure(mpu)
    mpu.model_parallel_cuda_manual_seed(31)
    sandwich = ("sandwich_norm_inside_residual", "sandwich_norm_outside_residual")
    cases = [(p, n) for p in ("pre_norm", "post_norm_inside_residual", "post_norm_outside_residual", *sandwich)
             for n in (("layernorm", "rmsnorm", "scalenorm", "non_parametric_layernorm", "non_parametric_rmsnorm")
                       if p in sandwich else ("layernorm", "te_layernorm", "te_rmsnorm"))]
    mismatches = 0
    try:
        refs = [run(rank, placement, norm, 1) for placement, norm in cases]
        mpu.destroy_model_parallel()
        mpu.initialize_model_parallel(2)
        mpu.model_parallel_cuda_manual_seed(31)
        for (placement, norm), reference in zip(cases, refs):
            mismatches += pair(rank, placement, norm, reference)
            if rank == 0:
                print("FORWARD_MATCH", placement, norm, flush=True)
        if rank == 0:
            print("MISMATCHED_PARAMETER_COMPARISONS", mismatches, flush=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
    raise SystemExit(int(mismatches > 0))
