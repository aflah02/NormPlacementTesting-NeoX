"""Compare fused and unfused sandwich RMSNorm for supported zero and positive gains."""
from contextlib import nullcontext
from unittest.mock import patch

import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs

def block(fused, gains):
    args = NeoXArgs.from_dict(dict(num_layers=4, hidden_size=64, num_attention_heads=4,
        seq_length=8, max_position_embeddings=8, global_num_gpus=1, train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True, norm="rmsnorm", rmsnorm_fusion=fused, norm_placement="sandwich_norm_inside_residual",
        sandwich_norm_depth_init=gains, pos_emb="none", hidden_dropout=0.0, attention_dropout=0.0))
    torch.manual_seed(51)
    init = torch.nn.init.xavier_uniform_
    return ParallelTransformerLayer(args, gpt2_attention_mask_func, init, init, 0).cuda()

def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(41)
    x = torch.randn(8, 2, 64, device="cuda")
    coeff = torch.randn_like(x)
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool, device="cuda").triu(1)
    mismatches = 0
    for attn, mlp in [(0.5, 0.75), (0.0, 0.75), (0.5, 0.0), (0.0, 0.0)]:
        gains = {"attention": attn, "mlp": mlp}
        ref, fused = block(False, gains), block(True, gains)
        fused.load_state_dict(ref.state_dict(), strict=True)
        outputs = []
        for layer in (ref, fused):
            y = layer(x, mask)
            outputs.append(y.detach())
            (y * coeff).sum().backward()
        torch.testing.assert_close(*outputs, atol=4e-5, rtol=3e-4)
        for module in ("attention_output_layernorm", "mlp_output_layernorm"):
            expected = getattr(ref, module).scale.grad
            actual = getattr(fused, module).scale.grad
            ok = torch.allclose(actual, expected, atol=4e-5, rtol=3e-4)
            print("GAIN_GRAD", gains, module, "match", ok, "native_l2", float(expected.norm()),
                  "fused_l2", float(actual.norm()), "fused_nonfinite", int((~actual.isfinite()).sum()),
                  "max_abs_delta", float((expected - actual).abs().max()), flush=True)
            if not ok:
                branch = module.split("_", 1)[0]
                assert gains[branch] == 0 and expected.norm() > 0 and actual.count_nonzero() == 0
                mismatches += 1
    for dtype in (torch.float32, torch.bfloat16):
        for kernel in ("unfused", "fused_default", "fused_save_input"):
            gains = {"attention": 0.0, "mlp": 0.0}
            layer = block(kernel != "unfused", gains).to(dtype)
            norms = [layer.attention_output_layernorm, layer.mlp_output_layernorm]
            if kernel == "fused_save_input":
                for norm in norms:
                    norm.mem_efficient_rms = False
            optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
            for _ in range(3):
                optimizer.zero_grad()
                out = layer(x.to(dtype), mask)
                (out.float() * coeff).sum().backward()
                optimizer.step()
            sizes = [float(norm.scale.detach().float().norm()) for norm in norms]
            print("AFTER_3_STEPS", dtype, kernel, "attention_and_mlp_gain_L2", sizes, flush=True)
            if kernel == "fused_default" and not all(sizes):
                assert sizes == [0.0, 0.0], sizes
                mismatches += 1
            elif kernel != "fused_default":
                assert all(v > 0 for v in sizes), sizes
    print("FROZEN_GAIN_COMPARISONS", mismatches, flush=True)
    return int(mismatches > 0)

if __name__ == "__main__":
    with patch.object(mpu.initialize, "_MPU_WORLD_SIZE", 1), patch.object(mpu.initialize, "_MPU_RANK", 0), \
         patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext):
        raise SystemExit(main())
