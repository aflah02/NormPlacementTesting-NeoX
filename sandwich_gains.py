"""Compare zero and positive RMSNorm gains in two real, bias-free NeoX layers."""
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs


INSIDE = "sandwich_norm_inside_residual"
OUTSIDE = "sandwich_norm_outside_residual"


@pytest.mark.parametrize(
    "placement,attention,mlp,fused,expect_zero_output",
    [
        (OUTSIDE, 0, 0, False, True),
        (OUTSIDE, 0, 1, False, True),
        (OUTSIDE, 1, 0, False, True),
        (OUTSIDE, 0, 0, True, True),
        (OUTSIDE, 0, 1, True, True),
        (OUTSIDE, 1, 0, True, True),
        (OUTSIDE, 1, 1, False, False),
        (OUTSIDE, 1, 1, True, False),
        (INSIDE, 0, 0, False, False),
    ],
)
def test_two_block_training(caplog, placement, attention, mlp, fused, expect_zero_output):
    torch.manual_seed(11)
    args = NeoXArgs.from_dict(dict(
        num_layers=2, hidden_size=32, num_attention_heads=4, seq_length=8,
        max_position_embeddings=8, global_num_gpus=1, train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True, use_bias_in_mlp=False, use_bias_in_attn_linear=False,
        norm="rmsnorm", norm_placement=placement, rmsnorm_fusion=fused,
        sandwich_norm_depth_init={"attention": attention, "mlp": mlp},
        pos_emb="none", hidden_dropout=0.0, attention_dropout=0.0, gpt_j_residual=False,
    ))
    assert ("Use positive attention and MLP gains" in caplog.text) == expect_zero_output
    init = torch.nn.init.xavier_uniform_
    with (
        patch.object(mpu.initialize, "_MPU_WORLD_SIZE", 1),
        patch.object(mpu.initialize, "_MPU_RANK", 0),
        patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext),
    ):
        layers = torch.nn.ModuleList([
            ParallelTransformerLayer(args, gpt2_attention_mask_func, init, init, i)
            for i in range(args.num_layers)
        ]).cuda()
        x = torch.randn(8, 2, 32, device="cuda")
        coeff = torch.randn_like(x)
        mask = torch.ones((1, 1, 8, 8), device="cuda", dtype=torch.bool).triu(1)
        optimizer = torch.optim.SGD(layers.parameters(), lr=1e-4)
        for step in range(1, 4):
            output = x
            for layer in layers:
                output = layer(output, mask)
            optimizer.zero_grad(set_to_none=True)
            (output * coeff).sum().backward()
            grads = [p.grad for p in layers.parameters()]
            assert grads and all(grad is not None and grad.isfinite().all() for grad in grads)
            nonzero = sum(grad.count_nonzero().item() > 0 for grad in grads)
            assert torch.isfinite(output).all()
            max_grad = max(grad.abs().max().item() for grad in grads)
            print(f"{placement} attention={attention} mlp={mlp} fused={fused} "
                  f"step={step} max_output={output.abs().max().item():.6g} "
                  f"tensors_with_nonzero_grad={nonzero} max_grad={max_grad:.6g}", flush=True)
            assert (output.count_nonzero().item() == 0) == expect_zero_output
            if expect_zero_output and not fused:
                assert nonzero == 0
            if not expect_zero_output and (placement == OUTSIDE or step >= 2):
                assert nonzero == len(grads)
            optimizer.step()
