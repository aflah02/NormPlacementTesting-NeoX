"""Compare complete FP32 blocks under default settings across two source trees."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from megatron import mpu
import megatron.model.transformer as transformer
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.neox_arguments import NeoXArgs

work, ref = Path(sys.argv[1]), sys.argv[2]
assert Path(transformer.__file__).resolve().is_relative_to(Path.cwd())
for norm in ("rmsnorm", "layernorm"):
    for layout in ("sequential", "parallel", "tied"):
        config = dict(num_layers=2, hidden_size=64, num_attention_heads=4, seq_length=8,
                      max_position_embeddings=8, global_num_gpus=1, train_micro_batch_size_per_gpu=1,
                      use_cpu_initialization=True, norm=norm, gpt_j_residual=layout != "sequential",
                      gpt_j_tied=layout == "tied", hidden_dropout=0.15, attention_dropout=0.1,
                      bias_dropout_fusion=True, bias_gelu_fusion=False, pos_emb="none")
        args = NeoXArgs.from_dict(config)
        with patch.object(mpu.initialize, "_MPU_WORLD_SIZE", 1), patch.object(mpu.initialize, "_MPU_RANK", 0), \
             patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext):
            torch.manual_seed(9797)
            init = torch.nn.init.xavier_uniform_
            layer = transformer.ParallelTransformerLayer(args, gpt2_attention_mask_func, init, init, 0)
            x = torch.randn(8, 2, 64, requires_grad=True)
            mask = torch.ones(1, 1, 8, 8, dtype=torch.bool).triu(1)
            y = layer(x, mask)
            (y * torch.randn_like(y)).sum().backward()
            state = dict(layer.state_dict())
            state.update(output=y.detach(), input_grad=x.grad)
            state.update({f"grad.{k}": v.grad for k, v in layer.named_parameters()})
            path = work / f"{norm}-{layout}.pt"
            if ref != "HEAD":
                torch.save(state, path)
            else:
                old = torch.load(path, weights_only=True)
                assert old.keys() == state.keys()
                for k, v in state.items():
                    if v is None:
                        assert old[k] is None
                    else:
                        torch.testing.assert_close(v, old[k], rtol=0, atol=0, msg=k)
                print("BIT_IDENTICAL", norm, layout, "entries", len(state), flush=True)
