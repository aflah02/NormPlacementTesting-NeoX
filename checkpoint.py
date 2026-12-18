"""Train, save, and strictly resume through the public NeoX checkpoint API."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import deepspeed
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


BASE = dict(global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=0,
            train_micro_batch_size_per_gpu=1, use_cpu_initialization=True,
            num_layers=2, hidden_size=64, num_attention_heads=4, seq_length=12,
            max_position_embeddings=12, pos_emb="rotary", rotary_pct=1.0,
            init_method="normal", output_layer_init_method="normal",
            attention_dropout=0.0, hidden_dropout=0.0, tokenizer_type="CharLevelTokenizer",
            no_load_rng=True, no_save_rng=True)
CASES = {
    "placement": (dict(norm="layernorm", norm_placement="post_norm_inside_residual"),
                  [dict(norm="layernorm"), dict(norm="layernorm", norm_placement="post_norm_outside_residual")]),
    "final": (dict(norm="non_parametric_rmsnorm", final_norm=False), [dict(norm="non_parametric_rmsnorm")]),
    "sandwich": (dict(norm="rmsnorm", norm_placement="sandwich_norm", final_norm=False,
                      sandwich_norm_depth_init={"attention": 0.0, "mlp": 0.75}), []),
}

def build(topology, overrides):
    args = NeoXArgs.from_dict(BASE | overrides)
    args.build_tokenizer()
    torch.manual_seed(217)
    module = GPT2ModelPipe(args, topology=topology).to_sequential().cuda()
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
    engine = deepspeed.initialize(model=module, optimizer=optimizer, dist_init_required=False,
                                  config={"train_batch_size": 1, "steps_per_print": 10000})[0]
    return args, engine

def exercise(root, topology):
    ids = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12, 19, 72, 35, 90]], device="cuda")
    pos = torch.arange(ids.size(1), device="cuda")[None]
    mask = torch.ones(1, 1, 12, 12, dtype=torch.bool, device="cuda").triu(1)
    batch = (ids, pos, mask)
    defects = 0
    for case, (settings, changes) in CASES.items():
        args, engine = build(topology, settings)
        args.save = str(root / case)
        for _ in range(2):
            predictions = engine(batch)
            loss = F.cross_entropy(predictions[0, :-1], ids[0, 1:])
            assert torch.isfinite(loss)
            engine.backward(loss)
            engine.step()
        assert engine.global_steps == 2
        engine.eval()
        with torch.no_grad():
            expected = engine.module(batch)
        save_ds_checkpoint(2, engine, args)
        source = Path(args.save) / "global_step2"
        meta = torch.load(source / "mp_rank_00_model_states.pt", map_location="cpu", weights_only=False)
        print("META", case, "args", sorted(meta["args"]), "attention_norms", meta.get("attention_norms"), flush=True)
        for overrides in [settings, *changes]:
            resumed, restored = build(topology, overrides)
            resumed.load = args.save
            try:
                step = load_checkpoint(resumed, restored, None, None, iteration=2)
            except (AssertionError, ValueError, RuntimeError) as exc:
                if overrides == settings:
                    raise
                print("REJECTED", case, overrides, str(exc), flush=True)
                continue
            assert step == restored.global_steps == 2
            restored.eval()
            with torch.no_grad():
                actual = restored.module(batch)
                delta = float((actual - expected).abs().max())
            print("RESUME", json.dumps(dict(case=case, settings=overrides, iteration=step, max_abs_logit_delta=delta)), flush=True)
            if overrides == settings:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                with torch.no_grad():
                    restored.module.inference_mode(use_cache=True)
                    prefix = restored.module((ids[:, :-1], pos[:, :-1], mask[:, :, :-1, :-1]))
                    token = restored.module((ids[:, -1:], pos[:, -1:], mask[:, :, -1:, :]))
                    torch.testing.assert_close(prefix, expected[:, :-1], rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(token, expected[:, -1:], rtol=2e-5, atol=2e-6)
                    print("CACHE", case, "max_abs_logit_delta", float((token - expected[:, -1:]).abs().max()), flush=True)
            else:
                assert delta > 1e-4, "change was too small to demonstrate the mismatch"
                defects += 1
    for arch in ["neox", "llama", "mistral"]:
        for overrides in [dict(norm_placement=p) for p in ("post_norm_inside_residual", "post_norm_outside_residual", "sandwich_norm")] + [dict(final_norm=False)]:
            settings = BASE | dict(norm="layernorm" if arch == "neox" else "rmsnorm") | overrides
            config = root / "export.yml"
            config.write_text(yaml.safe_dump(settings))
            output = root / "hf"
            try:
                convert_neox_to_hf.main(["--config_file", str(config), "--input_dir", str(root / "placement" / "global_step2"),
                                         "--output_dir", str(output), "--architecture", arch, "--no_save_tokenizer"])
            except NotImplementedError as exc:
                assert ("pre_norm" in str(exc) or "final_norm" in str(exc)) and not output.exists()
                print("EXPORT_REJECTED", arch, overrides, flush=True)
            else:
                raise AssertionError(f"export accepted {arch} {overrides}")
    print(f"CHECKPOINT_MISMATCHES_ACCEPTED={defects}", flush=True)
    return int(defects > 0)

if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(217)
    try:
        with TemporaryDirectory() as scratch:
            status = exercise(Path(scratch), topology)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
    raise SystemExit(status)
