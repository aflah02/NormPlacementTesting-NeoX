"""Verify native checkpoint compatibility for sequential and pipeline model states."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import deepspeed
import torch
import torch.distributed as dist
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

from checkpoint import BASE, SANDWICH_INSIDE, SANDWICH_OUTSIDE
from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs


def build(topology, pipeline, settings):
    args = NeoXArgs.from_dict(dict(BASE, pipe_parallel_size=int(pipeline), **settings))
    args.build_tokenizer()
    module = GPT2ModelPipe(args, topology=topology)
    if not pipeline:
        module = module.to_sequential()
    module.cuda()
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
    engine, *_ = deepspeed.initialize(model=module, optimizer=optimizer,
                                      dist_init_required=False, config={"train_batch_size": 1})
    engine.eval()
    return args, engine


@torch.no_grad()
def exercise(topology, root, pipeline, settings, batch):
    mode = "pipeline" if pipeline else "sequential"
    args, engine = build(topology, pipeline, settings)
    args.save = str(root / mode / args.norm_placement)
    expected = engine.module(batch).clone()
    save_ds_checkpoint(0, engine, args)
    states = Path(args.save) / "global_step0" / "mp_rank_00_model_states.pt"
    payload = torch.load(states, map_location="cpu", weights_only=False)
    saved_layout = {key: payload["args"][key] for key in ("norm_placement", "final_norm")}
    assert saved_layout == {key: getattr(args, key) for key in saved_layout}

    def resume(settings, mismatch=None, model_only=False):
        current, restored = build(topology, pipeline, settings)
        current.load = args.save
        current.no_load_optim = model_only
        try:
            step = load_checkpoint(current, restored, None, None, iteration=0)
        except AssertionError as exc:
            assert mismatch is not None and str(exc).startswith(f"{mismatch} value from checkpoint"), str(exc)
            print(f"PASS {mode} model_only={model_only} rejected {mismatch}: {exc}", flush=True)
            return
        assert mismatch is None and step == 0
        torch.testing.assert_close(restored.module(batch), expected, rtol=0, atol=0)

    if args.norm_placement in (SANDWICH_INSIDE, SANDWICH_OUTSIDE):
        for gains in (None, {"attention": 2.0, "mlp": 0.125}):
            resume(dict(settings, sandwich_norm_depth_init=gains))
            print(f"PASS {mode} {args.norm_placement} exact logits after changing depth initializer to {gains}", flush=True)
    else:
        for key in saved_layout:
            for model_only in (False, True):
                resume({k: v for k, v in settings.items() if k != key}, mismatch=key, model_only=model_only)
        resume(settings)
        print(f"PASS {mode} exact logits with matching {saved_layout}", flush=True)

    for key in saved_layout:
        del payload["args"][key]
    torch.save(payload, states)
    resume(settings)
    print(f"PASS {mode} exact logits on legacy {args.norm_placement} checkpoint", flush=True)


@torch.no_grad()
def restore_zero_gain(topology, root, pipeline, fused, batch):
    settings = dict(norm="rmsnorm", norm_placement=SANDWICH_OUTSIDE, rmsnorm_fusion=fused,
                    sandwich_norm_depth_init={"attention": 0.5, "mlp": 0.75})
    args, engine = build(topology, pipeline, settings)
    args.save = str(root / f"saved-zero-{pipeline}-{fused}")

    def attention_gains(model):
        gains = [p for name, p in model.named_parameters() if name.endswith("attention_output_layernorm.scale")]
        assert len(gains) == args.num_layers and all((gain > 0).all() for gain in gains)
        return gains

    for gain in attention_gains(engine.module):
        gain.zero_()
    expected = engine.module(batch)
    save_ds_checkpoint(0, engine, args)

    with TestCase().assertLogs(level="WARNING") as messages:
        current, restored = build(topology, pipeline, dict(settings, load=args.save))
    assert any("including one restored from a checkpoint" in line for line in messages.output)
    assert current.sandwich_norm_depth_init == settings["sandwich_norm_depth_init"]
    assert current.rmsnorm_fusion == fused
    gains = attention_gains(restored.module)
    assert load_checkpoint(current, restored, None, None, iteration=0) == 0
    assert all(gain.count_nonzero().item() == 0 for gain in gains)
    torch.testing.assert_close(restored.module(batch), expected, rtol=0, atol=0)
    print(f"RESTORED_ZERO_GAIN pipeline={pipeline} fused={fused} warnings=observed logits=exact", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(503)
    ids = torch.arange(12, device="cuda")[None]
    batch = ids + 4, ids, torch.ones(1, 1, 12, 12, dtype=torch.bool, device="cuda").triu(1)
    try:
        with TemporaryDirectory() as directory:
            for pipeline in (False, True):
                exercise(topology, Path(directory), pipeline, dict(norm="non_parametric_rmsnorm",
                         norm_placement="post_norm_inside_residual", final_norm=False), batch)
                for placement in (SANDWICH_INSIDE, SANDWICH_OUTSIDE):
                    exercise(topology, Path(directory), pipeline, dict(norm="rmsnorm",
                             norm_placement=placement, final_norm=False,
                             sandwich_norm_depth_init={"attention": 0.25, "mlp": 0.75}), batch)
                for fused in (False, True):
                    restore_zero_gain(topology, Path(directory), pipeline, fused, batch)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
