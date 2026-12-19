"""Launch the public NeoX trainer on the local WikiText-2 corpus."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[1]
DATA = REPO / "logs/inter_document_attention_1b_smoke/data"
MOE = REPO / "logs/weight_decay_exclude_testing/moe_packages"
OUTSIDE = "post_norm_outside_residual"
INSIDE = "post_norm_inside_residual"
SANDWICH_INSIDE = "sandwich_norm_inside_residual"
SANDWICH_OUTSIDE = "sandwich_norm_outside_residual"
FLASH = [[["flash"], "all"]]

CASES = {
    "pre_tp2": {},
    "outside_te_tp2": dict(norm_placement=OUTSIDE, final_norm=False, te_mha=True,
                           te_rowparallel=True, te_columnparallel=True),
    "inside_flash_tp2_sp": dict(norm_placement=INSIDE, gpt_j_residual=True,
                                attention_config=FLASH, sequence_parallel=True),
    "sandwich_flash_tp2_sp": dict(norm_placement=SANDWICH_INSIDE, norm="rmsnorm",
                                  gpt_j_residual=True, gpt_j_tied=True,
                                  attention_config=FLASH, sequence_parallel=True,
                                  sandwich_norm_depth_init={"attention": 0.5, "mlp": 0.75}),
    "sandwich_pp2": dict(norm_placement=SANDWICH_INSIDE, final_norm=False,
                         pipe_parallel_size=2, model_parallel_size=1, num_layers=4),
    "sandwich_inside_param_free_tp2": dict(norm_placement=SANDWICH_INSIDE,
                                          norm="non_parametric_rmsnorm", final_norm=False),
    "sandwich_outside_flash_tp2_sp": dict(norm_placement=SANDWICH_OUTSIDE, norm="rmsnorm",
                                          rmsnorm_fusion=True, attention_config=FLASH,
                                          sequence_parallel=True,
                                          sandwich_norm_depth_init={"attention": 0.5, "mlp": 0.75}),
    "sandwich_outside_scalenorm_tp2": dict(norm_placement=SANDWICH_OUTSIDE, norm="scalenorm"),
    "sandwich_outside_param_free_pp2": dict(norm_placement=SANDWICH_OUTSIDE,
                                            norm="non_parametric_layernorm", final_norm=False,
                                            pipe_parallel_size=2, model_parallel_size=1, num_layers=4),
    "inside_moe_tp2": dict(norm_placement=INSIDE, gpt_j_residual=True,
                           moe_num_experts=2, moe_top_k=1, moe_router_type="sinkhorn",
                           use_bias_in_mlp=False, activation="swiglu"),
    "inside_packed_tp2": dict(norm_placement=INSIDE, attention_config=FLASH, pipe_parallel_size=0,
                              inter_document_attention_masking=True, num_kv_heads=2),
    "sandwich_1b_tp2": dict(norm_placement=SANDWICH_INSIDE, norm="rmsnorm",
                            sandwich_norm_depth_init={"attention": 0.5, "mlp": 0.75},
                            attention_config=FLASH, num_layers=16, hidden_size=2048,
                            num_attention_heads=16, seq_length=512, max_position_embeddings=512,
                            train_micro_batch_size_per_gpu=1),
}
OUTSIDE_FUSED = CASES["sandwich_outside_flash_tp2_sp"]
CONTROLS = {
    "outside_unfused": OUTSIDE_FUSED | dict(rmsnorm_fusion=False),
    "outside_no_sp": OUTSIDE_FUSED | dict(sequence_parallel=False),
    "outside_no_checkpoint": OUTSIDE_FUSED | dict(checkpoint_activations=False),
    "outside_no_final_norm": OUTSIDE_FUSED | dict(final_norm=False),
    "outside_global_attention": OUTSIDE_FUSED | dict(attention_config=[[["global"], "all"]]),
    "inside_fused": OUTSIDE_FUSED | dict(norm_placement=SANDWICH_INSIDE),
}
STEP = re.compile(r"iteration\s+(\d+)/\s*(\d+)\s*\|.*?lm_loss:\s*(\S+)\s*\|"
                  r"\s*number of skipped iterations:\s*(\d+)\s*\|\s*number of nan iterations:\s*(\d+)")

def run(results, names):
    base = dict(num_gpus=2, model_parallel_size=2, pipe_parallel_size=1,
                num_layers=2, hidden_size=128, num_attention_heads=4, seq_length=64,
                max_position_embeddings=64, pos_emb="rotary", rotary_pct=1.0,
                norm="layernorm", attention_config=[[["global"], "all"]],
                gpt_j_residual=False, use_bias_in_mlp=True, use_bias_in_attn_linear=True,
                hidden_dropout=0.1, attention_dropout=0.1, bias_dropout_fusion=True,
                bias_gelu_fusion=False, precision="bfloat16", bf16={"enabled": True},
                data_types={"grad_accum_dtype": "fp32"}, fp32_allreduce=True,
                checkpoint_activations=True, checkpoint_num_layers=1, partition_activations=False,
                train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=2,
                optimizer={"type": "Adam", "params": {"lr": 0.00025}}, train_iters=3,
                lr_decay_iters=3, eval_iters=0, log_interval=1, use_wandb=False, seed=1234,
                tokenizer_type="GPT2BPETokenizer", vocab_file="data/gpt2-vocab.json",
                merge_file="data/gpt2-merges.txt", data_path="data/wiki", split="90,5,5",
                data_impl="mmap", dataset_impl="gpt2", num_workers=0)
    failures = []
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        with subprocess.Popen(["git", "-C", str(REPO), "archive", "HEAD"], stdout=subprocess.PIPE) as p:
            subprocess.run(["tar", "-xf", "-", "-C", scratch], stdin=p.stdout, check=True)
            assert p.wait() == 0
        data = work / "data"
        data.mkdir(exist_ok=True)
        for suffix in ("idx", "bin"):
            shutil.copy(DATA / f"wikitext2_raw/wikitext2_raw_text_document.{suffix}", data / f"wiki.{suffix}")
        for filename in ("gpt2-merges.txt", "gpt2-vocab.json"):
            shutil.copy(DATA / filename, data / filename)
        env = dict(os.environ, PYTHONPATH=f"{work}:{MOE}", WANDB_MODE="disabled",
                   GIT_DIR=str(REPO / ".git"), GIT_WORK_TREE=str(REPO),
                   GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0="*")
        for name in names:
            config = base | (CASES | CONTROLS)[name]
            path = results / f"train-{name}.yml"
            path.write_text(yaml.safe_dump(config))
            log = results / f"train-{name}.log"
            with log.open("w") as stream:
                proc = subprocess.run([sys.executable, "deepy.py", "train.py", str(path)], cwd=work,
                                      env=env, stdout=stream, stderr=subprocess.STDOUT)
            rows = STEP.findall(log.read_text())
            valid = (proc.returncode == 0 and [int(i) for i, *_ in rows] == [1, 2, 3]
                     and all(int(total) == 3 and math.isfinite(float(loss)) and int(skipped) == int(nan) == 0
                             for _, total, loss, skipped, nan in rows))
            print(json.dumps(dict(case=name, passed=valid, exit=proc.returncode,
                                  losses=[float(row[2]) for row in rows])), flush=True)
            if not valid:
                failures.append(name)
    return int(bool(failures))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    names = CONTROLS if args.cases == ["controls"] else (args.cases or CASES)
    sys.exit(run(args.results, names))
