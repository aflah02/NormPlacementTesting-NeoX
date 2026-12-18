# GPT-NeoX normalization placement testing

Tests, training configurations and raw results for GPT-NeoX's normalization placement feature. At the reviewed branch tip, new checkpoints validate the normalization layout, fused RMSNorm warns about zero gains, and the distributed test uses the same FP32 tolerances on both backends. All 185 tests in the selected CPU suite passed, and all nine distributed configurations passed on two H100s. [Pull request #1649](https://github.com/EleutherAI/gpt-neox/pull/1649) · [Tested feature commit `095dcac`](https://github.com/aflah02/gpt-neox/commit/095dcac6f40d0a48f8ccd987992c47e5d14a77fc) · [CPU results](runs/095dcac/cpu.log) · [GPU results](runs/095dcac/nccl.log)

The initial review and training matrix used `1ebaaac` against upstream main at `f75b29d`. The separate sequence-parallel gradient bug also reproduces on main and is tracked in issue #1651. [Initial feature commit](https://github.com/aflah02/gpt-neox/commit/1ebaaac093c9dec40bf2b35de97fcd029430f849) · [Upstream commit](https://github.com/EleutherAI/gpt-neox/commit/f75b29dcea221f8a79f10efcf2902442a2882056) · [Upstream issue #1651](https://github.com/EleutherAI/gpt-neox/issues/1651)

## Checkpoint resume

Since `6e4817f`, new native checkpoints store `norm_placement` and `final_norm`. A strict resume rejects a mismatch even when all state-dict keys and shapes match. Legacy checkpoints that lack the fields still load. `sandwich_norm_depth_init` only initializes learned gain tensors, which the checkpoint restores. Changing or omitting that initializer on resume reproduced the saved logits exactly. [Fix](https://github.com/aflah02/gpt-neox/commit/6e4817f6d2bd4f0dfc195493a805293389c3b094) · [Sequential, pipeline and model-only checks](runs/checkpoint-resume-fix/compatibility.log) · [Optimized Python checks](runs/checkpoint-resume-fix/unit-optimized.log)

The original probe trained for two AdamW updates, saved the weights, then compared logits on the same 12 tokens. All three mismatches below are now rejected. [Original measurements](runs/1ebaaac/checkpoint.log) · [Results after the fix](runs/checkpoint-resume-fix/checkpoint.log) · [Reproducer](checkpoint.py)

| Saved setting | Resumed setting | Original maximum absolute logit difference |
| --- | --- | ---: |
| Inside-residual post-norm | Same placement | 0 |
| Inside-residual post-norm | Omitted placement, defaults to pre-norm | 0.364260 |
| Inside-residual post-norm | Outside-residual post-norm | 1.154423 |
| Parameter-free RMSNorm, final norm disabled | Same setting | 0 |
| Parameter-free RMSNorm, final norm disabled | Omitted flag, defaults to enabled | 0.742872 |

## Zero gains with fused RMSNorm

Set rmsnorm_fusion=False when training with a zero gain. Fused RMSNorm can leave that gain frozen.

For sandwich RMSNorm with fusion enabled, configuration validation now warns when either output gain is explicitly zero or a checkpoint load could restore a zero gain. The user's fusion setting is preserved. All eight warning cases passed. [Warning implementation](https://github.com/aflah02/gpt-neox/blob/095dcac6f40d0a48f8ccd987992c47e5d14a77fc/megatron/neox_arguments/arguments.py#L1878-L1889) · [Warning tests](runs/fused-gain-warning/norm-placement.log) · [Argument reference](https://github.com/aflah02/gpt-neox/blob/095dcac6f40d0a48f8ccd987992c47e5d14a77fc/configs/neox_arguments.md#L418)

With only the attention gain initialized to zero, the unfused gain gradient had L2 norm **37.03**. With only the MLP gain zero, it was **31.57**. The default memory-efficient fused backward returned zero in both cases, although forward outputs matched. After three SGD steps, both initially zero gains were still zero in fused FP32 and BF16. The unfused FP32 gain norms reached **1.199** and **1.104**. [Gradient and training measurements](runs/fused-gain-warning/fused-depth.log) · [Reproducer and save-input control](fused_depth.py)

## Distributed FP32 comparison

The sharded and unsharded layers are compared on two ranks, using the same FP32 inputs, weights and tolerances on CPU/Gloo and GPU/NCCL (`rtol=2e-4`, `atol=4e-5`). At `1ebaaac`, one element of `attention.dense.bias.grad` on each CPU rank differed by `3.43e-5`, exceeding the old combined tolerance of `3.19e-5`. The shared absolute tolerance now covers that roundoff. Removing sequence-parallel normalization gradient synchronization in a control run still failed the test, with a `0.13` error in `input_layernorm.weight.grad`. [Distributed test](https://github.com/aflah02/gpt-neox/blob/095dcac6f40d0a48f8ccd987992c47e5d14a77fc/tests/unit/test_norm_placement.py#L482-L606) · [Original FP32 diagnostic](runs/1ebaaac/cpu-diagnostic.log) · [Missing-sync control](runs/shared-fp32-tolerance/missing-sync.log)

## Wrapped normalization gradients on upstream main

Sequence parallelism can register multiple sum all-reduce hooks on the same parameter when a normalization wrapper and its child are both visited. In the two-token CPU/Gloo example, the per-rank bias contributions are `[1, 1]` and `[2, 2]`. Both ranks received `[6, 6]` instead of the expected `[3, 3]` on upstream main and on the August 2024 commit that introduced sequence parallelism. [GitHub issue](https://github.com/EleutherAI/gpt-neox/issues/1651) · [Runnable example](upstream_main_sequence_norms/issue.md) · [Main output](upstream_main_sequence_norms/gloo.log) · [2024 output](upstream_main_sequence_norms/gloo-2024.log)

On main, two H100s reproduced the following gradient scales relative to an unsharded pre-norm model. Forward outputs matched in each case. The feature-branch probe also found 2× Transformer Engine block norm gradients in both post-norm layouts and 1× gradients for the four native sandwich RMSNorm modules. [Main GPU measurements](upstream_main_sequence_norms/nccl.log) · [Feature-branch measurements](runs/1ebaaac/sequence-norms.log) · [Hook registration](https://github.com/EleutherAI/gpt-neox/blob/f75b29dcea221f8a79f10efcf2902442a2882056/megatron/model/utils.py#L292-L334)

| Normalization on upstream main | Inside transformer block | Final normalization in `NormPipe` |
| --- | ---: | ---: |
| Native LayerNorm | 1× | 2× |
| Transformer Engine LayerNorm | 2× | 4× |
| Transformer Engine RMSNorm | 2× | 4× |

## Additional verification

| Check | Result |
| --- | --- |
| CPU regression suite | 185 passed across 11 modules at `095dcac`. The original review had 173 passes and one failure. [Current run](runs/095dcac/cpu.log) · [Original run](runs/1ebaaac/cpu.log) |
| Two-H100 comparison | All nine native block cases passed in one NCCL test at `095dcac`, including outputs, input gradients and parameter gradients. [GPU run](runs/095dcac/nccl.log) |
| Default placement against upstream | State tensors, outputs, input gradients and parameter gradients were bit-identical in six CPU FP32 configurations covering LayerNorm and RMSNorm with sequential, parallel and tied residuals. [Comparison log](runs/1ebaaac/parity.log) |
| Matched resume and cached inference | Three trained models reproduced full-sequence logits exactly after a strict resume. Incremental decoding matched the final token within `1.79e-7`. [Checkpoint log](runs/checkpoint-resume-fix/checkpoint.log) |
| Two-stage checkpoints | A two-rank Gloo test restored every parameter for all four placements, including two cases with final normalization disabled. [Pipeline log](runs/1ebaaac/pipeline.log) |
| Hugging Face export | All 12 CLI checks rejected unsupported layouts before creating an output directory across GPT-NeoX, Llama and Mistral. [Converter results](runs/checkpoint-resume-fix/checkpoint.log) |

The generated argument descriptions and defaults matched the reference. The field descriptions omit some validation rules for Transformer Engine projections and MoE with sequence sharding. The Python 3.10 generator also renders the depth-gain type as `Optional` where the reference spells out `typing.Optional[dict]`. [Argument reference](https://github.com/aflah02/gpt-neox/blob/095dcac6f40d0a48f8ccd987992c47e5d14a77fc/configs/neox_arguments.md) · [Documentation checks](runs/fused-gain-warning/docs.log)

## Training matrix at `1ebaaac`

Each of the eight configurations ran twice for three optimizer updates on two H100 PCIe GPUs, using `deepy.py train.py`, BF16, gradient accumulation, dropout, activation checkpointing and WikiText-2. All 48 updates completed with zero skipped or NaN iterations. The seven smaller cases reproduced all three losses to the printed precision. The 909,217,792-parameter sandwich run used 16 layers, hidden size 2,048 and a 512-token sequence. Its final loss was 10.81319 in the first run and 10.82919 in the repeat. The table gives the first run. [First run](runs/1ebaaac/training.tsv) · [Repeat](runs/1ebaaac/repeat/training.tsv) · [Effective YAML and trainer logs](runs/1ebaaac/) · [Training script](training.py)

| Configuration | Step 1 loss | Step 2 loss | Step 3 loss |
| --- | ---: | ---: | ---: |
| [Default pre-norm, native global attention, TP=2](runs/1ebaaac/train-pre_tp2.log) | 10.85584 | 10.66611 | 10.58086 |
| [Outside-residual post-norm, TE attention and projections, TP=2, final norm disabled](runs/1ebaaac/train-outside_te_tp2.log) | 10.85812 | 10.66880 | 10.64715 |
| [Inside-residual post-norm, parallel residuals, FlashAttention, TP=2 with sequence sharding](runs/1ebaaac/train-inside_flash_tp2_sp.log) | 10.88465 | 10.74734 | 10.69044 |
| [Sandwich RMSNorm with depth gains, tied parallel residuals, FlashAttention, TP=2 with sequence sharding](runs/1ebaaac/train-sandwich_flash_tp2_sp.log) | 10.85251 | 10.66394 | 10.62181 |
| [Sandwich LayerNorm, two pipeline stages, final norm disabled](runs/1ebaaac/train-sandwich_pp2.log) | 11.06149 | 11.26864 | 10.85575 |
| [Inside-residual post-norm, parallel residuals, two experts with the Sinkhorn router, TP=2](runs/1ebaaac/train-inside_moe_tp2.log) | 10.85727 | 10.88378 | 10.76050 |
| [Inside-residual post-norm, packed-document masking, FlashAttention GQA, sequential engine, TP=2](runs/1ebaaac/train-inside_packed_tp2.log) | 10.86563 | 10.83198 | 10.72231 |
| [909M-parameter sandwich RMSNorm, depth gains, FlashAttention, TP=2](runs/1ebaaac/train-sandwich_1b_tp2.log) | 11.34513 | 12.20493 | 10.81319 |

The first matrix wrapper exited early after seven successful jobs. The eighth case ran separately, and the TSV checks both worker exits and all three optimizer updates for each case. The repeat ran all eight cases in one invocation. [First wrapper output](runs/1ebaaac/setup/training-wrapper.log) · [Eighth run](runs/1ebaaac/training-inside_packed_tp2.log) · [Repeat output](runs/1ebaaac/repeat/training.log)

## Reproduce

Clone this repository under `logs/norm_placement_1459_testing` in the feature checkout. The runner mounts that checkout and uses its `upstream/main` ref for baseline comparisons.

```bash
git clone --branch feature/norm-placement-1459 https://github.com/aflah02/gpt-neox.git
cd gpt-neox
git switch --detach 095dcac6f40d0a48f8ccd987992c47e5d14a77fc
git remote add upstream https://github.com/EleutherAI/gpt-neox.git
git fetch upstream main:refs/remotes/upstream/main
git clone https://github.com/aflah02/NormPlacementTesting-NeoX.git logs/norm_placement_1459_testing
```

Run profiles from the GPT-NeoX root. The recorded image was `eleutherai/gpt-neox:main-te`, digest `sha256:8996f97f0e34028a6f4370d8c2c4b2aab737fb761e1713ad1bffaf741c717277`, with PyTorch `2.3.0a0+ebedce2`, CUDA 12.3 and Transformer Engine 1.12.0. The CPU suite uses Gloo. The NCCL and training profiles use two GPUs. [Environment](runs/1ebaaac/environment.log) · [Runner](run.sh)

```bash
suite=logs/norm_placement_1459_testing
export RESULTS="$PWD/$suite/runs/reproduction"
bash "$suite/run.sh" cpu
bash "$suite/run.sh" nccl
bash "$suite/run.sh" checkpoint
```

Other profiles include `environment`, `docs`, `parity` and `pipeline`. The `cpu-diagnostic` profile reads the original test at `1ebaaac` to reproduce the old FP32 discrepancy. The `fused-depth` and `sequence-norms` probes return nonzero when they detect the gradient discrepancies described above.

The training profile expects GPT-2 vocabulary and merge files and the WikiText-2 mmap data under `logs/inter_document_attention_1b_smoke/data` in the GPT-NeoX checkout. The MoE case also uses the local binaries under `logs/weight_decay_exclude_testing/moe_packages`. With these inputs available, run the full matrix below or append a case name such as `sandwich_1b_tp2` to the training command. To repeat the historical training measurements, select GPT-NeoX commit `1ebaaac` first.

```bash
bash "$suite/run.sh" training
python "$suite/summarize_training.py" "$RESULTS" > "$RESULTS/training.tsv"
```
