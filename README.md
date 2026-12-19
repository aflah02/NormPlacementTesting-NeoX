# GPT-NeoX normalization placement testing

The feature suite ran on GPT-NeoX `d43ce68f52eaff48d8be22b69692769dac6d9a22`. The selected CPU suite passed all **196 tests**, and the norm-placement module passed all **65 tests** on the two-H100 host. In two runs of the 12-configuration training matrix, **11 configurations completed both runs**. The remaining configuration reproduced the fused final RMSNorm gather failure tracked in upstream issue #1653. [Feature revision](https://github.com/aflah02/gpt-neox/commit/d43ce68f52eaff48d8be22b69692769dac6d9a22) · [Pull request](https://github.com/EleutherAI/gpt-neox/pull/1649) · [Upstream issue #1653](https://github.com/EleutherAI/gpt-neox/issues/1653) · [Raw results](runs/final/)

## Local repository tests

The two pytest selections cover all 556 collected cases. The CPU run selected every case marked `cpu`. The GPU run selected the remaining cases using the repository’s `--forked` option.

| Local selection | Passed | Failed | Skipped | Expected failures |
| --- | ---: | ---: | ---: | ---: |
| CPU | 343 | 0 | 0 | 19 |
| GPU host | 36 | 1 | 98 | 59 |

Both HF pipeline checkpoint-conversion cases also passed on CUDA with `--forked` after receiving the `unforked` marker. Their `cpu` marker includes them in the CPU count. One skipped generation case requires four GPUs, and the host has two. [CPU run](runs/final/cpu-all.log) · [GPU run and converter checks](runs/final/gpu-all.log)

The sole repository-test failure was `test_pipeline_generation_matches_single_rank[2-1-1]`. With two pipeline stages, the test fixture accessed `position_embeddings` on an `EmbeddingPipe` that lacks it. The same case reproduced the same exception on upstream main at `f75b29d`. [Upstream reproduction](upstream_main_pipeline_generation/pytest.log)

## Unit test coverage

The norm-placement module has 65 pytest cases, down from 82. The 64 cases marked `cpu` run on CPU/Gloo, including the two-rank gradient comparison. The remaining case runs on a BF16-capable CUDA device with MegaBlocks and grouped GEMM. It compares outputs and gradients against the residual equation and checks that the real router and experts receive nonzero gradients. Tests that initialize CUDA in the pytest process use the repository’s `unforked` marker.

The reference equations exercise native NeoX attention and MLPs for all five placements, including all five native normalization families under each sandwich layout. The two-rank worker runs the reference in real singleton tensor-parallel groups, then compares eight sharded configurations. The cache test compares token-by-token decoding with the full sequence. Final-norm slots come from a constructed GPT2ModelPipe, and checkpoint metadata comes from files written by DeepSpeed.

On CPU/Gloo, coverage.py 7.6.0 measured **119 of 119 changed executable lines** and **93 of 93 branch outcomes originating on changed lines** across the seven production Python files in the PR. The previous suite covered 117 lines and 90 outcomes. Both measurements combine the pytest process and its two spawned ranks and count changes against upstream main at `f75b29d`. The added checks exercise a non-boolean final-norm flag at layer construction, depth initialization with zero layers, and successful export with explicit pre-norm settings. [Coverage by file](runs/final/unit-coverage.tsv) · [Raw branch coverage (gzip)](runs/final/unit-coverage.json.gz)

Five independent changes in disposable checkouts made the corresponding tests fail, including a missing row-bias gradient reduction and a warning that silently rewrote a gain. [Regression checks](runs/final/mutation-checks.tsv)

## Fused final RMSNorm and sequence parallelism

The default pre-norm trainer on upstream main also failed before its first update with native RMSNorm fusion and two-way sequence parallelism. Changing either setting alone let all three updates finish. The two-GPU logits example reproduced the error with default gains and no dataset. [Upstream issue #1653](https://github.com/EleutherAI/gpt-neox/issues/1653) · [Runnable example](upstream_main_fused_rmsnorm_gather/repro.py) · [Upstream trainer logs and configurations](upstream_main_fused_rmsnorm_gather/)

Two ranks training with `sandwich_norm_outside_residual`, positive attention and MLP gains, `rmsnorm_fusion=True`, `sequence_parallel=True` and the final norm enabled stopped before optimizer update 1. PyTorch reported an in-place modification of the BF16 tensor saved by `FusedRMSNormAffineFunctionBackward`. Both attempts produced the same error. [First trainer log](runs/final/train-sandwich_outside_flash_tp2_sp.log) · [Repeat](runs/final/repeat/train-sandwich_outside_flash_tp2_sp.log) · [Exact configuration](runs/final/train-sandwich_outside_flash_tp2_sp.yml)

Each control changed one setting in that configuration. [Control configurations and raw logs](runs/final/controls/) · [Control summary](runs/final/controls/training.tsv)

| Change | Outcome |
| --- | --- |
| Disable RMSNorm fusion | 3 updates |
| Disable sequence parallelism | 3 updates |
| Disable the final norm | 3 updates |
| Disable activation checkpointing | Same backward error before update 1 |
| Replace FlashAttention with global attention | Same backward error before update 1 |
| Use `sandwich_norm_inside_residual` | Same backward error before update 1 |

The logits layer gathers the final norm output along sequence dimension 1. That gather uses its input as one of the collective’s output buffers. A standalone two-rank BF16 probe measured the tensor version change from 0 to 1, then reproduced the exception in fused RMSNorm backward. Gathering along dimension 0, passing a clone, using native RMSNorm, and configuring the fused kernel to save its input each allowed backward to finish with finite, nonzero gradients. [Minimal probe](fused_gather.py) · [Five measured cases](runs/final/fused-gather.log) · [Gather implementation](https://github.com/aflah02/gpt-neox/blob/d43ce68f52eaff48d8be22b69692769dac6d9a22/megatron/mpu/mappings.py#L248)

## Training matrix

Each configuration ran twice through `deepy.py train.py` on WikiText-2 with BF16, gradient accumulation, dropout and activation checkpointing. TP and PP denote tensor and pipeline parallelism. The table shows the third-update language-model loss. The 22 successful jobs completed 66 updates with zero skipped or NaN iterations, and both workers exited cleanly in every successful job. The 909M case used 909,217,792 parameters, 16 layers, hidden size 2,048 and 512-token sequences. [First run with all three losses](runs/final/training.tsv) · [Repeat](runs/final/repeat/training.tsv) · [Training configurations](training.py)

| Configuration | First run | Repeat |
| --- | ---: | ---: |
| Default pre-norm, global attention, TP=2 | 10.58086 | 10.58086 |
| Outside post-norm, Transformer Engine attention and projections, final norm disabled, TP=2 | 10.64715 | 10.64715 |
| Inside post-norm, parallel residuals, FlashAttention and sequence parallelism, TP=2 | 10.69044 | 10.69044 |
| Inside sandwich RMSNorm, tied parallel residuals, FlashAttention and sequence parallelism, TP=2 | 10.62181 | 10.62181 |
| Inside sandwich LayerNorm, final norm disabled, PP=2 | 10.85575 | 10.85575 |
| Inside sandwich parameter-free RMSNorm, final norm disabled, TP=2 | 10.41068 | 10.41068 |
| Outside sandwich fused RMSNorm, FlashAttention and sequence parallelism, TP=2 | Failed at backward | Failed at backward |
| Outside sandwich ScaleNorm, TP=2 | 10.80658 | 10.80658 |
| Outside sandwich parameter-free LayerNorm, final norm disabled, PP=2 | 10.85227 | 10.85227 |
| Inside post-norm, two experts, Sinkhorn routing, TP=2 | 10.76050 | 10.76050 |
| Inside post-norm, packed-document masking, FlashAttention GQA, TP=2 | 10.72231 | 10.72231 |
| 909M inside sandwich RMSNorm, positive depth gains, FlashAttention, TP=2 | 10.82564 | 10.81220 |

## Checkpoints, inference and export

- Four models trained for two AdamW updates and produced bit-identical full-sequence logits after strict native resume. The largest absolute final-token difference in cached decoding was `1.79e-7`. All five layouts also passed the two-stage pipeline checkpoint test. [Checkpoint and cache results](runs/final/checkpoint.log) · [Pipeline results](runs/final/pipeline.log)
- Strict resume rejected changes to `norm_placement` or `final_norm`, including weight-only loads. Swapping the two sandwich placements failed in both directions. Config parsing rejected `sandwich_norm`, and neither explicit placement accepted that label in saved checkpoint metadata. All six focused checkpoint tests passed under optimized Python. [Native resume and exporter probes](runs/final/checkpoint.log) · [Sequential and pipeline compatibility](runs/final/compatibility.log) · [Optimized Python](runs/final/checkpoint-optimized.log) · [Argument tests](runs/final/cpu.log)
- Removing the two layout fields from a saved checkpoint still allowed loading with its matching configuration. For both sandwich placements, changing or omitting `sandwich_norm_depth_init` on resume preserved exact logits. A separate test saved zero attention gains, supplied positive initializers on restart, verified the load warning, then checked that every saved zero and the logits were restored exactly. This passed for sequential and pipeline models with fusion enabled and disabled. [Compatibility probe](checkpoint_compatibility.py) · [Results](runs/final/compatibility.log)
- All 15 converter CLI checks rejected unsupported layouts or a disabled final norm before creating an output directory across GPT-NeoX, Llama and Mistral. The generated argument descriptions and defaults matched for all three settings. The Python 3.10 documentation generator abbreviated the depth-initializer type to `Optional` where the reference says `typing.Optional[dict]`. [Exporter checks](runs/final/checkpoint.log) · [Documentation and validation checks](runs/final/docs.log)

## Zero-gain behavior

For `sandwich_norm_inside_residual`, the memory-efficient fused RMSNorm kernel returned a zero gradient for a zero attention or MLP gain. The corresponding unfused gradient norms were 37.03 and 31.57. After three SGD steps from two zero gains, the fused FP32 and BF16 gains were still zero. Both the unfused and fused save-input controls learned. The configuration warning reads “Set rmsnorm_fusion=False when training with a zero gain. Fused RMSNorm can leave that gain frozen.” [Gradient measurements](runs/final/fused-depth.log) · [Probe](fused_depth.py)

For `sandwich_norm_outside_residual`, zeroing either output gain made a bias-free two-block model produce all-zero outputs on all three steps with either kernel. The unfused model had zero gradients throughout. The fused model could still produce nonzero gradients, including a maximum absolute gradient of `4.10e7` with the attention gain zero. With both gains positive, all 16 parameter tensors received gradients on every step with either kernel. All nine cases passed their output and gradient checks. [Two-block training results](runs/final/sandwich-gains.log) · [Probe](sandwich_gains.py)

## Distributed gradients

The two-rank tensor- and sequence-parallel test compares outputs, input gradients and parameter gradients against an unsharded layer over eight configurations. CPU/Gloo and GPU/NCCL both passed with the same FP32 tolerances (`rtol=2e-4`, `atol=4e-5`). On CPU the worst error used 66.2% of its allowed tolerance across 112 tensor comparisons per rank. Disabling norm-gradient synchronization in a negative control made both ranks fail on `input_layernorm.weight.grad`, with absolute differences of 0.13 and 0.35. The default pre-norm block also matched the upstream reference bit-for-bit in six configurations across all state tensors, outputs and gradients. [CPU suite](runs/final/cpu.log) · [GPU module](runs/final/norm-placement-gpu.log) · [NCCL test](runs/final/nccl.log) · [FP32, FP64 and missing-sync controls](runs/final/cpu-diagnostic.log) · [Default parity](runs/final/parity.log)

The separate wrapped-norm bug tracked in issue #1651 also reproduced. All 19 placement/norm pairs matched forward outputs, while 41 rank-zero parameter-gradient comparisons showed extra reductions. Native trainable norms inside sandwich blocks matched their references. A wrapped final native norm received 2× gradients. Transformer Engine block norms received 2× gradients and their wrapped final norms received 4×. In the two-token Gloo example, the expected bias gradient was `[3, 3]` and the measured value was `[6, 6]`. [Upstream issue](https://github.com/EleutherAI/gpt-neox/issues/1651) · [NCCL measurements](runs/final/sequence-norms.log) · [Gloo reproduction](runs/final/wrapped-norm-gloo.log)

## Reproduce

Place this testing repository at `logs/norm_placement_1459_testing` in the GPT-NeoX checkout. From the GPT-NeoX root, select the tested revision and fetch the upstream reference used by the default-parity control.

```bash
git fetch https://github.com/aflah02/gpt-neox.git feature/norm-placement-1459
git switch --detach d43ce68f52eaff48d8be22b69692769dac6d9a22
git fetch https://github.com/EleutherAI/gpt-neox.git main:refs/remotes/upstream/main
git clone https://github.com/aflah02/NormPlacementTesting-NeoX.git logs/norm_placement_1459_testing
```

The runner uses Docker, two CUDA GPUs, and the `eleutherai/gpt-neox:main-te` image. The recorded environment used two NVIDIA H100 PCIe GPUs, PyTorch `2.3.0a0+ebedce2`, CUDA 12.3, DeepSpeed 0.16.5, Transformer Engine 1.12.0 and FlashAttention 2.5.6. The training profiles expect `gpt2-vocab.json`, `gpt2-merges.txt` and the WikiText-2 mmap pair `wikitext2_raw/wikitext2_raw_text_document.{bin,idx}` under `logs/inter_document_attention_1b_smoke/data/`, plus installed MoE dependencies or the local packages under `logs/weight_decay_exclude_testing/moe_packages/`. The host summary script uses Python 3 and PyYAML. [Environment](runs/final/environment.log) · [Profile runner](run.sh)

The repository-wide profiles expect a prepared test-data directory with the GPT-2 vocabulary and merges, `enwik8/enwik8_text_document.{bin,idx}`, and the standard tiktoken cache for `cl100k_base` in `tiktoken/`. Set `NEOX_TEST_DATA` to its absolute path, or use the checkout’s `data/` directory. The GPU profile uses pytest-forked. If it is installed outside the image, set `NEOX_TEST_PLUGINS` to a directory containing the plugin and its package metadata. The CPU selection makes the repository’s live HTTP HEAD request to the Enwik8 download URL. The GPU selection runs offline. [Repository test commands](repository_tests.sh)

```bash
suite=logs/norm_placement_1459_testing
export NEOX_IMAGE=eleutherai/gpt-neox@sha256:8996f97f0e34028a6f4370d8c2c4b2aab737fb761e1713ad1bffaf741c717277
bash "$suite/reproduce.sh" "$PWD/$suite/runs/reproduction"
```

The full runner continues through both repository-wide selections, the feature profiles, both training passes and all six controls. It returns nonzero when a probe or training job fails. To run one profile, use `RESULTS=/tmp/norm-results bash "$suite/run.sh" checkpoint`. To reproduce the training failure alone, replace `checkpoint` with `training sandwich_outside_flash_tp2_sp`. [Full runner](reproduce.sh) · [Training result checks](summarize_training.py)

To repeat the unit coverage measurement on CPU, set `branch = True`, `parallel = True` and `concurrency = multiprocessing` in the `[run]` section of a coverage.py configuration. Run `coverage run -m pytest -c tests/pytest.ini -q -m cpu tests/unit/test_norm_placement.py`, then `coverage combine` and `coverage json`. In the seven production files listed in the coverage table, count executable lines and branch outcomes whose starting line appears on the added side of `git diff --unified=0 f75b29d...HEAD`.
