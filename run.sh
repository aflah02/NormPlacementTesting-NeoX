#!/usr/bin/env bash
set -euo pipefail
group=${1:?choose cpu, cpu-all, gpu-all, nccl, norm-placement-gpu, cpu-diagnostic, training, checkpoint, compatibility, checkpoint-optimized, wrapped-norm-gloo, fused-gather, sandwich-gains, pipeline, parity, sequence-norms, fused-depth, docs, or environment}
shift
suite="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$suite/../.." && pwd)"
revision=$(git -C "$repo" rev-parse HEAD)
results=${RESULTS:-"$suite/runs/$(git -C "$repo" rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$results"
results="$(cd "$results" && pwd)"
image=${NEOX_IMAGE:-eleutherai/gpt-neox:main-te}
inside=/checkout/logs/norm_placement_1459_testing
devices=(--gpus all)
network=none
case "$group" in
  cpu)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES= --tmpfs /checkout/logs:rw,mode=1777)
    cmd=(python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra -m cpu
      tests/unit/test_{norm_placement,gpt_j_residual,parallel_mlp,residual_multipliers,convert_neox_to_hf_pipeline,output_layer_bias,qk_layernorm,v_norm}.py
      tests/neox_args/test_{derived_defaults,neoxargs_load,neoxargs_implementation}.py)
    ;;
  cpu-all|gpu-all)
    if [[ $group == cpu-all ]]; then
      devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
      network=bridge  # The repository suite checks the public Enwik8 download URL.
    fi
    devices+=(--volume "${NEOX_TEST_DATA:-$repo/data}:/test-data:ro")
    if [[ -n ${NEOX_TEST_PLUGINS:-} ]]; then
      devices+=(--volume "$NEOX_TEST_PLUGINS:/test-plugins:ro")
    fi
    cmd=(bash "$inside/repository_tests.sh" "$group") ;;
  cpu-diagnostic)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
    cmd=(python "$inside/cpu_diagnostic.py") ;;
  checkpoint-optimized)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
    cmd=(python -O -m pytest -q -c tests/pytest.ini -p no:cacheprovider tests/unit/test_norm_placement.py
      -k 'checkpoint_norm_settings or sandwich_checkpoint_requires_explicit_placement') ;;
  wrapped-norm-gloo)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
    cmd=(bash -ec 'sed -n "/^\`\`\`python$/,/^\`\`\`$/ { /^\`\`\`/d; p; }" "$1" > /tmp/repro_norm_grad.py
      exec torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29531 /tmp/repro_norm_grad.py' bash
      "$inside/upstream_main_sequence_norms/issue.md") ;;
  compatibility)
    cmd=(env MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 python "$inside/checkpoint_compatibility.py") ;;
  docs)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
    cmd=(python "$inside/docs.py") ;;
  pipeline)
    devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=)
    cmd=(python "$inside/pipeline_roundtrip.py") ;;
  fused-gather) cmd=(torchrun --master-addr=127.0.0.1 --master-port=29531 --nproc-per-node=2 "$inside/fused_gather.py") ;;
  fused-depth) cmd=(python "$inside/fused_depth.py") ;;
  sequence-norms) cmd=(bash "$inside/sequence_norms.sh") ;;
  nccl) cmd=(python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra tests/unit/test_norm_placement.py::test_native_norm_placement_tp_and_sp) ;;
  norm-placement-gpu) cmd=(env PYTHONPATH=/checkout:/checkout/logs/weight_decay_exclude_testing/moe_packages python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra tests/unit/test_norm_placement.py) ;;
  sandwich-gains) cmd=(python -m pytest -c tests/pytest.ini -s -q -p no:cacheprovider "$inside/sandwich_gains.py") ;;
  training) cmd=(python "$inside/training.py" /results "$@") ;;
  checkpoint) cmd=(env MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 python "$inside/checkpoint.py") ;;
  parity) devices=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=); cmd=(bash "$inside/parity.sh") ;;
  environment) cmd=(python -c 'import torch, platform, importlib.metadata as m; print(platform.python_version(), torch.__version__, torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); print([(k,m.version(k)) for k in ["deepspeed","flash-attn","transformer-engine","transformers"]])') ;;
  *) echo "Unknown group $group" >&2; exit 2 ;;
esac
log_name=$group
if [[ $group == training && $# == 1 ]]; then log_name="training-$1"; fi
{
  echo "GPT-NeoX $revision | profile $group"
  docker run --rm --user "${NEOX_TEST_USER:-0:0}" --network "$network" --shm-size 2g "${devices[@]}" \
  --volume "$repo:/checkout:ro" --volume "$results:/results" --workdir /checkout \
  --env PYTHONDONTWRITEBYTECODE=1 --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory \
  --env GIT_CONFIG_VALUE_0=/checkout --env PYTHONPATH=/checkout --env OMP_NUM_THREADS=1 \
  --env HF_HUB_OFFLINE=1 --env HOME=/tmp --entrypoint "${cmd[0]}" "$image" "${cmd[@]:1}"
} 2>&1 | tee "$results/$log_name.log"
