#!/usr/bin/env bash
# Run every profile even if an earlier probe reproduces a failure.
set -eu
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
results=${1:?pass a results directory}
mkdir -p "$results"
results=$(cd "$results" && pwd)
revision=$(git -C "$repo" rev-parse HEAD)
git -C "$repo" diff --quiet HEAD || { echo "Commit the NeoX changes before recording a revision." >&2; exit 2; }
failed=0

run_profile() {
    local out=$1
    shift
    if ! RESULTS="$out" bash "$suite/run.sh" "$@"; then
        failed=1
    fi
}

for group in environment cpu-all gpu-all cpu norm-placement-gpu nccl parity cpu-diagnostic docs checkpoint \
    checkpoint-optimized compatibility pipeline sandwich-gains fused-depth sequence-norms wrapped-norm-gloo fused-gather; do
    run_profile "$results" "$group"
done
for out in "$results" "$results/repeat"; do
    run_profile "$out" training
    python3 "$suite/summarize_training.py" "$out" > "$out/training.tsv" || failed=1
done
run_profile "$results/controls" training controls
python3 "$suite/summarize_training.py" "$results/controls" --controls > "$results/controls/training.tsv" || failed=1

if [[ $(git -C "$repo" rev-parse HEAD) != "$revision" ]] || ! git -C "$repo" diff --quiet HEAD; then
    echo "NeoX sources changed during this run." >&2
    exit 2
fi
exit "$failed"
