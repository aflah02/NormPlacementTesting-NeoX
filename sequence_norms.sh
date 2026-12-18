#!/usr/bin/env bash
set -eu
probe=/checkout/logs/norm_placement_1459_testing/sequence_norms.py
base="$(git merge-base upstream/main HEAD)"
work="$(mktemp -d)"
git archive "$base" | tar -x -C "$work"
status=0
for version in base head; do
    if [[ $version == base ]]; then cd "$work"; opts=(--base); else cd /checkout; opts=(); fi
    PYTHONPATH="$PWD" python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
        --master-addr=127.0.0.1 --master-port=29531 "$probe" "${opts[@]}" || status=$?
done
exit "$status"
