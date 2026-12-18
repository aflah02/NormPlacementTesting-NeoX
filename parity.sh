#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/norm_placement_1459_testing
work="$(mktemp -d)"
base="$(git merge-base upstream/main HEAD)"
for ref in "$base" HEAD; do
    mkdir "$work/$ref"
    git archive "$ref" | tar -x -C "$work/$ref"
    (cd "$work/$ref" && PYTHONPATH="$work/$ref" python "$suite/defaults.py" "$work" "$ref")
done
