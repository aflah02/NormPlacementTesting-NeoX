#!/usr/bin/env bash
set -euo pipefail
exec python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
    --master-addr=127.0.0.1 --master-port=29531 "$(dirname "$0")/sequence_norms.py"
