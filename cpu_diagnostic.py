"""Measure numerical error and exercise a missing reduction in an isolated checkout."""
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from tests.unit.test_norm_placement import _distributed_comparisons, _run_distributed_norm_placement
from tests.unit.test_qk_layernorm import _spawn_two_ranks


def measure(rank, world_size, store):
    precision = os.environ["NORM_DIAGNOSTIC_PRECISION"]
    dtype = torch.float64 if precision == "fp64" else torch.float32
    worst, name, count = 0.0, "", 0
    for label, actual, expected in _distributed_comparisons(rank, world_size, store, dtype):
        limit = 4e-5 + 2e-4 * expected.abs()
        ratio = float(((actual - expected).abs() / limit).max())
        if ratio > worst:
            worst, name = ratio, label
        torch.testing.assert_close(actual, expected, atol=4e-5, rtol=2e-4)
        count += 1
    print(f"{precision} rank={rank} tensors={count} max_error_over_limit={worst:.6g} {name}", flush=True)


def missing_sync(rank, world_size, store):
    try:
        _run_distributed_norm_placement(rank, world_size, store)
    except AssertionError as exc:
        if "layernorm.weight.grad" not in str(exc) or "sequence_parallel=True" not in str(exc):
            raise
        print(f"DETECTED_MISSING_SYNC rank={rank} {exc}", flush=True)
    else:
        raise AssertionError("The distributed test accepted an unsynchronized gradient")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if sys.argv[1:] == ["missing-sync"]:
            _spawn_two_ranks(missing_sync, root)
        else:
            for mode in ("fp32", "fp64"):
                store_dir = root / mode
                store_dir.mkdir()
                os.environ["NORM_DIAGNOSTIC_PRECISION"] = mode
                _spawn_two_ranks(measure, store_dir)

            # Remove the actual synchronization hook only in a fresh source checkout.
            archive = root / "source.tar"
            subprocess.run(["git", "archive", "HEAD", "-o", str(archive)], check=True)
            with tarfile.open(archive) as checkout:
                checkout.extractall(root)
            source = root / "megatron/model/utils.py"
            line = "param.register_hook(reduce_weight_grads_from_model_parallel_region)"
            text = source.read_text()
            assert text.count(line) == 1
            source.write_text(text.replace(line, "pass"))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "missing-sync"],
                           cwd=root, env=dict(os.environ, PYTHONPATH=str(root)), check=True)
