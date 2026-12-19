"""Measure the distributed test's error budget and verify it detects a missing reduction."""
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tests.unit.test_norm_placement import _run_distributed_norm_placement
from tests.unit.test_qk_layernorm import _spawn_two_ranks


def measure(rank, world_size, store_path):
    precision = os.environ["NORM_DIAGNOSTIC_PRECISION"]
    if precision == "fp64":
        from norm_placement_fp64 import _run_distributed_norm_placement as worker
    else:
        worker = _run_distributed_norm_placement

    worst = 0.0
    name = ""
    count = 0
    assert_close = torch.testing.assert_close

    def compare(actual, expected, **options):
        nonlocal worst, name, count
        limit = options["atol"] + options["rtol"] * expected.abs()
        ratio = float(((actual - expected).abs() / limit).max())
        count += 1
        if ratio > worst:
            worst, name = ratio, options["msg"]("").strip()
        assert_close(actual, expected, **options)

    with patch.object(torch.testing, "assert_close", compare):
        worker(rank, world_size, store_path)
    print(f"{precision} rank={rank} tensors={count} max_error_over_limit={worst:.6g} {name}", flush=True)


def missing_sync(rank, world_size, store_path):
    with patch("megatron.model.utils.mark_norms_for_sequence_parallel_grad_sync"):
        try:
            _run_distributed_norm_placement(rank, world_size, store_path)
        except AssertionError as exc:
            message = str(exc)
            if "layernorm.weight.grad" not in message or "sequence_parallel=True" not in message:
                raise
            print(f"DETECTED_MISSING_SYNC rank={rank} {message}", flush=True)
        else:
            raise AssertionError("The distributed test accepted an unsynchronized gradient")


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        # Replay the committed worker in FP64 with identical weights, inputs and tolerance settings.
        source = inspect.getsource(_run_distributed_norm_placement)
        assert source.count("dtype=torch.float32") == 3
        (root / "norm_placement_fp64.py").write_text(
            "from tests.unit.test_norm_placement import *\n" +
            source.replace("dtype=torch.float32", "dtype=torch.float64")
        )
        sys.path.insert(0, scratch)
        for mode in ("fp32", "fp64", "missing-sync"):
            directory = root / mode
            directory.mkdir()
            os.environ["NORM_DIAGNOSTIC_PRECISION"] = mode
            _spawn_two_ranks(missing_sync if mode == "missing-sync" else measure, directory)
