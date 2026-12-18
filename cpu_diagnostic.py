"""Repeat the upstream distributed test with per-tensor error reporting."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

review_commit = "1ebaaac093c9dec40bf2b35de97fcd029430f849"
source = subprocess.check_output(
    ["git", "show", f"{review_commit}:tests/unit/test_norm_placement.py"], text=True
)
start = source.index("                def check(actual, expected):")
end = source.index("                reference_params =", start)
source = source[:start] + '''                def check(actual, expected, name):
                    absolute = (actual - expected).abs()
                    limit = 2e-5 + 2e-4 * expected.abs()
                    violations = absolute > limit
                    if violations.any():
                        index = (absolute / limit).argmax()
                        print("VIOLATION", placement, "parallel", parallel, "sp", sequence_parallel,
                              "rank", rank, name, "n", int(violations.sum()), "actual", float(actual.flatten()[index]),
                              "reference", float(expected.flatten()[index]), "abs", float(absolute.flatten()[index]),
                              "allowed", float(limit.flatten()[index]), flush=True)

                check(output, local_sequence(expected), "output")
                check(local_x.grad, local_sequence(full_x.grad), "input.grad")
''' + source[end:]
source = source.replace("check(param.grad, ref_grad)", "check(param.grad, ref_grad, name)")
with TemporaryDirectory() as tmp:
    for precision in ("fp32", "fp64"):
        print("PRECISION", precision, flush=True)
        variant = source
        if precision == "fp64":
            variant = variant.replace(").to(device)\n                    mark_norms", ").to(device).double()\n                    mark_norms")
            variant = variant.replace(".view(4, 1, 8)", ".view(4, 1, 8).double()")
        path = Path(tmp) / f"test_diagnostic_{precision}.py"
        path.write_text(variant)
        subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-qs",
                        f"{path}::test_native_norm_placement_tp_and_sp"],
                       check=True, env=dict(os.environ, PYTHONPATH=f"{tmp}:{Path.cwd()}"))
