"""Run the repository's strict two-stage checkpoint round trip on five layouts."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

original = Path("tests/unit/test_pipeline_tied_embeddings.py").read_text()
anchor = "    args = NeoXArgs.from_dict(config)"
assert original.count(anchor) == 1
variant = original.replace(anchor, '''    config.update(norm_placement=os.environ["PROBE_PLACEMENT"],
                  final_norm=os.environ["PROBE_FINAL"] == "1")
    args = NeoXArgs.from_dict(config)''')
with TemporaryDirectory() as tmp:
    test = Path(tmp) / "test_pipeline_roundtrip.py"
    test.write_text(variant)
    cases = [("pre_norm", True), ("post_norm_inside_residual", True),
             ("post_norm_outside_residual", False), ("sandwich_norm_inside_residual", False),
             ("sandwich_norm_outside_residual", False)]
    for placement, final in cases:
        print("PIPELINE", placement, "final_norm", final, flush=True)
        env = dict(os.environ, PROBE_PLACEMENT=placement, PROBE_FINAL=str(int(final)),
                   PYTHONPATH=f"{tmp}:{Path.cwd()}")
        subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                        str(test)], check=True, env=env)
