"""Build a TSV from the trainer output and verify every worker exited cleanly."""
import csv
import math
from pathlib import Path
import re
import sys

import yaml

from training import CASES, STEP

root = Path(sys.argv[1])
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["case", "parameters", "workers_exited", "step_1_loss", "step_2_loss",
                 "step_3_loss", "skipped_iterations", "nan_iterations"])
for name in CASES:
    config = yaml.safe_load((root / f"train-{name}.yml").read_text())
    log = (root / f"train-{name}.log").read_text()
    rows = STEP.findall(log)
    assert [(int(i), int(n)) for i, n, *_ in rows] == [(1, 3), (2, 3), (3, 3)], name
    losses = [float(row[2]) for row in rows]
    assert all(math.isfinite(loss) for loss in losses), name
    skipped = sum(int(row[3]) for row in rows)
    nan = sum(int(row[4]) for row in rows)
    assert skipped == nan == 0, name
    pids = set(re.findall(r"Process (\d+) exits successfully\.", log))
    assert len(pids) == config["num_gpus"], (name, pids)
    params = re.search(r"> total params: ([\d,]+)", log)
    assert params, name
    writer.writerow([name, params[1].replace(",", ""), len(pids), *losses, skipped, nan])
