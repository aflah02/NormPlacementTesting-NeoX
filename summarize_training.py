"""Tabulate each trainer exit, completed updates and losses, including failed jobs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import yaml

from training import CASES, CONTROLS, STEP


def summarize(root, controls):
    cases = CONTROLS if controls else CASES
    report = root / ("training-controls.log" if controls else "training.log")
    jobs = [json.loads(line) for line in report.read_text().splitlines() if line.startswith('{"case":')]
    if [job["case"] for job in jobs] != list(cases):
        raise ValueError(f"Incomplete or duplicate cases in {report}")

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["case", "status", "exit", "parameters", "workers_exited", "completed_updates",
                     "step_1_loss", "step_2_loss", "step_3_loss", "skipped_iterations", "nan_iterations"])
    failed = False
    for job in jobs:
        name = job["case"]
        config = yaml.safe_load((root / f"train-{name}.yml").read_text())
        log = (root / f"train-{name}.log").read_text()
        rows = STEP.findall(log)
        steps = [(int(i), int(n)) for i, n, *_ in rows]
        losses = [float(row[2]) for row in rows]
        skipped = sum(int(row[3]) for row in rows)
        nan = sum(int(row[4]) for row in rows)
        pids = set(re.findall(r"Process (\d+) exits successfully\.", log))
        params = re.search(r"> total params: ([\d,]+)", log)
        passed = (job["exit"] == 0 and steps == [(1, 3), (2, 3), (3, 3)] and
                  all(math.isfinite(loss) for loss in losses) and skipped == nan == 0 and
                  len(pids) == config["num_gpus"] and params is not None)
        if job["losses"] != losses or not job["passed"] and passed:
            raise ValueError(f"Wrapper and worker logs disagree for {name}")
        failed |= not passed
        writer.writerow([name, "pass" if passed else "FAIL", job["exit"],
                         params[1].replace(",", "") if params else "", len(pids), len(rows),
                         *(losses + [""] * (3 - len(rows))), skipped if rows else "", nan if rows else ""])
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    sys.exit(summarize(args.results, args.controls))
