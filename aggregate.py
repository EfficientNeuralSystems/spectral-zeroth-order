# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Concatenate the metrics.csv files of an experiment: python aggregate.py <experiment_name>."""

import os
import sys
import glob
import json
import pandas as pd

def _status(run_dir):
    path = os.path.join(run_dir, "status.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("status")


def main():
    if len(sys.argv) < 2:
        print("Usage: python aggregate.py <experiment_name>")
        sys.exit(1)

    experiment_name = sys.argv[1]
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "outputs"))
    exp_dir = os.path.join(base_dir, experiment_name)

    if not os.path.isdir(exp_dir):
        raise SystemExit(f"Not found: {exp_dir}")

    csvs = glob.glob(os.path.join(exp_dir, "*__*", "metrics.csv"))
    # An interrupted run (SIGTERM or Ctrl-C) is continued in another run directory
    # (resume_from / checkpoint_dir chains) whose metrics.csv carries its epochs too.
    # Complete and failed (diverged) runs are kept.
    skipped = [p for p in csvs if _status(os.path.dirname(p)) == "interrupted"]
    if skipped:
        print(f"Skipping {len(skipped)} interrupted run(s) (continued elsewhere):")
        for p in skipped:
            print("  " + os.path.dirname(p))
    csvs = [p for p in csvs if p not in skipped]
    if not csvs:
        raise SystemExit("No metrics.csv files found.")

    dfs = [pd.read_csv(p) for p in csvs]
    out = pd.concat(dfs, ignore_index=True)

    out_path = os.path.join(exp_dir, "results.csv")
    out.to_csv(out_path, index=False)
    print(f"Wrote {out.shape} rows to {out_path}")

if __name__ == "__main__":
    main()
