"""Run the full monitoring study and the window-size study; write results/*.csv.gz.

    python scripts/run_experiments.py --workers 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from driftwatch.experiment import MODELS, main_jobs, run_grid

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--windows", type=int, default=10)
    a = ap.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = run_grid(main_jobs(windows=a.windows), a.workers)
    pd.DataFrame(rows).to_csv(out / "main.csv.gz", index=False)
    print("main done", len(rows), flush=True)
    # window-size study: how often do drift tests fire on harmless or mild shifts as windows grow?
    jobs = [dict(dataset=d, model=m, shifts=["none", "harmless", "noise"], severities=[1], windows=a.windows,
                 window_size=n, c2st=False)
            for d in ["digits", "tabular"] for m in MODELS for n in [100, 250, 500, 1000, 2000]]
    rows = run_grid(jobs, a.workers)
    pd.DataFrame(rows).to_csv(out / "window_size.csv.gz", index=False)
    print("window-size done", len(rows), flush=True)
