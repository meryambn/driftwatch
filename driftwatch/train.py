"""Train a model and package everything the monitoring service needs.

    python -m driftwatch.train --dataset digits --model logreg --out artifacts/

Writes ``model.joblib`` (calibrated classifier), ``source.npz`` (source validation
inputs, probabilities and correctness, used by drift tests and label-free
estimators) and ``metadata.json``. If MLflow is installed and ``MLFLOW_TRACKING_URI``
is set, the run's parameters, metrics and artifacts are also logged there.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

from .estimators import atc_threshold
from .experiment import fit


def train(dataset: str, model: str, out: Path, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds, clf, src, _ = fit(dataset, model, seed)
    joblib.dump(clf, out / "model.joblib")
    np.savez_compressed(out / "source.npz", X=src.X, P=src.P, correct=src.correct)
    meta = {"dataset": dataset, "model": model, "seed": seed, "n_features": int(src.X.shape[1]),
            "classes": [int(c) for c in clf.classes_], "source_accuracy": src.accuracy,
            "atc_threshold": atc_threshold(src), "train_seconds": round(time.time() - t0, 2)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return meta
    try:
        import mlflow  # optional
    except ImportError:
        return meta
    mlflow.set_experiment("driftwatch")
    with mlflow.start_run(run_name=f"{dataset}-{model}"):
        mlflow.log_params({"dataset": dataset, "model": model, "seed": seed})
        mlflow.log_metrics({"source_accuracy": src.accuracy, "atc_threshold": meta["atc_threshold"]})
        mlflow.log_artifacts(str(out))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits", choices=["digits", "tabular"])
    ap.add_argument("--model", default="logreg", choices=["logreg", "forest", "mlp"])
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(train(a.dataset, a.model, a.out, a.seed), indent=2))


if __name__ == "__main__":
    main()
