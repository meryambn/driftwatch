"""Model-serving API with built-in label-free monitoring.

    uvicorn driftwatch.service:app --port 8000      (ARTIFACTS env var points at train.py output)

Endpoints
* POST /predict   {"instances": [[...], ...]} -> predictions and probabilities;
                  inputs are added to a sliding monitoring window
* GET  /monitor   drift tests and label-free accuracy estimates on the current window,
                  with an alert when the estimated accuracy drop exceeds the threshold
* GET  /metrics   Prometheus text exposition of the same signals
* GET  /health    liveness/readiness
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .estimators import SourceStats, est_atc, est_doc, ks_drift, psi

ARTIFACTS = Path(os.environ.get("ARTIFACTS", "artifacts"))
WINDOW = int(os.environ.get("WINDOW", "500"))
MIN_WINDOW = int(os.environ.get("MIN_WINDOW", "100"))
ALERT_DROP = float(os.environ.get("ALERT_DROP", "0.05"))


class PredictRequest(BaseModel):
    instances: list[list[float]]


class State:
    def __init__(self, artifacts: Path):
        self.model = joblib.load(artifacts / "model.joblib")
        s = np.load(artifacts / "source.npz")
        self.src = SourceStats(s["X"], s["P"], s["correct"])
        self.meta = json.loads((artifacts / "metadata.json").read_text())
        self.window: deque[np.ndarray] = deque(maxlen=WINDOW)
        self.requests = 0
        self.lock = threading.Lock()


app = FastAPI(title="driftwatch", version="0.1.0")
_state: State | None = None


def state() -> State:
    global _state
    if _state is None:
        _state = State(ARTIFACTS)
    return _state


@app.get("/health")
def health() -> dict:
    st = state()
    return {"status": "ok", "model": st.meta["model"], "dataset": st.meta["dataset"]}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    st = state()
    X = np.asarray(req.instances, dtype=float)
    if X.ndim != 2 or X.shape[1] != st.meta["n_features"]:
        raise HTTPException(422, f"expected rows of {st.meta['n_features']} features")
    P = st.model.predict_proba(X)
    with st.lock:
        st.window.extend(X)
        st.requests += 1
    return {"predictions": [st.meta["classes"][i] for i in P.argmax(1)], "probabilities": P.round(4).tolist()}


def compute_monitor(st: State) -> dict:
    with st.lock:
        Xt = np.array(st.window)
    if len(Xt) < MIN_WINDOW:
        return {"ready": False, "window": len(Xt), "min_window": MIN_WINDOW}
    P = st.model.predict_proba(Xt)
    ks_alarm, ks_p = ks_drift(st.src.X, Xt)
    atc = est_atc(st.src, P, st.meta["atc_threshold"])
    doc = est_doc(st.src, P)
    drop = st.src.accuracy - min(atc, doc)
    return {"ready": True, "window": len(Xt), "source_accuracy": st.src.accuracy,
            "estimated_accuracy_atc": atc, "estimated_accuracy_doc": doc,
            "ks_drift": bool(ks_alarm), "ks_p_adjusted": ks_p, "psi": psi(st.src.X, Xt),
            "performance_alert": bool(drop >= ALERT_DROP),
            "note": "drift alone is not an alert; the alert fires on an estimated accuracy drop"}


@app.get("/monitor")
def monitor() -> dict:
    return compute_monitor(state())


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    st = state()
    m = compute_monitor(st)
    lines = ["# TYPE driftwatch_requests_total counter", f"driftwatch_requests_total {st.requests}",
             "# TYPE driftwatch_window_size gauge", f"driftwatch_window_size {m['window']}"]
    if m["ready"]:
        for k in ["source_accuracy", "estimated_accuracy_atc", "estimated_accuracy_doc", "ks_p_adjusted", "psi"]:
            lines += [f"# TYPE driftwatch_{k} gauge", f"driftwatch_{k} {m[k]:.6f}"]
        lines += ["# TYPE driftwatch_performance_alert gauge", f"driftwatch_performance_alert {int(m['performance_alert'])}"]
    return "\n".join(lines) + "\n"
