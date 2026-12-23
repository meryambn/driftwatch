"""Grid experiment: shift family x severity x model x dataset, many unlabeled windows each."""

from __future__ import annotations

import zlib
from multiprocessing import Pool

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from .estimators import SourceStats, atc_threshold, monitor_window
from .shifts import apply_shift, digits, shifts_for, tabular

MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=3000, C=1.0),
    "forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=1, random_state=0),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=600, random_state=0),
}
DATASETS = {"digits": digits, "tabular": tabular}


def fit(dataset: str, model: str, seed: int = 0):
    ds = DATASETS[dataset]()
    X_tr, X_rest, y_tr, y_rest = train_test_split(ds.X, ds.y, test_size=0.5, random_state=seed, stratify=ds.y)
    X_val, X_pool, y_val, y_pool = train_test_split(X_rest, y_rest, test_size=0.6, random_state=seed, stratify=y_rest)
    clf = CalibratedClassifierCV(MODELS[model](), method="sigmoid", cv=3).fit(X_tr, y_tr)
    P_val = clf.predict_proba(X_val)
    src = SourceStats(X_val, P_val, (clf.classes_[P_val.argmax(1)] == y_val).astype(float))
    return ds, clf, src, (X_pool, y_pool)


def run_cell(job: dict) -> list[dict]:
    ds, clf, src, (X_pool, y_pool) = fit(job["dataset"], job["model"])
    t = atc_threshold(src)
    rows = []
    for shift in job["shifts"]:
        for sev in job["severities"]:
            for w in range(job["windows"]):
                rng = np.random.default_rng([zlib.crc32(shift.encode()), sev, w, job["window_size"]])
                Xt, yt = apply_shift(ds, X_pool, y_pool, shift, sev, rng, job["window_size"])
                acc = float((clf.predict(Xt) == yt).mean())
                sig = monitor_window(src, clf, Xt, atc_t=t, with_domain_classifier=job.get("c2st", True))
                rows.append(dict(dataset=job["dataset"], model=job["model"], shift=shift, severity=sev, window=w,
                                 window_size=job["window_size"], source_acc=src.accuracy, true_acc=acc, **sig))
    return rows


def run_grid(jobs: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [r for j in jobs for r in run_cell(j)]
    with Pool(workers) as pool:
        return [r for part in pool.imap_unordered(run_cell, jobs) for r in part]


def main_jobs(windows: int = 10, window_size: int = 500) -> list[dict]:
    jobs = []
    for dname, dfn in DATASETS.items():
        shifts = shifts_for(dfn())
        for m in MODELS:
            for sh in shifts:  # one job per shift for parallelism
                jobs.append(dict(dataset=dname, model=m, shifts=[sh], severities=list(range(6)), windows=windows,
                                 window_size=window_size))
    return jobs
