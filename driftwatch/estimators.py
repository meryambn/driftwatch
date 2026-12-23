"""Monitoring signals computed on an unlabeled production window.

Drift detectors answer "did the inputs change?". Performance estimators answer
"how accurate is the model on these inputs?" without labels:

* AC   - average confidence (max predicted probability) of a calibrated model
* DoC  - difference of confidences: source accuracy minus the drop in average
         confidence between source validation and target (Guillory et al., 2021)
* ATC  - average thresholded confidence: choose t on source validation so that the
         fraction of samples with score > t equals source accuracy, then report that
         fraction on the target (Garg et al., 2022); score = negative entropy
* IW   - importance weighting: a domain classifier estimates p_target/p_source and
         reweights per-sample correctness on the source validation set
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict


def entropy_score(P: np.ndarray) -> np.ndarray:
    return (P * np.log(np.clip(P, 1e-12, 1))).sum(1)  # negative entropy: higher = more confident


@dataclass
class SourceStats:
    X: np.ndarray
    P: np.ndarray
    correct: np.ndarray

    @property
    def accuracy(self) -> float:
        return float(self.correct.mean())


# -------------------------------------------------------------- drift tests
def ks_drift(Xs: np.ndarray, Xt: np.ndarray, alpha: float = 0.05) -> tuple[bool, float]:
    """Per-feature two-sample KS tests with Bonferroni correction. Returns (alarm, min adjusted p)."""
    ps = []
    for j in range(Xs.shape[1]):
        if np.ptp(Xs[:, j]) == 0 and np.ptp(Xt[:, j]) == 0 and Xs[0, j] == Xt[0, j]:
            ps.append(1.0)
            continue
        ps.append(st.ks_2samp(Xs[:, j], Xt[:, j]).pvalue)
    p_adj = min(1.0, min(ps) * len(ps))
    return p_adj < alpha, p_adj


def psi(Xs: np.ndarray, Xt: np.ndarray, bins: int = 10) -> float:
    """Mean population stability index over features (quantile bins from the source)."""
    vals = []
    for j in range(Xs.shape[1]):
        edges = np.unique(np.quantile(Xs[:, j], np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        a = np.histogram(np.clip(Xs[:, j], edges[0], edges[-1]), edges)[0] / len(Xs) + 1e-4
        b = np.histogram(np.clip(Xt[:, j], edges[0], edges[-1]), edges)[0] / len(Xt) + 1e-4
        vals.append(float(((b - a) * np.log(b / a)).sum()))
    return float(np.mean(vals)) if vals else 0.0


def domain_classifier(Xs: np.ndarray, Xt: np.ndarray, seed: int = 0) -> tuple[float, np.ndarray]:
    """Classifier two-sample test: cross-validated AUC of source-vs-target, plus P(target|x) for source rows."""
    from sklearn.metrics import roc_auc_score

    X = np.vstack([Xs, Xt])
    d = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    clf = LogisticRegression(max_iter=2000, C=1.0)
    p = cross_val_predict(clf, X, d, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(d, p)), p[: len(Xs)]


# -------------------------------------------------------- accuracy estimators
def est_ac(P_t: np.ndarray) -> float:
    return float(P_t.max(1).mean())


def est_doc(src: SourceStats, P_t: np.ndarray) -> float:
    return float(src.accuracy - (src.P.max(1).mean() - P_t.max(1).mean()))


def atc_threshold(src: SourceStats) -> float:
    s = np.sort(entropy_score(src.P))
    k = int(round((1 - src.accuracy) * len(s)))
    return float(s[min(max(k, 0), len(s) - 1)])


def est_atc(src: SourceStats, P_t: np.ndarray, t: float | None = None) -> float:
    t = atc_threshold(src) if t is None else t
    return float((entropy_score(P_t) > t).mean())


def est_iw(src: SourceStats, p_target_given_x: np.ndarray, n_t: int) -> float:
    p = np.clip(p_target_given_x, 1e-3, 1 - 1e-3)
    w = (p / (1 - p)) * (len(src.X) / n_t)
    w = np.minimum(w, np.quantile(w, 0.99))  # clip extreme weights
    return float((w * src.correct).sum() / w.sum())


def monitor_window(src: SourceStats, model, Xt: np.ndarray, atc_t: float | None = None,
                   with_domain_classifier: bool = True) -> dict[str, float]:
    """Every monitoring signal for one unlabeled window."""
    P_t = model.predict_proba(Xt)
    ks_alarm, ks_p = ks_drift(src.X, Xt)
    out = {"ks_alarm": float(ks_alarm), "ks_p": ks_p, "psi": psi(src.X, Xt),
           "est_ac": est_ac(P_t), "est_doc": est_doc(src, P_t), "est_atc": est_atc(src, P_t, atc_t)}
    if with_domain_classifier:
        auc, p_src = domain_classifier(src.X, Xt)
        out["c2st_auc"] = auc
        out["est_iw"] = est_iw(src, p_src, len(Xt))
    return out
