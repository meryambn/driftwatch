import numpy as np
import pytest

from driftwatch.estimators import SourceStats, atc_threshold, est_atc, est_doc, ks_drift, psi
from driftwatch.shifts import apply_shift, digits, tabular


def test_atc_is_exact_on_source_distribution():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4) * 0.3, size=2000)
    correct = (rng.random(2000) < P.max(1)).astype(float)
    src = SourceStats(rng.normal(size=(2000, 3)), P, correct)
    assert abs(est_atc(src, P, atc_threshold(src)) - src.accuracy) < 0.01
    assert abs(est_doc(src, P) - src.accuracy) < 1e-9


def test_ks_alarm_on_shift_not_on_iid():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(500, 5))
    assert not ks_drift(a, rng.normal(size=(500, 5)))[0]
    assert ks_drift(a, rng.normal(0.5, 1, size=(500, 5)))[0]
    assert psi(a, rng.normal(1.0, 1, size=(500, 5))) > psi(a, rng.normal(size=(500, 5)))


@pytest.mark.parametrize("make", [digits, tabular])
def test_shifts_preserve_shapes_and_severity_zero_is_identity_distribution(make):
    ds = make() if make is digits else make(n=2000)
    rng = np.random.default_rng(2)
    for kind in ["noise", "harmless", "label", "concept"]:
        X, y = apply_shift(ds, ds.X, ds.y, kind, 3, rng, 200)
        assert X.shape == (200, ds.X.shape[1]) and y.shape == (200,)


def test_harmless_shift_only_touches_uninformative_features():
    ds = tabular(n=2000)
    rng = np.random.default_rng(3)
    X0, _ = apply_shift(ds, ds.X, ds.y, "none", 0, np.random.default_rng(3), 300)
    X1, _ = apply_shift(ds, ds.X, ds.y, "harmless", 5, rng, 300)
    assert np.allclose(X0[:, ds.informative], X1[:, ds.informative])
    assert not np.allclose(X0[:, ~ds.informative], X1[:, ~ds.informative])


def test_concept_drift_changes_labels_not_inputs():
    ds = digits()
    X0, y0 = apply_shift(ds, ds.X, ds.y, "none", 0, np.random.default_rng(4), 300)
    X1, y1 = apply_shift(ds, ds.X, ds.y, "concept", 5, np.random.default_rng(4), 300)
    assert np.allclose(X0, X1) and (y0 != y1).mean() > 0.3


def test_service_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from driftwatch.train import train

    meta = train("digits", "logreg", tmp_path)
    monkeypatch.setenv("ARTIFACTS", str(tmp_path))
    import driftwatch.service as svc

    svc.ARTIFACTS, svc._state, svc.MIN_WINDOW = tmp_path, None, 50
    c = TestClient(svc.app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/monitor").json()["ready"] is False
    ds = digits()
    r = c.post("/predict", json={"instances": ds.X[:120].tolist()})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 120
    m = c.get("/monitor").json()
    assert m["ready"] and abs(m["estimated_accuracy_atc"] - meta["source_accuracy"]) < 0.1
    noisy = ds.X[:300] + np.random.default_rng(0).normal(0, 0.6, ds.X[:300].shape)
    c.post("/predict", json={"instances": noisy.tolist()})
    m2 = c.get("/monitor").json()
    assert m2["ks_drift"] and m2["performance_alert"]
    assert "driftwatch_estimated_accuracy_atc" in c.get("/metrics").text
    assert c.post("/predict", json={"instances": [[1.0, 2.0]]}).status_code == 422
