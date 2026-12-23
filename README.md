# driftwatch — Drift Is Not Degradation

**Label-free performance estimation vs. drift detection for monitoring deployed classifiers**: a controlled study plus a monitoring service you can deploy.

📄 Paper: [`paper/driftwatch.pdf`](paper/driftwatch.pdf) · Code: MIT

Most production ML monitoring checks whether the *inputs changed* (KS tests, PSI, domain classifiers). Operators need to know whether the *model got worse*. This repository measures the gap between the two on 2,160 unlabeled monitoring windows where the true accuracy is known: 2 datasets × 3 models × 8 shift families × 6 severities. It also ships a FastAPI service built around the result, with Prometheus, MLflow, Docker and Kubernetes support.

## Key findings

| Alarm rule (excl. concept drift) | Precision | Recall | F1 | False alarms on harmless shift |
|---|---:|---:|---:|---:|
| KS test (Bonferroni) | 45.2 | 87.6 | 59.7 | 83.1 % |
| PSI > 0.1 | 65.6 | 71.7 | 68.5 | 35.0 % |
| Domain classifier AUC > 0.6 | 46.0 | 64.2 | 53.6 | 82.2 % |
| **ATC** estimated drop ≥ 5 pts | 83.2 | 87.6 | **85.4** | 11.3 % |
| **DoC** estimated drop ≥ 5 pts | **93.9** | 73.8 | 82.6 | **0.3 %** |
| Importance weighting drop ≥ 5 pts | 65.6 | 13.0 | 21.8 | 4.7 % |

- **Drift ≠ degradation.** Drift statistics correlate with the real accuracy drop at only r ≈ 0.23. Confidence-based estimators (DoC, ATC) track true accuracy at r = 0.79–0.84.
- **Harmlessness depends on the model.** Shifting uninformative corner pixels costs a small MLP 14 accuracy points but leaves logistic regression untouched. Drift tests can't tell these cases apart; ATC can.
- **Bigger windows make drift tests worse.** From 100 to 2,000 samples, the KS alarm rate on harmless shift rises from 90 % to 100 %. Over the same range, DoC error falls from 2.7 to 0.9 points.
- **Concept drift is invisible** to every label-free signal (estimation errors of 45–52 points), so you still need a trickle of delayed labels.
- The ranking survives hindsight-optimal thresholds: best-possible F1 is 0.87 (DoC) and 0.86 (ATC), against 0.69 (PSI), 0.62 (KS) and 0.55 (domain classifier).

![estimates](paper/figures/estimates.png)

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/run_experiments.py --workers 12   # results/main.csv.gz, results/window_size.csv.gz
python scripts/make_figures.py                   # paper/tables/*.tex, paper/figures/*, results/summary.json
pytest -q
```

## Run the monitoring service

```bash
pip install -e ".[serve,mlflow]"
MLFLOW_TRACKING_URI=file:./mlruns MLFLOW_ALLOW_FILE_STORE=true python -m driftwatch.train --dataset digits --model mlp --out artifacts
ARTIFACTS=artifacts uvicorn driftwatch.service:app --port 8000
# or: docker compose up   (API on :8000, Prometheus with alert rules on :9090)
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | predictions + probabilities; inputs join a rolling monitoring window |
| `GET /monitor` | KS, PSI, DoC and ATC on the current window, with an alert flag |
| `GET /metrics` | Prometheus exposition of the same signals |
| `GET /health` | liveness / readiness |

The alerting design follows the paper. An estimated accuracy drop **pages** someone (`ModelAccuracyDropEstimated`). Input drift without an estimated drop only opens a **ticket** (`InputDriftDetected`). Kubernetes manifests (Deployment, Service, HPA) are in [`k8s/`](k8s/). On every push, CI runs ruff and pytest, trains with MLflow tracking, builds and smoke-tests the Docker image, and validates the manifests with kubeconform.

## Repository layout

```
driftwatch/shifts.py       datasets and controlled shift families (harmful, harmless, label, concept)
driftwatch/estimators.py   KS, PSI, classifier two-sample test, AC, DoC, ATC, importance weighting
driftwatch/experiment.py   the shift x severity x model x dataset grid
driftwatch/train.py        train + calibrate + save monitor statistics (+ optional MLflow)
driftwatch/service.py      FastAPI serving and monitoring
deploy/, k8s/, Dockerfile  Prometheus config and alerts, Kubernetes manifests, container
scripts/                   experiment and figure scripts
paper/                     LaTeX source, figures, tables, compiled PDF
```

## Limitations

The datasets are small and the shifts are synthetic. That gives exact ground truth, but absolute numbers will differ on real data and large models. The confidence-based estimators assume calibration holds under shift, and that assumption weakens as shifts grow.

## Citation

```bibtex
@misc{benalia2026driftwatch,
  title  = {Drift Is Not Degradation: Label-Free Performance Estimation versus Drift Detection for Monitoring Deployed Classifiers},
  author = {Benalia, Meriem},
  year   = {2026},
  url    = {https://github.com/meryambn/driftwatch}
}
```
