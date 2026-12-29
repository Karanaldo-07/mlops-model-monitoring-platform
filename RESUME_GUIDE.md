# Model Release and Drift Monitoring for Digit Recognition

When scanner contrast changes, can an operator detect degraded digit classifications, evaluate a replacement and reverse the release? Track digit classifiers in MLflow, detect simulated input and prediction drift, approve version changes and verify FastAPI rollback.

## Select evidence for a personal project

- Tracked two SVM model versions, training parameters, dataset fingerprints and artifacts in a local MLflow registry.
- Measured 83.7% baseline and 99.0% challenger accuracy on 300 artificially dimmed holdout images.
- Built FastAPI batch scoring, delayed-label monitoring and policy-driven retraining with a verified rollback probe.

**Skills** — Python, scikit-learn, MLflow Tracking and Model Registry, SQLite, FastAPI, Docker, GitHub Actions, Plotly.

## Adapt for each role

- **MLOps Engineer** — Implemented drift triggers, registry aliases, release gates and a disposable container staging workflow.
- **ML Engineer** — Separated monitoring, validation and holdout data while testing contrast augmentation.
- **Python Developer** — Built typed endpoints, atomic feedback writes and API regression tests.

## Verification

On 300 separate holdout images, shifted accuracy was 83.7% for the baseline and 99.0% for the approved challenger. Clean accuracy changed from 99.3% to 99.0%. The rollback probe matched. Local policy approval with one writer. The rollback deliberately restores the weaker model. The demonstration uses a known artificial perturbation with immediate simulated label delivery and no writer-level split. It cannot establish resilience to other scanners or unseen writers. Use only trusted local artifacts. No authentication or commercial hosting.

Reproduce the [benchmark](report.json) before quoting the result. Avoid claims about paid employment or production impact.

[GitHub repository](https://github.com/Karanaldo-07/mlops-model-monitoring-platform)
