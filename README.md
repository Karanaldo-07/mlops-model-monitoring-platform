# Model Release and Drift Monitoring for Digit Recognition

When scanner contrast changes, can an operator detect degraded digit classifications, evaluate a replacement and reverse the release?

Track digit classifiers in MLflow, detect simulated input and prediction drift, approve version changes and verify FastAPI rollback.

**Measured result** — On 300 separate holdout images, shifted accuracy was 83.7% for the baseline and 99.0% for the approved challenger. Clean accuracy changed from 99.3% to 99.0%. The rollback probe matched.

![Running application](dashboard.png)

## How it works

```mermaid
flowchart LR
  A0["Versioned digits"] --> A1["SVM and MLflow"] --> A2["Approval gate"] --> A3["FastAPI"] --> A4["Drift and feedback"] --> A5["Retraining"] --> A6["Promotion and rollback"]
```

Split image IDs with stratification and seed 42 before applying any transformations. Use 897 training images, 300 for validation, 300 for monitoring and 300 for final evaluation. Hash the numeric inputs and labels and log that digest alongside parameters, policy, validation metrics and a joblib artifact in MLflow. Register a radial basis support vector classifier and approve the initial alias only if clean validation accuracy meets 90%.

The drill serves batches of 30 through the FastAPI test client. It replays each observation after multiplying pixels by 0.42. Compare the window mean brightness to the training mean in units of training standard deviation. Compare predicted label histograms by total variation. Labels arrive through a separate endpoint. With at least 50 labeled examples, accuracy below 90% plus either a brightness shift of at least one standard deviation or total variation of at least 0.10 triggers a training run.

The challenger adds dimmed duplicates of the training set. It needs at least 90% clean validation accuracy, no more than two percentage points of clean regression and at least ten points of shifted gain. Record the decision as a version tag and update the champion alias. Score held-out images after selection. Finally restore the approved baseline alias and compare a probe with the original response. The shift and rollback are intentional.

| Observed window | Accuracy | Brightness shift | Prediction TV | Local p95 batch ms |
|---|---:|---:|---:|---:|
| Original | 99.0% | 0.060 | 0.0161 | 20.128 |
| Dimmed | 78.3% | 5.364 | 0.1669 | 14.511 |
| Dimmed after retraining | 99.0% | 5.364 | 0.0128 | 11.053 |

**Technologies** — Python, scikit-learn, MLflow Tracking and Model Registry, SQLite, FastAPI, Docker, GitHub Actions, Plotly.

## Data and permissions

E. Alpaydin and C. Kaynak · [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains the original 1,797 test observations. This project makes its own split and derives low-contrast versions.

The MIT license covers original code. External inputs retain their source terms.

## Reproduce

Use a clean checkout and Python 3.12. From the repository root in PowerShell run the following. Linux users can substitute `python3.12` and `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) and [API docs](http://127.0.0.1:8000/docs). Use Ctrl+C to stop. Keep the server local. Rebuild from trusted sources only.

Select the three dashboard windows. The sidebar polls the active version. GET /health verifies availability and GET /monitor returns up to 300 recent rows as aggregate statistics. POST /predict takes a pixels array of 64 values from zero to 16. POST /batch accepts 1–100 objects. Submit an array of id and digit pairs to POST /feedback once per prediction.

### Registry and disposable deployment

The pipeline creates .cache/registry.db, local run artifacts and .cache/traffic.db. Prediction logs omit image arrays. Repeating the pipeline creates new version numbers. Keep the workspace in place because local artifacts use absolute paths. A fresh checkout starts at version one. List runs using `mlflow ui --backend-store-uri sqlite:///.cache/registry.db --host 127.0.0.1 --port 5000` from the repository root with the environment active.

```sh
docker build -t digit-release .
docker run --rm -p 127.0.0.1:8000:8000 digit-release
```

The image runs the drill at startup. CI executes the pipeline and tests before building a disposable staging container, querying its endpoints and removing it. There is no external deployment. Run `python smoke.py` with the local server up to check the HTTP contracts. The smoke test adds three unlabeled predictions.

## Interpreting the evidence

Brightness stayed shifted even when accuracy recovered. The pipeline leaves the input warning visible without triggering another release. A fresh run matched all non-timing results. Latency includes alias resolution and batch scoring, excluding HTTP transport, database logging and feedback.

[Machine-readable run](report.json) · Local pytest — 6 passed with warnings treated as errors. Browser checks covered desktop interaction and narrow screen width.

**Limitations** — Local policy approval with one writer. The rollback deliberately restores the weaker model. The demonstration uses a known artificial perturbation with immediate simulated label delivery and no writer-level split. It cannot establish resilience to other scanners or unseen writers. Use only trusted local artifacts. No authentication or commercial hosting.

**Next experiment** — Evaluate delayed labels, controlled rollout and rolling error rates on independently collected image batches.

## Repository map

- `pipeline.py` orchestrates the release and label simulation. `policy.json` defines drift thresholds and promotion rules.
- `registry.py` tracks runs and guards the champion alias. `monitor.py` records predictions and joins delayed labels.
- `smoke.py` probes the disposable HTTP environment.
- `app.py` serves the API and `index.html` contains the interactive dashboard.
- `test_*.py` exercises local contracts and `.github/workflows` defines the hosted checks.

[Learning guide](LEARNING_GUIDE.md) · [Interview practice](INTERVIEW_GUIDE.md) · [Résumé guide](RESUME_GUIDE.md) · [Checks](https://github.com/Karanaldo-07/mlops-model-monitoring-platform/actions)

[Karan Sampat Bise](https://github.com/Karanaldo-07) · MLOps Project · Personal portfolio work. AI tools supported development and documentation.
