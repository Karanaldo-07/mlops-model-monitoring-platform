# Model Release and Drift Monitoring for Digit Recognition · Interview guide

## 30 seconds

When scanner contrast changes, can an operator detect degraded digit classifications, evaluate a replacement and reverse the release? Track digit classifiers in MLflow, detect simulated input and prediction drift, approve version changes and verify FastAPI rollback. On 300 separate holdout images, shifted accuracy was 83.7% for the baseline and 99.0% for the approved challenger. Clean accuracy changed from 99.3% to 99.0%. The rollback probe matched.

## Two-minute walkthrough

Split image IDs with stratification and seed 42 before applying any transformations. Use 897 training images, 300 for validation, 300 for monitoring and 300 for final evaluation. Hash the numeric inputs and labels and log that digest alongside parameters, policy, validation metrics and a joblib artifact in MLflow. Register a radial basis support vector classifier and approve the initial alias only if clean validation accuracy meets 90%.

The drill serves batches of 30 through the FastAPI test client. It replays each observation after multiplying pixels by 0.42. Compare the window mean brightness to the training mean in units of training standard deviation. Compare predicted label histograms by total variation. Labels arrive through a separate endpoint. With at least 50 labeled examples, accuracy below 90% plus either a brightness shift of at least one standard deviation or total variation of at least 0.10 triggers a training run.

The challenger adds dimmed duplicates of the training set. It needs at least 90% clean validation accuracy, no more than two percentage points of clean regression and at least ten points of shifted gain. Record the decision as a version tag and update the champion alias. Score held-out images after selection. Finally restore the approved baseline alias and compare a probe with the original response. The shift and rollback are intentional.

| Observed window | Accuracy | Brightness shift | Prediction TV | Local p95 batch ms |
|---|---:|---:|---:|---:|
| Original | 99.0% | 0.060 | 0.0161 | 20.128 |
| Dimmed | 78.3% | 5.364 | 0.1669 | 14.511 |
| Dimmed after retraining | 99.0% | 5.364 | 0.0128 | 11.053 |

On 300 separate holdout images, shifted accuracy was 83.7% for the baseline and 99.0% for the approved challenger. Clean accuracy changed from 99.3% to 99.0%. The rollback probe matched. Brightness stayed shifted even when accuracy recovered. The pipeline leaves the input warning visible without triggering another release. A fresh run matched all non-timing results. Latency includes alias resolution and batch scoring, excluding HTTP transport, database logging and feedback.

Local policy approval with one writer. The rollback deliberately restores the weaker model. The demonstration uses a known artificial perturbation with immediate simulated label delivery and no writer-level split. It cannot establish resilience to other scanners or unseen writers. Use only trusted local artifacts. No authentication or commercial hosting.

For a live demonstration, use this path. Select the three dashboard windows. The sidebar polls the active version. GET /health verifies availability and GET /monitor returns up to 300 recent rows as aggregate statistics. POST /predict takes a pixels array of 64 values from zero to 16. POST /batch accepts 1–100 objects. Submit an array of id and digit pairs to POST /feedback once per prediction.

## Implementation map

- `pipeline.py` orchestrates the release and label simulation. `policy.json` defines drift thresholds and promotion rules.
- `registry.py` tracks runs and guards the champion alias. `monitor.py` records predictions and joins delayed labels.
- `smoke.py` probes the disposable HTTP environment.
- `app.py` serves the API and `index.html` contains the interactive dashboard.
- `test_*.py` exercises local contracts and `.github/workflows` defines the hosted checks.

## Technical questions

**1. What operational question motivated this design?**

When scanner contrast changes, can an operator detect degraded digit classifications, evaluate a replacement and reverse the release?

**2. Which observations can you use?**

E. Alpaydin and C. Kaynak · [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains the original 1,797 test observations. This project makes its own split and derives low-contrast versions.

**3. How does one record reach the dashboard?**

Versioned digits → SVM and MLflow → Approval gate → FastAPI → Drift and feedback → Retraining → Promotion and rollback

**4. Why hash the source arrays?**

The checksum identifies the precise numeric snapshot. Rebuilding also requires the preprocessing code and split seed.

**5. What parameters are tracked?**

The run stores the kernel, C, gamma, augmentation flag, contrast, split seed and training size.

**6. Why split before augmentation?**

A dimmed image must never leak its original counterpart into another partition.

**7. What is prediction drift?**

A change in the marginal distribution of predicted classes. It may arise without an accuracy loss.

**8. How is total variation computed?**

Take half the sum of absolute differences between corresponding class proportions.

**9. Is the brightness statistic a significance test?**

No. The denominator is the training standard deviation of individual image means, not a standard error.

**10. How are labels joined?**

Each prediction receives a random ID. Feedback fills one empty label field. Duplicate or missing IDs roll back the transaction.

**11. Why require labels for retraining?**

Covariate change can be harmless. The rule requires observed errors alongside distribution changes.

**12. What distinguishes validation from monitoring?**

The monitored slice triggers a candidate. Separate validation examples determine promotion.

**13. Why did the gate pass?**

Shifted validation rose from 84% to 98% while clean validation fell only from 98.67% to 98.33%.

**14. What does rollback verify?**

The earlier approved alias becomes active and the API repeats the same version and class for a fixed probe.

**15. How should p95 be interpreted?**

It describes logged per-batch compute time replicated per sample. There are ten equal-size batches per window.

**16. What would break under concurrent releases?**

A check followed by alias update can race another writer. Use serialized release orchestration and identity-based approvals.

**17. How should the result be interpreted?**

Brightness stayed shifted even when accuracy recovered. The pipeline leaves the input warning visible without triggering another release. A fresh run matched all non-timing results. Latency includes alias resolution and batch scoring, excluding HTTP transport, database logging and feedback.

**18. Which limitation matters most?**

Local policy approval with one writer. The rollback deliberately restores the weaker model. The demonstration uses a known artificial perturbation with immediate simulated label delivery and no writer-level split. It cannot establish resilience to other scanners or unseen writers. Use only trusted local artifacts. No authentication or commercial hosting.

**19. How can another developer verify the result?**

Rebuild in a clean directory and compare SHA-256, validation scores and release transitions. Compare the regenerated report with the committed snapshot and inspect test failures before accepting a change.

**20. Which follow-up would you prioritize?**

Evaluate delayed labels, controlled rollout and rolling error rates on independently collected image batches.

## Reproduce the evidence

Use a clean checkout and Python 3.12. From the repository root in PowerShell run the following. Linux users can substitute `python3.12` and `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) and [API docs](http://127.0.0.1:8000/docs). Use Ctrl+C to stop. Keep the server local. Rebuild from trusted sources only.
