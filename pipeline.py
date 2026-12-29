"""Execute the release drill against the local ASGI application."""

import hashlib
import json
import logging

import numpy as np
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from app import app
from registry import POLICY, ROOT, active, bundle, decide, evaluate, rollback, train


def split():
    X, y = load_digits(return_X_y=True)
    if (
        X.shape != (1797, 64)
        or set(y) != set(range(10))
        or not np.isfinite(X).all()
        or X.min() < 0
        or X.max() > 16
    ):
        raise ValueError("unexpected digit snapshot")
    digest = hashlib.sha256(
        X.astype("<f8").tobytes() + y.astype("<i8").tobytes()
    ).hexdigest()
    # Keep each image and its artificially dimmed counterpart in one partition.
    ids = np.arange(len(y))
    groups = []
    for _ in range(3):
        ids, part = train_test_split(
            ids, test_size=300, stratify=y[ids], random_state=42
        )
        groups.append(part)
    if len(set(tuple(row) for row in X)) != len(y):
        raise ValueError("repeated image")
    return X, y, ids, *groups, digest


def observe(client, X, y):
    outputs = []
    for i in range(0, len(X), 30):
        response = client.post(
            "/batch", json=[{"pixels": x.tolist()} for x in X[i : i + 30]]
        )
        response.raise_for_status()
        outputs.extend(response.json())
    before = client.get("/monitor").json()
    assert before["labeled"] == 0
    labels = [dict(id=r["id"], digit=int(label)) for r, label in zip(outputs, y)]
    client.post("/feedback", json=labels).raise_for_status()
    return client.get("/monitor").json()


def run():
    X, y, tr, val, stream, test, digest = split()

    def fit(aug):
        return train(X[tr], y[tr], X[val], y[val], digest, aug)

    base, baseline = fit(False)
    if not decide(base):
        raise RuntimeError("Initial model failed clean gate")
    with TestClient(app) as c:

        def probe():
            return c.post("/predict", json={"pixels": X[stream[0]].tolist()}).json()

        initial = probe()
        clean = observe(c, X[stream], y[stream])
        shift = observe(c, X[stream] * POLICY["shift_factor"], y[stream])
        assert shift["retrain"] and not clean["retrain"]
        candidate, scores = fit(True)
        accepted = decide(candidate, base)
        if not accepted:
            raise RuntimeError("Candidate rejected by policy, baseline retained")
        assert c.get("/health").json()["version"] == candidate
        recovered = observe(c, X[stream] * POLICY["shift_factor"], y[stream])
        holdout = {
            v: evaluate(bundle(v)["model"], X[test], y[test]) for v in [base, candidate]
        }
        rollback(base)
        final = probe()
        assert (
            initial["version"] == final["version"] == base
            and initial["digit"] == final["digit"]
        )
        report = dict(
            sha256=digest,
            fit=len(tr),
            policy=POLICY,
            baseline=base,
            candidate=candidate,
            validation={base: baseline, candidate: scores},
            holdout=holdout,
            windows=[clean, shift, recovered],
            promoted=accepted,
            rollback=active(),
            verified=True,
        )
        logging.info("%s", report)
        (ROOT / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with threadpool_limits(limits=2):
        run()
