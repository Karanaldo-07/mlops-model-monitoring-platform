"""Single-writer release policy. Only the local operator runs this module."""

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)
POLICY = json.loads((ROOT / "policy.json").read_text())
NAME = "optical-digits"
os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"


@lru_cache
def client():
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri="sqlite:///" + (CACHE / "registry.db").as_posix())


def histogram(y):
    return np.bincount(y, minlength=10) / len(y)


def evaluate(m, X, y):
    return dict(
        clean=float(m.score(X, y)),
        shifted=float(m.score(X * POLICY["shift_factor"], y)),
    )


def gate(old, new):
    return bool(
        new["clean"] >= POLICY["accuracy_floor"]
        and (
            old is None
            or (
                new["clean"] >= old["clean"] - POLICY["max_clean_loss"]
                and new["shifted"] - old["shifted"] >= POLICY["min_gain"]
            )
        )
    )


def train(X, y, V, labels, digest, augmented):
    import time

    from mlflow.entities import Metric, Param

    c = client()
    exp = c.get_experiment_by_name(NAME)
    if exp is None:
        exp_id = c.create_experiment(NAME, artifact_location=(CACHE / "runs").as_uri())
    else:
        exp_id = exp.experiment_id
    if not any(x.name == NAME for x in c.search_registered_models()):
        c.create_registered_model(NAME)
    run = c.create_run(exp_id)
    rid = run.info.run_id
    scale = POLICY["shift_factor"]
    try:
        m = SVC(C=6.0, gamma=0.001, kernel="rbf")
        m.fit(
            np.vstack((X, X * scale)) if augmented else X,
            np.tile(y, 2) if augmented else y,
        )
        scores = evaluate(m, V, labels)
        params = dict(
            C=m.C,
            gamma=m.gamma,
            kernel=m.kernel,
            augment=augmented,
            scale=scale,
            source_sha256=digest,
            split_seed=42,
            train_size=len(X),
        )
        c.log_batch(
            rid,
            params=[Param(k, str(v)) for k, v in params.items()],
            metrics=[
                Metric("validation_" + k, v, int(time.time() * 1000), 0)
                for k, v in scores.items()
            ],
        )
        folder = CACHE / rid
        folder.mkdir()
        p = folder / "bundle.joblib"
        joblib.dump(
            dict(
                model=m,
                mean=X.mean(axis=1).mean(),
                sd=X.mean(axis=1).std(),
                hist=histogram(m.predict(X)),
            ),
            p,
        )
        c.log_artifact(rid, str(p))
        c.log_artifact(rid, str(ROOT / "policy.json"))
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        v = c.create_model_version(
            NAME,
            source=run.info.artifact_uri + "/bundle.joblib",
            run_id=rid,
            tags={"sha256": sha, "gate": "pending"},
        )
        c.set_terminated(rid)
        logging.info("Registered version %s", v.version)
        return str(v.version), scores
    except Exception:
        c.set_terminated(rid, status="FAILED")
        raise


def active():
    v = client().get_model_version_by_alias(NAME, "champion")
    if v.tags.get("gate") != "approved":
        raise RuntimeError("Unapproved version")
    return str(v.version)


@lru_cache(maxsize=4)
def bundle(version):
    v = client().get_model_version(NAME, str(version))
    p = CACHE / v.run_id / "bundle.joblib"
    if (
        p.resolve().parent.parent != CACHE
        or hashlib.sha256(p.read_bytes()).hexdigest() != v.tags["sha256"]
    ):
        raise RuntimeError("Artifact failed integrity check")
    return joblib.load(p)


def decide(version, prior=None):
    c = client()

    def validation(v):
        run = c.get_run(c.get_model_version(NAME, v).run_id)
        return {k: run.data.metrics["validation_" + k] for k in ["clean", "shifted"]}

    if prior is not None and active() != prior:
        raise RuntimeError("Champion changed during evaluation")
    accepted = gate(validation(prior) if prior else None, validation(version))
    c.set_model_version_tag(
        NAME, version, "gate", "approved" if accepted else "rejected"
    )
    if accepted:
        bundle(version)
        c.set_registered_model_alias(NAME, "champion", version)
    return accepted


def rollback(version):
    if client().get_model_version(NAME, version).tags.get("gate") != "approved":
        raise ValueError("Cannot roll back to an unapproved version")
    bundle(version)
    client().set_registered_model_alias(NAME, "champion", version)
    return active()
