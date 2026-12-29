import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import monitor
from app import app
from pipeline import split
from registry import NAME, ROOT, active, client, gate


def test_slices():
    X, y, tr, val, stream, test, digest = split()
    assert len(set(np.concatenate((tr, val, stream, test)))) == len(y) == 1797
    assert digest == json.loads((ROOT / "report.json").read_text())["sha256"]


def test_policy():
    old = dict(clean=0.98, shifted=0.58)
    assert gate(old, dict(clean=0.98, shifted=0.83))
    assert not gate(old, dict(clean=0.96, shifted=0.6))
    assert not gate(old, dict(clean=0.89, shifted=0.98))


def test_feedback_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "CACHE", tmp_path)
    with monitor.connect() as c:
        c.execute("insert into requests(uid) values('a')")
    with pytest.raises(ValueError):
        monitor.feedback([("a", 1), ("b", 2)])
    monitor.feedback([("a", 2)])
    with pytest.raises(ValueError):
        monitor.feedback([("a", 2)])


def test_drift_before_labels():
    ref = dict(mean=4.0, sd=1.0, hist=np.ones(10) / 10)
    before = monitor.compute([(1.0, 0, 10, None)] * 90, ref)
    assert before["alerts"] == ["input", "prediction"] and not before["retrain"]
    assert monitor.compute([(1.0, 0, 10, 1)] * 90, ref)["retrain"]


def test_registry():
    r = json.loads((ROOT / "report.json").read_text())
    assert active() == r["baseline"] == r["rollback"]
    assert r["verified"] and r["promoted"]
    assert [x["retrain"] for x in r["windows"]] == [False, True, False]
    for v in [r["baseline"], r["candidate"]]:
        mv = client().get_model_version(NAME, v)
        assert mv.tags["gate"] == "approved"
        assert client().get_run(mv.run_id).data.params["source_sha256"] == r["sha256"]


def test_api(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "CACHE", tmp_path)
    c = TestClient(app)
    assert c.get("/health").json()["ready"]
    for pixels in ([4] * 63, [20] * 64):
        assert c.post("/predict", json={"pixels": pixels}).status_code == 422
    assert c.post("/batch", json=[]).status_code == 422
    sample = {"pixels": [4] * 64}
    v = c.post("/predict", json=sample).json()
    rows = c.post("/batch", json=[sample] * 2).json()
    assert rows[0]["digit"] == v["digit"]
    assert len({x["id"] for x in [v, *rows]}) == 3
    assert c.get("/monitor").json()["labeled"] == 0
    labels = [dict(id=v["id"], digit=v["digit"])]
    assert c.post("/feedback", json=labels).status_code == 200
    assert c.post("/feedback", json=labels).status_code == 409
    assert c.get("/monitor").json()["accuracy"] == 1
