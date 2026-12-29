"""Log aggregate input statistics and classifications. No images stored."""

import sqlite3
import time
import uuid

import numpy as np

from registry import CACHE, POLICY, active, bundle, histogram


def connect():
    db = sqlite3.connect(CACHE / "traffic.db", timeout=10)
    db.execute(
        """create table if not exists requests(seq integer primary key,uid text unique,stamp real,version text,brightness real,digit integer,latency real,label integer)"""
    )
    return db


def predict(X):
    start = time.perf_counter()
    v = active()
    predictions = bundle(v)["model"].predict(X)
    elapsed = (time.perf_counter() - start) * 1000
    rows = [
        (uuid.uuid4().hex, time.time(), v, float(x.mean()), int(y), elapsed)
        for x, y in zip(X, predictions)
    ]
    with connect() as db:
        db.executemany(
            "insert into requests(uid,stamp,version,brightness,digit,latency) values(?,?,?,?,?,?)",
            rows,
        )
    return [
        dict(id=r[0], version=v, digit=r[4], batch_ms=round(elapsed, 3)) for r in rows
    ]


def feedback(labels):
    with connect() as db:
        for uid, value in labels:
            if (
                db.execute(
                    "update requests set label=? where uid=? and label is null",
                    (value, uid),
                ).rowcount
                != 1
            ):
                raise ValueError("Unknown or already labeled request")


def compute(rows, ref):
    mean = np.mean([x[0] for x in rows])
    z = abs(mean - ref["mean"]) / max(ref["sd"], 1e-8)
    tv = 0.5 * np.abs(histogram([x[1] for x in rows]) - ref["hist"]).sum()
    known = [r[1] == r[3] for r in rows if r[3] is not None]
    accuracy = float(np.mean(known)) if known else None
    reasons = []
    if len(rows) >= POLICY["min_window"]:
        if z >= POLICY["intensity_z"]:
            reasons.append("input")
        if tv >= POLICY["prediction_tv"]:
            reasons.append("prediction")
        if len(known) >= POLICY["min_window"] and accuracy < POLICY["accuracy_floor"]:
            reasons.append("performance")
    return dict(
        n=len(rows),
        labeled=len(known),
        accuracy=accuracy,
        intensity_z=round(float(z), 4),
        prediction_tv=round(float(tv), 4),
        p95_ms=round(float(np.percentile([r[2] for r in rows], 95)), 3),
        alerts=reasons,
        retrain="performance" in reasons and len(reasons) > 1,
    )


def snapshot():
    v = active()
    with connect() as db:
        rows = db.execute(
            "select brightness,digit,latency,label from requests where version=? order by seq desc limit 300",
            (v,),
        ).fetchall()
    return dict(version=v, **(compute(rows, bundle(v)) if rows else dict(n=0)))
