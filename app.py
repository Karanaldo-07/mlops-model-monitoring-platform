from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Model Release and Drift Monitoring for Digit Recognition")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript")


@app.get("/report")
def report():
    path = ROOT / "report.json"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py")
    return FileResponse(path)


from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import monitor
from registry import active, bundle


class Image(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    pixels: list[Annotated[float, Field(ge=0, le=16, allow_inf_nan=False)]] = Field(
        min_length=64, max_length=64
    )


class Label(BaseModel):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    digit: int = Field(ge=0, le=9, strict=True)


@app.get("/health")
def health():
    try:
        v = active()
        bundle(v)
    except Exception as exc:
        raise HTTPException(503, "Run pipeline.py or verify registry") from exc
    return {"ready": True, "version": v}


@app.post("/batch")
def batch(rows: Annotated[list[Image], Field(min_length=1, max_length=100)]):
    return monitor.predict(np.array([x.pixels for x in rows]))


@app.post("/predict")
def single(row: Image):
    return batch([row])[0]


@app.post("/feedback")
def feedback(rows: Annotated[list[Label], Field(min_length=1, max_length=300)]):
    try:
        monitor.feedback([(r.id, r.digit) for r in rows])
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return {"accepted": len(rows)}


@app.get("/monitor")
def status():
    return monitor.snapshot()
