from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.backend.schemas.analysis import TextRequest
from app.backend.services import analyze_text, dashboard_data, dataset_summary, feature_summary, model_metrics, privacy_info
from src.voice.speech_pipeline import SpeechPipeline

app = FastAPI(title="SentiVerse AI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
speech_pipeline: SpeechPipeline | None = None


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Processing-Time-ms"] = str(elapsed)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "service": "SentiVerse AI"}


@app.post("/analyze-text")
def analyze_text_route(request: TextRequest):
    return analyze_text(request.text, request.model)


@app.post("/analyze-voice")
async def analyze_voice(file: UploadFile = File(...)):
    global speech_pipeline
    start = time.perf_counter()
    suffix = Path(file.filename or "audio.wav").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    if speech_pipeline is None:
        speech_pipeline = SpeechPipeline()
    result = speech_pipeline.analyze_audio(tmp_path)
    result["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...), limit: int = Query(1000, ge=1, le=5000), preview: int = Query(20, ge=1, le=100)):
    start = time.perf_counter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    df = pd.read_csv(tmp_path, nrows=limit)
    text_col = next((c for c in df.columns if str(c).lower() in {"text", "review", "comment", "tweet", "feedback", "message"}), df.columns[0])
    results = []
    for value in df[text_col].fillna("").head(limit):
        results.append(analyze_text(str(value), "auto"))
    return {
        "text_column": text_col,
        "rows_analyzed": len(results),
        "preview_count": min(preview, len(results)),
        "preview_results": results[:preview],
        "results_truncated": len(results) > preview,
        "processing_time_ms": round((time.perf_counter() - start) * 1000, 2),
    }


@app.get("/dashboard-data")
def dashboard():
    return dashboard_data()


@app.get("/model-metrics")
def metrics():
    return model_metrics()


@app.get("/dataset-summary")
def dataset_summary_route():
    return dataset_summary()


@app.get("/feature-summary")
def feature_summary_route():
    return feature_summary()


@app.get("/privacy-info")
def privacy_info_route():
    return privacy_info()
