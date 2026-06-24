from __future__ import annotations

import logging
import time
from functools import lru_cache

from src.agentic_ai.agent_core import SentiverseAgent
from src.utils.summary_cache import load_cached_json

logger = logging.getLogger("sentiverse.services")


@lru_cache(maxsize=1)
def get_agent() -> SentiverseAgent:
    return SentiverseAgent()


def _with_timing(payload: dict, start: float) -> dict:
    payload["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return payload


def analyze_text(text: str, model: str = "auto") -> dict:
    start = time.perf_counter()
    result = get_agent().analyze(text, model_choice=model)
    logger.info("analyze_text model=%s ms=%.2f", result.get("model_used"), (time.perf_counter() - start) * 1000)
    return _with_timing(result, start)


def dashboard_data() -> dict:
    start = time.perf_counter()
    return _with_timing(dict(load_cached_json("dashboard_data")), start)


def model_metrics() -> dict:
    start = time.perf_counter()
    return _with_timing(dict(load_cached_json("model_metrics")), start)


def dataset_summary() -> dict:
    start = time.perf_counter()
    return _with_timing(dict(load_cached_json("dataset_summary")), start)


def feature_summary() -> dict:
    start = time.perf_counter()
    return _with_timing(dict(load_cached_json("feature_summary")), start)


def privacy_info() -> dict:
    return {
        "local_processing": "Datasets, model artifacts, uploaded CSVs, and audio files are processed locally by the FastAPI service in this workspace.",
        "temporary_audio": "Audio uploads are written to a temporary file for Whisper transcription and then analyzed as text. They are not intentionally stored as a permanent project artifact.",
        "dataset_transparency": "Every dataset row preserves source_dataset, original_file, dataset_reference, and source_type for traceability.",
        "model_transparency": "Predictions return matched lexical evidence, confidence reasons, uncertainty reasons, dataset references, and similar learned examples.",
        "limitations": [
            "Cached summaries are regenerated after dataset processing or by running scripts/generate_summary_cache.py.",
            "Transformer and Whisper models are lazy-loaded only when those routes are used.",
            "Confidence is an estimated signal, not a guarantee of correctness.",
            "Human review is recommended for low-confidence or sensitive outputs.",
        ],
    }
