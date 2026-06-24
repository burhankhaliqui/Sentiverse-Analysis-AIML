from __future__ import annotations

import json
import math
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import pandas as pd

from .paths import DATASETS_DIR, FEATURES_DIR, METADATA_DIR, SPLITS_DIR


SUMMARY_FILES = {
    "dataset_summary": METADATA_DIR / "dataset_summary.json",
    "feature_summary": METADATA_DIR / "feature_summary.json",
    "dashboard_data": METADATA_DIR / "dashboard_data.json",
    "model_metrics": METADATA_DIR / "model_metrics.json",
    "dataset_references": METADATA_DIR / "dataset_references.json",
}


def _counts(series: pd.Series, limit: int | None = None) -> dict:
    values = series.value_counts(dropna=False)
    if limit:
        values = values.head(limit)
    return {str(k): int(v) for k, v in values.items()}


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return None if math.isnan(float(value)) or math.isinf(float(value)) else float(value)
    return value


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def build_dashboard_data(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "sources": _counts(df["source_dataset"], 12),
        "languages": _counts(df["language"], 12),
        "scripts": _counts(df["script"], 8),
        "sentiments": _counts(df["sentiment"], 8),
        "emotions": _counts(df["emotion"], 15),
        "code_switching": _counts(df["code_switch_flag"].astype(str)),
        "confidence": _counts(df["confidence_label"].astype(str), 8),
    }


def build_dataset_summary(df: pd.DataFrame) -> dict:
    split_counts = {}
    split_files = {
        "train": ["train_sota_clean.csv", "train.csv"],
        "validation": ["validation_sota_clean.csv", "validation.csv"],
        "test": ["test_sota_clean.csv", "test.csv"],
    }
    for name, candidates in split_files.items():
        path = next((SPLITS_DIR / candidate for candidate in candidates if (SPLITS_DIR / candidate).exists()), SPLITS_DIR / candidates[-1])
        split_counts[name] = int(len(pd.read_csv(path, usecols=["id"]))) if path.exists() else 0
    inventory = METADATA_DIR / "dataset_inventory.csv"
    sources = []
    if inventory.exists():
        raw_sources = pd.read_csv(inventory)
        source_df = raw_sources.astype(object).where(pd.notna(raw_sources), None)
        sources = source_df.to_dict(orient="records")
    return {
        "total_rows": int(len(df)),
        "split_rows": split_counts,
        "source_datasets": sources,
        "language_distribution": _counts(df["language"], 20),
        "script_distribution": _counts(df["script"]),
        "sentiment_distribution": _counts(df["sentiment"]),
        "emotion_distribution": _counts(df["emotion"], 20),
        "source_distribution": _counts(df["source_dataset"]),
    }


def build_feature_summary() -> dict:
    feature_path = FEATURES_DIR / "sota_clean_features.csv"
    if not feature_path.exists():
        feature_path = FEATURES_DIR / "features.csv"
    if not feature_path.exists():
        return {"status": "features_not_available"}
    columns = pd.read_csv(feature_path, nrows=1).columns.tolist()
    groups = {
        "lexical": [c for c in columns if c in {"char_count", "word_count", "unique_word_count", "avg_word_length", "lexical_diversity"}],
        "urdu": [c for c in columns if "urdu" in c],
        "roman_urdu": [c for c in columns if "roman" in c],
        "code_switching": [c for c in columns if "code_switch" in c or "mixed" in c],
        "sentiment_emotion": [c for c in columns if "sentiment" in c or "emotion" in c or "anger" in c or "sadness" in c or "joy" in c or "fear" in c],
        "confidence_explainability": [c for c in columns if "confidence" in c or "matched" in c or "uncertainty" in c or "reference" in c],
        "emoji_punctuation": [c for c in columns if "emoji" in c or "punctuation" in c or "question" in c or "exclamation" in c],
    }
    return {"total_columns": len(columns), "columns": columns, "groups": groups}


def build_model_metrics() -> dict:
    combined = {}
    for file_name in ["baseline_metrics.json", "labeled_model_metrics.json", "sota_clean_model_metrics.json"]:
        path = METADATA_DIR / file_name
        if path.exists():
            combined.update(_read_json(path))
    return combined or {"status": "metrics_not_available"}


def regenerate_summary_cache() -> dict:
    final_path = DATASETS_DIR / "final_dataset.csv"
    if not final_path.exists():
        missing = {"status": "dataset_not_processed"}
        for path in SUMMARY_FILES.values():
            _write_json(path, missing)
        return missing
    cols = ["source_dataset", "language", "script", "sentiment", "emotion", "code_switch_flag", "confidence_label"]
    df = pd.read_csv(final_path, usecols=cols, dtype="string")
    dashboard = _write_json(SUMMARY_FILES["dashboard_data"], build_dashboard_data(df))
    dataset = _write_json(SUMMARY_FILES["dataset_summary"], build_dataset_summary(df))
    features = _write_json(SUMMARY_FILES["feature_summary"], build_feature_summary())
    metrics = _write_json(SUMMARY_FILES["model_metrics"], build_model_metrics())
    references = {"source_datasets": dataset.get("source_datasets", [])}
    _write_json(SUMMARY_FILES["dataset_references"], references)
    load_cached_json.cache_clear()
    return {"dashboard_data": dashboard, "dataset_summary": dataset, "feature_summary": features, "model_metrics": metrics}


@lru_cache(maxsize=16)
def load_cached_json(name: str) -> dict:
    path = SUMMARY_FILES[name]
    if not path.exists():
        regenerate_summary_cache()
    return _read_json(path) if path.exists() else {"status": "cache_not_available"}
