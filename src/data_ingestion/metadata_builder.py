from __future__ import annotations

from pathlib import Path

import pandas as pd


def infer_reference_name(path: Path) -> str:
    stem = path.stem.replace("_", " ").replace("-", " ").strip()
    words = " ".join(part.capitalize() if part.islower() else part for part in stem.split())
    return words or path.name


def source_type(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    return suffix.upper() if suffix else "UNKNOWN"


def summarize_dataset(path: Path, df: pd.DataFrame, schema: object) -> dict:
    return {
        "file_name": path.name,
        "absolute_path": str(path.resolve()),
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "detected_text_column": getattr(schema, "text_col", None),
        "detected_sentiment_column": getattr(schema, "sentiment_col", None),
        "detected_emotion_column": getattr(schema, "emotion_col", None),
        "detected_domain_column": getattr(schema, "domain_col", None),
        "reference_name": infer_reference_name(path),
        "source_type": source_type(path),
    }
