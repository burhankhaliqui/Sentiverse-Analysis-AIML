from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from ..utils.config import DOMAIN_HINTS, EMOTION_HINTS, SENTIMENT_HINTS, TEXT_HINTS


@dataclass
class DatasetSchema:
    text_col: str | None
    sentiment_col: str | None
    emotion_col: str | None
    domain_col: str | None
    language_col: str | None


def _score_column(name: str, hints: list[str]) -> int:
    lowered = re.sub(r"[^a-z0-9]+", "_", str(name).lower())
    score = 0
    for hint in hints:
        if hint in lowered:
            score += 5
    return score


def detect_schema(df: pd.DataFrame) -> DatasetSchema:
    columns = list(df.columns)
    normalized_names = {str(col).strip().lower(): col for col in columns}
    text_scores = {}
    for col in columns:
        sample = df[col].dropna().astype(str).head(100)
        avg_len = sample.map(len).mean() if len(sample) else 0
        uniqueness = sample.nunique() / max(len(sample), 1)
        text_scores[col] = _score_column(col, TEXT_HINTS) + int(avg_len > 20) * 3 + int(uniqueness > 0.5)

    def best(hints: list[str], extra: str | None = None, exact: list[str] | None = None) -> str | None:
        for name in exact or []:
            if name in normalized_names:
                return normalized_names[name]
        scored = [(col, _score_column(col, hints)) for col in columns]
        if extra:
            scored = [(col, score + (3 if extra in str(col).lower() else 0)) for col, score in scored]
        col, score = max(scored, key=lambda item: item[1]) if scored else (None, 0)
        return col if score > 0 else None

    text_col = max(text_scores, key=text_scores.get) if text_scores else None
    emotion_exact = ["emotion", "emotions", "level 2", "level_2"]
    if "category" in normalized_names:
        values = df[normalized_names["category"]].dropna().astype(str).str.strip().str.lower().head(200)
        emotion_words = {"joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral", "happy", "sad", "love"}
        if values.isin(emotion_words).mean() > 0.10 or values.str.contains("joy|anger|sad|fear|surprise|disgust|happy|love", regex=True).mean() > 0.10:
            emotion_exact.insert(0, "category")
    return DatasetSchema(
        text_col=text_col,
        sentiment_col=best(SENTIMENT_HINTS, exact=["sentiment", "polarity", "label"]),
        emotion_col=best(EMOTION_HINTS + ["level_2", "level 2", "category"], exact=emotion_exact),
        domain_col=best(DOMAIN_HINTS),
        language_col=best(["language", "lang", "script"]),
    )
