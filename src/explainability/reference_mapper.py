from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import pandas as pd

from ..utils.paths import DATASETS_DIR, METADATA_DIR


class ReferenceMapper:
    def __init__(self):
        self.final_path = DATASETS_DIR / "final_dataset.csv"
        self.metadata_path = METADATA_DIR / "dataset_inventory.csv"

    def reference_sources(self, result: dict, limit: int = 3) -> list[str]:
        sources = self._reference_sources_cached()
        if sources:
            return sources[:limit]
        return ["Roman Urdu Corpus", "Daraz Reviews Dataset", "RU-EN Emotion Dataset"][:limit]

    @lru_cache(maxsize=1)
    def _reference_sources_cached(self) -> list[str]:
        if self.metadata_path.exists():
            meta = pd.read_csv(self.metadata_path)
            return meta.get("reference_name", pd.Series(dtype=str)).dropna().tolist()
        return []

    def similar_examples(self, text: str, limit: int = 3) -> list[str]:
        examples = self._examples_cached()
        query = set((text or "").lower().split())
        scored = []
        for value in examples:
            words = set(value.lower().split())
            score = len(query & words) / max(len(query | words), 1)
            if score > 0:
                scored.append((score, value))
        return [v for _, v in sorted(scored, reverse=True)[:limit]]

    @lru_cache(maxsize=1)
    def _examples_cached(self) -> list[str]:
        if not self.final_path.exists():
            return []
        try:
            df = pd.read_csv(self.final_path, usecols=["normalized_text"]).dropna().head(5000)
            return df["normalized_text"].astype(str).tolist()
        except Exception:
            return []
