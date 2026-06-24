from __future__ import annotations

import hashlib
import re
from typing import Any


def stable_id(*parts: Any) -> str:
    raw = "||".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    return "" if text.lower() in {"nan", "none", "null"} else text


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()
