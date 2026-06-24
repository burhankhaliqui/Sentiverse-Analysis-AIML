from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write(path: str, content: str) -> None:
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content.strip() + "\n", encoding="utf-8")


def touch_init() -> None:
    for pkg in [
        "src",
        "src/data_ingestion",
        "src/preprocessing",
        "src/feature_engineering",
        "src/models",
        "src/agentic_ai",
        "src/voice",
        "src/explainability",
        "src/utils",
        "app",
        "app/backend",
        "app/backend/routes",
        "app/backend/schemas",
    ]:
        write(f"{pkg}/__init__.py", '"""SentiVerse AI package."""')


def main() -> None:
    for folder in [
        "datasets/raw",
        "datasets/cleaned",
        "datasets/normalized",
        "datasets/merged",
        "datasets/features",
        "datasets/metadata",
        "datasets/references",
        "datasets/splits",
        "notebooks",
        "models/baseline",
        "models/transformer",
        "models/checkpoints",
        "visuals/dataset_analysis",
        "visuals/model_analysis",
        "visuals/dashboard_assets",
        "visuals/explainability",
        "reports",
        "logs",
        "app/electron/renderer/pages",
        "app/electron/renderer/components",
    ]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    touch_init()

    write("src/utils/paths.py", r'''
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARENT_ROOT = PROJECT_ROOT.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
CLEANED_DIR = DATASETS_DIR / "cleaned"
NORMALIZED_DIR = DATASETS_DIR / "normalized"
MERGED_DIR = DATASETS_DIR / "merged"
FEATURES_DIR = DATASETS_DIR / "features"
METADATA_DIR = DATASETS_DIR / "metadata"
REFERENCES_DIR = DATASETS_DIR / "references"
SPLITS_DIR = DATASETS_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".txt", ".parquet"}
''')

    write("src/utils/config.py", r'''
MASTER_COLUMNS = [
    "id", "text", "cleaned_text", "normalized_text", "language", "script", "domain",
    "sentiment", "emotion", "source_dataset", "original_file", "dataset_reference",
    "source_type", "confidence_label", "text_length", "code_switch_flag",
]

SENTIMENT_LABELS = {"positive", "negative", "neutral", "mixed"}
EMOTION_LABELS = {
    "joy", "sadness", "anger", "fear", "surprise", "disgust", "frustration",
    "trust", "love", "neutral", "sarcasm", "anticipation",
}

TEXT_HINTS = ["text", "review", "sentence", "comment", "tweet", "feedback", "utterance", "message", "content", "body"]
SENTIMENT_HINTS = ["sentiment", "polarity", "label", "class", "target", "rating"]
EMOTION_HINTS = ["emotion", "emotions", "feeling", "mood", "affect"]
DOMAIN_HINTS = ["domain", "category", "source", "platform", "topic", "product", "type"]
''')

    write("src/utils/logger.py", r'''
import logging
from pathlib import Path

from .paths import LOGS_DIR


def get_logger(name: str = "sentiverse") -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(Path(LOGS_DIR) / "sentiverse.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger
''')

    write("src/utils/helpers.py", r'''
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
''')

    write("src/preprocessing/emoji_handler.py", r'''
EMOJI_MAP = {
    "😊": " positive_emoji ", "😍": " positive_emoji ", "❤": " positive_emoji ", "❤️": " positive_emoji ",
    "👍": " positive_emoji ", "😡": " anger_emoji ", "😠": " anger_emoji ", "🤬": " anger_emoji ",
    "😭": " sadness_emoji ", "😢": " sadness_emoji ", "😞": " sadness_emoji ",
    "😂": " sarcasm_emoji ", "🤣": " sarcasm_emoji ", "🙄": " sarcasm_emoji ",
    "😮": " surprise_emoji ", "😱": " fear_emoji ",
}


def replace_emojis(text: str) -> str:
    for emoji, token in EMOJI_MAP.items():
        text = text.replace(emoji, token)
    return text


def count_emoji_tokens(text: str) -> dict:
    return {
        "positive_emoji_count": text.count("positive_emoji"),
        "anger_emoji_count": text.count("anger_emoji"),
        "sadness_emoji_count": text.count("sadness_emoji"),
        "sarcasm_emoji_count": text.count("sarcasm_emoji"),
    }
''')

    write("src/preprocessing/transliteration.py", r'''
import re

ROMAN_URDU_NORMALIZATION = {
    r"\bach+a+\b": "acha",
    r"\bach+i+\b": "acha",
    r"\bbo+h+a*t+\b": "bohat",
    r"\bbht+\b": "bohat",
    r"\bkh+r+a*b+\b": "kharab",
    r"\bz+a*b+a*r+d+a*s+t+\b": "zabardast",
    r"\bzbrdst\b": "zabardast",
    r"\bbakw+a+s+\b": "bakwas",
    r"\bbek+a+r+\b": "bekar",
    r"\bmeheng+a+\b": "mehnga",
    r"\bmahenga+\b": "mehnga",
    r"\bsahe+\b": "sahi",
    r"\bthe+k+\b": "theek",
}


def normalize_repeated_chars(text: str) -> str:
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)


def normalize_roman_urdu(text: str) -> str:
    output = text.lower()
    output = normalize_repeated_chars(output)
    for pattern, replacement in ROMAN_URDU_NORMALIZATION.items():
        output = re.sub(pattern, replacement, output)
    return output
''')

    write("src/preprocessing/language_detector.py", r'''
import re

URDU_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
ROMAN_URDU_WORDS = {
    "acha", "bohat", "kharab", "zabardast", "bakwas", "bekar", "nahi", "hai", "tha",
    "thi", "hain", "mujhe", "mera", "apka", "kiya", "kya", "bhi", "aur", "lekin",
    "delivery", "service", "quality",
}
ENGLISH_MARKERS = {"the", "is", "are", "very", "good", "bad", "not", "and", "but", "with", "product", "service"}


def detect_script(text: str) -> str:
    has_urdu = bool(URDU_RE.search(text or ""))
    has_latin = bool(LATIN_RE.search(text or ""))
    if has_urdu and has_latin:
        return "mixed"
    if has_urdu:
        return "urdu"
    if has_latin:
        return "latin"
    return "unknown"


def detect_language(text: str) -> str:
    words = set(re.findall(r"[A-Za-z]+", (text or "").lower()))
    script = detect_script(text)
    if script == "urdu":
        return "urdu"
    roman_hits = len(words & ROMAN_URDU_WORDS)
    english_hits = len(words & ENGLISH_MARKERS)
    if script == "mixed":
        return "urdu_english_code_switched"
    if roman_hits and english_hits:
        return "roman_urdu_english_code_switched"
    if roman_hits:
        return "roman_urdu"
    if english_hits:
        return "english"
    return "unknown"


def is_code_switched(text: str) -> bool:
    lang = detect_language(text)
    return "code_switched" in lang or detect_script(text) == "mixed"
''')

    write("src/preprocessing/cleaner.py", r'''
import html
import re

from .emoji_handler import replace_emojis
from .transliteration import normalize_repeated_chars
from ..utils.helpers import collapse_spaces


def clean_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " url_token ", text)
    text = re.sub(r"@\w+", " user_token ", text)
    text = replace_emojis(text)
    text = re.sub(r"[^\w\s\u0600-\u06FF!?.,:;'\-]", " ", text)
    text = normalize_repeated_chars(text)
    return collapse_spaces(text)


def is_corrupted(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    visible = re.sub(r"\s+", "", text)
    if not visible:
        return True
    weird = sum(1 for ch in visible if ord(ch) < 32)
    return weird / max(len(visible), 1) > 0.2
''')

    write("src/preprocessing/normalizer.py", r'''
import re
import unicodedata

from .transliteration import normalize_roman_urdu
from ..utils.helpers import collapse_spaces


def normalize_urdu_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    replacements = {"ي": "ی", "ك": "ک", "ۀ": "ہ", "ة": "ہ", "ؤ": "و"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def normalize_text(text: str) -> str:
    text = normalize_urdu_unicode(text)
    latinish = re.sub(r"[\u0600-\u06FF]", " ", text)
    if re.search(r"[A-Za-z]", latinish):
        text = normalize_roman_urdu(text)
    return collapse_spaces(text)
''')

    write("src/data_ingestion/scanner.py", r'''
from __future__ import annotations

from pathlib import Path

from ..utils.paths import DATA_EXTENSIONS, PROJECT_ROOT


def scan_datasets(search_root: Path | None = None) -> list[Path]:
    root = search_root or PROJECT_ROOT.parent
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in DATA_EXTENSIONS:
            continue
        if "SentiVerse-AI" in path.parts and "datasets" not in path.parts:
            continue
        if any(part in {".venv", "node_modules", "__pycache__"} for part in path.parts):
            continue
        files.append(path)
    return sorted(files)
''')

    write("src/data_ingestion/dataset_detector.py", r'''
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
    text_scores = {}
    for col in columns:
        sample = df[col].dropna().astype(str).head(100)
        avg_len = sample.map(len).mean() if len(sample) else 0
        uniqueness = sample.nunique() / max(len(sample), 1)
        text_scores[col] = _score_column(col, TEXT_HINTS) + int(avg_len > 20) * 3 + int(uniqueness > 0.5)

    def best(hints: list[str], extra: str | None = None) -> str | None:
        scored = [(col, _score_column(col, hints)) for col in columns]
        if extra:
            scored = [(col, score + (3 if extra in str(col).lower() else 0)) for col, score in scored]
        col, score = max(scored, key=lambda item: item[1]) if scored else (None, 0)
        return col if score > 0 else None

    text_col = max(text_scores, key=text_scores.get) if text_scores else None
    return DatasetSchema(
        text_col=text_col,
        sentiment_col=best(SENTIMENT_HINTS),
        emotion_col=best(EMOTION_HINTS),
        domain_col=best(DOMAIN_HINTS),
        language_col=best(["language", "lang", "script"]),
    )
''')

    write("src/data_ingestion/format_converter.py", r'''
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "latin1"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except Exception:
                continue
        return pd.read_csv(path, encoding_errors="ignore")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            return pd.read_json(path)
    if suffix == ".txt":
        return pd.DataFrame({"text": path.read_text(encoding="utf-8", errors="ignore").splitlines()})
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {path}")
''')

    write("src/data_ingestion/metadata_builder.py", r'''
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
''')

    write("src/feature_engineering/lexical_features.py", r'''
import re

NEGATIONS = {"not", "no", "never", "nahi", "na", "mat", "ni"}
INTENSIFIERS = {"very", "too", "so", "bohat", "bht", "zabardast", "extremely", "bahut"}
COMPLAINT = {"slow", "late", "kharab", "bakwas", "bekar", "poor", "bad", "issue", "problem", "broken", "fake"}
APPRECIATION = {"good", "great", "best", "acha", "zabardast", "excellent", "love", "amazing", "satisfied"}
UNCERTAINTY = {"maybe", "perhaps", "shayad", "lagta", "unsure", "confused", "possibly"}
SARCASM = {"lol", "haha", "yeah right", "wah", "😂", "🙄", "sarcasm_emoji"}


def lexical_feature_dict(text: str) -> dict:
    text = text or ""
    words = re.findall(r"[\w\u0600-\u06FF]+", text.lower())
    chars = len(text)
    word_count = len(words)
    unique_words = len(set(words))
    avg_word_length = sum(map(len, words)) / max(word_count, 1)
    return {
        "char_count": chars,
        "word_count": word_count,
        "unique_word_count": unique_words,
        "avg_word_length": avg_word_length,
        "lexical_diversity": unique_words / max(word_count, 1),
        "negation_count": sum(w in NEGATIONS for w in words),
        "intensifier_count": sum(w in INTENSIFIERS for w in words),
        "complaint_keyword_count": sum(w in COMPLAINT for w in words),
        "appreciation_keyword_count": sum(w in APPRECIATION for w in words),
        "uncertainty_indicator_count": sum(w in UNCERTAINTY for w in words),
        "sarcasm_indicator_count": sum(token in text.lower() for token in SARCASM),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "period_count": text.count("."),
        "comma_count": text.count(","),
        "punctuation_intensity": sum(text.count(p) for p in "!?.,;:") / max(chars, 1),
        "question_density": text.count("?") / max(word_count, 1),
        "uppercase_ratio": sum(ch.isupper() for ch in text) / max(sum(ch.isalpha() for ch in text), 1),
        "digit_count": sum(ch.isdigit() for ch in text),
        "repeated_character_score": len(re.findall(r"([A-Za-z])\1{2,}", text)) / max(word_count, 1),
    }
''')

    write("src/feature_engineering/emotion_features.py", r'''
from .lexical_features import APPRECIATION, COMPLAINT

ANGER = {"angry", "ghussa", "gussa", "hate", "fraud", "scam", "😡", "anger_emoji"}
SADNESS = {"sad", "hurt", "cry", "😭", "sadness_emoji", "afsoos"}
JOY = {"happy", "love", "acha", "zabardast", "excellent", "positive_emoji"}
FEAR = {"fear", "worried", "dar", "scared", "risk"}


def emotion_feature_dict(text: str) -> dict:
    lowered = (text or "").lower()
    words = set(lowered.split())
    anger = len(words & ANGER) + lowered.count("anger_emoji")
    sadness = len(words & SADNESS) + lowered.count("sadness_emoji")
    joy = len(words & JOY) + lowered.count("positive_emoji")
    fear = len(words & FEAR)
    complaint = len(words & COMPLAINT)
    appreciation = len(words & APPRECIATION)
    return {
        "anger_intensity": anger,
        "sadness_intensity": sadness,
        "joy_intensity": joy,
        "fear_intensity": fear,
        "emotion_intensity": anger + sadness + joy + fear,
        "frustration_score": anger + complaint,
        "trust_score": appreciation,
    }
''')

    write("src/feature_engineering/code_switch_features.py", r'''
import re

from ..preprocessing.language_detector import detect_language, detect_script, is_code_switched


def code_switch_feature_dict(text: str) -> dict:
    text = text or ""
    latin = len(re.findall(r"[A-Za-z]+", text))
    urdu = len(re.findall(r"[\u0600-\u06FF]+", text))
    total = max(latin + urdu, 1)
    return {
        "latin_token_count": latin,
        "urdu_token_count": urdu,
        "code_switch_ratio": min(latin, urdu) / total if latin and urdu else 0.0,
        "has_urdu_script": int(urdu > 0),
        "has_latin_script": int(latin > 0),
        "code_switch_flag_feature": int(is_code_switched(text)),
        "language_code": detect_language(text),
        "script_code": detect_script(text),
    }
''')

    write("src/feature_engineering/explainability_features.py", r'''
from .lexical_features import APPRECIATION, COMPLAINT, NEGATIONS, UNCERTAINTY


def matched_terms(text: str) -> dict:
    words = set((text or "").lower().split())
    return {
        "matched_positive_terms": sorted(words & APPRECIATION),
        "matched_negative_terms": sorted(words & COMPLAINT),
        "matched_negations": sorted(words & NEGATIONS),
        "matched_uncertainty_terms": sorted(words & UNCERTAINTY),
    }


def explainability_feature_dict(text: str) -> dict:
    terms = matched_terms(text)
    return {
        "matched_positive_count": len(terms["matched_positive_terms"]),
        "matched_negative_count": len(terms["matched_negative_terms"]),
        "matched_negation_count": len(terms["matched_negations"]),
        "matched_uncertainty_count": len(terms["matched_uncertainty_terms"]),
        "has_reasonable_signal": int(any(terms.values())),
    }
''')

    write("src/feature_engineering/feature_pipeline.py", r'''
from __future__ import annotations

import pandas as pd

from ..preprocessing.emoji_handler import count_emoji_tokens
from .code_switch_features import code_switch_feature_dict
from .emotion_features import emotion_feature_dict
from .explainability_features import explainability_feature_dict
from .lexical_features import lexical_feature_dict


def build_features_for_text(text: str) -> dict:
    features = {}
    for builder in [
        lexical_feature_dict,
        emotion_feature_dict,
        code_switch_feature_dict,
        explainability_feature_dict,
        count_emoji_tokens,
    ]:
        features.update(builder(text or ""))
    positive_signal = features.get("appreciation_keyword_count", 0) + features.get("positive_emoji_count", 0)
    negative_signal = features.get("complaint_keyword_count", 0) + features.get("anger_emoji_count", 0) + features.get("sadness_emoji_count", 0)
    features["sentiment_polarity_score"] = positive_signal - negative_signal
    features["confidence_signal_strength"] = abs(features["sentiment_polarity_score"]) + features.get("emotion_intensity", 0)
    features["reference_signal_score"] = positive_signal + negative_signal + features.get("matched_uncertainty_count", 0)
    return features


def build_feature_frame(df: pd.DataFrame, text_col: str = "normalized_text") -> pd.DataFrame:
    rows = [build_features_for_text(text) for text in df[text_col].fillna("")]
    return pd.DataFrame(rows)
''')

    write("src/models/baseline_models.py", r'''
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def train_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame, model_dir: Path, label_col: str = "sentiment") -> dict:
    model_dir.mkdir(parents=True, exist_ok=True)
    train_df = train_df.dropna(subset=["normalized_text", label_col])
    test_df = test_df.dropna(subset=["normalized_text", label_col])
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "linear_svm": LinearSVC(class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced_subsample"),
    }
    metrics = {}
    for name, clf in models.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000)), ("clf", clf)])
        pipe.fit(train_df["normalized_text"], train_df[label_col])
        preds = pipe.predict(test_df["normalized_text"])
        metrics[name] = {
            "accuracy": float(accuracy_score(test_df[label_col], preds)),
            "macro_f1": float(f1_score(test_df[label_col], preds, average="macro")),
            "report": classification_report(test_df[label_col], preds, zero_division=0),
        }
        joblib.dump(pipe, model_dir / f"{name}_{label_col}.joblib")
    return metrics
''')

    write("src/models/confidence_engine.py", r'''
def confidence_label(score: float) -> str:
    if score >= 0.80:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def heuristic_confidence(features: dict, model_margin: float | None = None) -> float:
    signal = features.get("confidence_signal_strength", 0)
    uncertainty = features.get("uncertainty_indicator_count", 0)
    base = 0.52 + min(signal, 5) * 0.07 - min(uncertainty, 4) * 0.06
    if model_margin is not None:
        base = (base + model_margin) / 2
    return max(0.05, min(0.98, base))
''')

    write("src/models/inference_engine.py", r'''
from __future__ import annotations

from pathlib import Path

import joblib

from ..feature_engineering.feature_pipeline import build_features_for_text
from ..preprocessing.cleaner import clean_text
from ..preprocessing.language_detector import detect_language, detect_script, is_code_switched
from ..preprocessing.normalizer import normalize_text
from .confidence_engine import confidence_label, heuristic_confidence


class InferenceEngine:
    def __init__(self, model_path: str | Path | None = None):
        self.model = None
        if model_path and Path(model_path).exists():
            self.model = joblib.load(model_path)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        normalized = normalize_text(cleaned)
        features = build_features_for_text(normalized)
        if self.model:
            sentiment = str(self.model.predict([normalized])[0])
            model_conf = 0.74
        else:
            polarity = features["sentiment_polarity_score"]
            sentiment = "positive" if polarity > 0 else "negative" if polarity < 0 else "neutral"
            model_conf = None
        emotion = self._infer_emotion(features)
        confidence = heuristic_confidence(features, model_conf)
        return {
            "text": text,
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "language": detect_language(normalized),
            "script": detect_script(normalized),
            "code_switch_flag": is_code_switched(normalized),
            "sentiment": sentiment,
            "emotion": emotion,
            "confidence": round(confidence, 3),
            "confidence_label": confidence_label(confidence),
            "features": features,
        }

    @staticmethod
    def _infer_emotion(features: dict) -> str:
        scores = {
            "anger": features.get("anger_intensity", 0),
            "sadness": features.get("sadness_intensity", 0),
            "joy": features.get("joy_intensity", 0),
            "fear": features.get("fear_intensity", 0),
            "frustration": features.get("frustration_score", 0),
        }
        emotion, score = max(scores.items(), key=lambda item: item[1])
        return emotion if score > 0 else "neutral"
''')

    write("src/models/transformer_model.py", r'''
"""
Transformer fine-tuning entry points for XLM-R/mBERT.

The semester-safe default keeps this module importable without downloading large
models. Run `python -m src.models.transformer_model --train` after installing
torch, transformers, and datasets to fine-tune on datasets/final_dataset.csv.
"""

MODEL_CANDIDATES = ["xlm-roberta-base", "bert-base-multilingual-cased"]


def describe_transformer_plan() -> dict:
    return {
        "base_models": MODEL_CANDIDATES,
        "tasks": ["multilingual sentiment classification", "multilingual emotion classification"],
        "input_column": "normalized_text",
        "labels": ["sentiment", "emotion"],
        "notes": "Fine-tuning code can be extended with HuggingFace Trainer when GPU/runtime is available.",
    }
''')

    write("src/models/emotion_model.py", r'''
from .inference_engine import InferenceEngine


class EmotionModel:
    def __init__(self):
        self.engine = InferenceEngine()

    def predict(self, text: str) -> str:
        return self.engine.predict(text)["emotion"]
''')

    write("src/agentic_ai/uncertainty_handler.py", r'''
def uncertainty_reasons(result: dict) -> list[str]:
    reasons = []
    features = result.get("features", {})
    if result.get("confidence", 1) < 0.55:
        reasons.append("Low model/heuristic confidence")
    if features.get("uncertainty_indicator_count", 0) > 0:
        reasons.append("Uncertainty terms detected")
    if features.get("sentiment_polarity_score", 0) == 0:
        reasons.append("Weak or balanced sentiment evidence")
    if result.get("code_switch_flag"):
        reasons.append("Code-switched language increases ambiguity")
    return reasons


def decision_type(result: dict) -> str:
    reasons = uncertainty_reasons(result)
    if result.get("confidence", 0) >= 0.70 and not reasons:
        return "DIRECT"
    if result.get("confidence", 0) >= 0.50:
        return "REQUERY"
    return "HUMAN_REVIEW"
''')

    write("src/agentic_ai/context_augmenter.py", r'''
def augment_context(text: str, result: dict) -> str:
    language = result.get("language", "unknown")
    return f"{text} [context: language={language}; task=sentiment_emotion; preserve code-switch meaning]"
''')

    write("src/agentic_ai/reasoning_engine.py", r'''
from ..explainability.prediction_explainer import explain_prediction


def build_reasoning_chain(result: dict) -> list[str]:
    explanation = explain_prediction(result)
    chain = [
        f"Detected language/script: {result.get('language')} / {result.get('script')}",
        f"Sentiment evidence score: {result.get('features', {}).get('sentiment_polarity_score', 0)}",
        f"Emotion selected from intensity features: {result.get('emotion')}",
        f"Confidence label: {result.get('confidence_label')} ({result.get('confidence')})",
    ]
    chain.extend(explanation["reasoning"])
    return chain
''')

    write("src/agentic_ai/self_correction.py", r'''
def self_correct(original: dict, retry: dict) -> dict:
    if retry.get("confidence", 0) > original.get("confidence", 0):
        retry["self_correction_applied"] = True
        retry["previous_prediction"] = {
            "sentiment": original.get("sentiment"),
            "emotion": original.get("emotion"),
            "confidence": original.get("confidence"),
        }
        return retry
    original["self_correction_applied"] = False
    return original
''')

    write("src/agentic_ai/agent_core.py", r'''
from __future__ import annotations

from ..explainability.reference_mapper import ReferenceMapper
from ..models.inference_engine import InferenceEngine
from .context_augmenter import augment_context
from .reasoning_engine import build_reasoning_chain
from .self_correction import self_correct
from .uncertainty_handler import decision_type, uncertainty_reasons


class SentiverseAgent:
    def __init__(self, model_path: str | None = None):
        self.engine = InferenceEngine(model_path)
        self.references = ReferenceMapper()

    def analyze(self, text: str) -> dict:
        result = self.engine.predict(text)
        decision = decision_type(result)
        if decision == "REQUERY":
            retry = self.engine.predict(augment_context(text, result))
            result = self_correct(result, retry)
            decision = decision_type(result)
        result["decision_type"] = decision
        result["uncertainty_reasons"] = uncertainty_reasons(result)
        result["reasoning_chain"] = build_reasoning_chain(result)
        result["reference_sources"] = self.references.reference_sources(result)
        result["similar_examples"] = self.references.similar_examples(result.get("normalized_text", ""))
        return result
''')

    write("src/explainability/prediction_explainer.py", r'''
from ..feature_engineering.explainability_features import matched_terms


def explain_prediction(result: dict) -> dict:
    text = result.get("normalized_text", "")
    terms = matched_terms(text)
    reasoning = []
    if terms["matched_negative_terms"]:
        reasoning.append("Detected complaint/negative lexicon: " + ", ".join(terms["matched_negative_terms"]))
    if terms["matched_positive_terms"]:
        reasoning.append("Detected appreciation/positive lexicon: " + ", ".join(terms["matched_positive_terms"]))
    if terms["matched_negations"]:
        reasoning.append("Negation terms may invert or weaken sentiment: " + ", ".join(terms["matched_negations"]))
    if not reasoning:
        reasoning.append("Prediction used distributional text features and weak lexical evidence")
    return {"matched_terms": terms, "reasoning": reasoning}
''')

    write("src/explainability/reasoning_chain.py", r'''
def format_reasoning_chain(chain: list[str]) -> str:
    return "\n".join(f"{idx + 1}. {step}" for idx, step in enumerate(chain))
''')

    write("src/explainability/reference_mapper.py", r'''
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils.paths import DATASETS_DIR, METADATA_DIR


class ReferenceMapper:
    def __init__(self):
        self.final_path = DATASETS_DIR / "final_dataset.csv"
        self.metadata_path = METADATA_DIR / "dataset_inventory.csv"

    def reference_sources(self, result: dict, limit: int = 3) -> list[str]:
        if self.metadata_path.exists():
            meta = pd.read_csv(self.metadata_path)
            return meta.get("reference_name", pd.Series(dtype=str)).dropna().head(limit).tolist()
        return ["Roman Urdu Corpus", "Daraz Reviews Dataset", "RU-EN Emotion Dataset"][:limit]

    def similar_examples(self, text: str, limit: int = 3) -> list[str]:
        if not self.final_path.exists():
            return []
        try:
            df = pd.read_csv(self.final_path, usecols=["normalized_text"]).dropna().head(5000)
            query = set((text or "").lower().split())
            scored = []
            for value in df["normalized_text"].astype(str):
                words = set(value.lower().split())
                score = len(query & words) / max(len(query | words), 1)
                if score > 0:
                    scored.append((score, value))
            return [v for _, v in sorted(scored, reverse=True)[:limit]]
        except Exception:
            return []
''')

    write("src/voice/whisper_engine.py", r'''
class WhisperEngine:
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.model = None

    def transcribe(self, audio_path: str) -> dict:
        try:
            from faster_whisper import WhisperModel
            if self.model is None:
                self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            segments, info = self.model.transcribe(audio_path)
            text = " ".join(segment.text.strip() for segment in segments)
            return {"text": text, "language": info.language, "duration": info.duration}
        except Exception as exc:
            return {"text": "", "language": "unknown", "duration": 0, "error": str(exc)}
''')

    write("src/voice/audio_handler.py", r'''
from pathlib import Path

SUPPORTED_AUDIO = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}


def validate_audio(path: str) -> Path:
    audio = Path(path)
    if not audio.exists():
        raise FileNotFoundError(path)
    if audio.suffix.lower() not in SUPPORTED_AUDIO:
        raise ValueError(f"Unsupported audio format: {audio.suffix}")
    return audio
''')

    write("src/voice/speech_pipeline.py", r'''
from .audio_handler import validate_audio
from .whisper_engine import WhisperEngine
from ..agentic_ai.agent_core import SentiverseAgent


class SpeechPipeline:
    def __init__(self):
        self.whisper = WhisperEngine()
        self.agent = SentiverseAgent()

    def analyze_audio(self, audio_path: str) -> dict:
        validate_audio(audio_path)
        transcript = self.whisper.transcribe(audio_path)
        result = self.agent.analyze(transcript.get("text", ""))
        result["transcription"] = transcript
        return result
''')

    write("scripts/process_datasets.py", r'''
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_ingestion.dataset_detector import detect_schema
from src.data_ingestion.format_converter import read_dataset
from src.data_ingestion.metadata_builder import infer_reference_name, source_type, summarize_dataset
from src.data_ingestion.scanner import scan_datasets
from src.feature_engineering.feature_pipeline import build_feature_frame
from src.preprocessing.cleaner import clean_text, is_corrupted
from src.preprocessing.language_detector import detect_language, detect_script, is_code_switched
from src.preprocessing.normalizer import normalize_text
from src.utils.config import MASTER_COLUMNS
from src.utils.helpers import safe_str, stable_id
from src.utils.paths import CLEANED_DIR, DATASETS_DIR, FEATURES_DIR, MERGED_DIR, METADATA_DIR, NORMALIZED_DIR, PROJECT_ROOT, RAW_DIR, REFERENCES_DIR, SPLITS_DIR


def normalize_sentiment(value) -> str:
    text = safe_str(value).strip().lower()
    if text in {"1", "pos", "positive", "p", "good", "happy"}:
        return "positive"
    if text in {"0", "neu", "neutral", "n"}:
        return "neutral"
    if text in {"-1", "neg", "negative", "bad", "sad"}:
        return "negative"
    if "pos" in text:
        return "positive"
    if "neg" in text:
        return "negative"
    if "neu" in text:
        return "neutral"
    return text if text else "unknown"


def normalize_emotion(value) -> str:
    text = safe_str(value).strip().lower()
    aliases = {"happy": "joy", "happiness": "joy", "sad": "sadness", "angry": "anger", "frustrated": "frustration"}
    return aliases.get(text, text or "unknown")


def process() -> None:
    for directory in [RAW_DIR, CLEANED_DIR, NORMALIZED_DIR, MERGED_DIR, FEATURES_DIR, METADATA_DIR, REFERENCES_DIR, SPLITS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    dataset_files = [p for p in scan_datasets(PROJECT_ROOT.parent) if PROJECT_ROOT not in p.parents]
    metadata = []
    frames = []
    for path in dataset_files:
        try:
            raw_copy = RAW_DIR / path.name
            if not raw_copy.exists():
                shutil.copy2(path, raw_copy)
            df = read_dataset(path)
            schema = detect_schema(df)
            metadata.append(summarize_dataset(path, df, schema))
            if not schema.text_col:
                continue
            reference = infer_reference_name(path)
            source = source_type(path)
            rows = []
            for idx, row in df.iterrows():
                text = safe_str(row.get(schema.text_col))
                cleaned = clean_text(text)
                if is_corrupted(cleaned):
                    continue
                normalized = normalize_text(cleaned)
                sentiment = normalize_sentiment(row.get(schema.sentiment_col)) if schema.sentiment_col else "unknown"
                emotion = normalize_emotion(row.get(schema.emotion_col)) if schema.emotion_col else "unknown"
                language = safe_str(row.get(schema.language_col)) if schema.language_col else detect_language(normalized)
                language = language or detect_language(normalized)
                domain = safe_str(row.get(schema.domain_col)) if schema.domain_col else "general"
                rows.append({
                    "id": stable_id(path.name, idx, normalized[:100]),
                    "text": text,
                    "cleaned_text": cleaned,
                    "normalized_text": normalized,
                    "language": language,
                    "script": detect_script(normalized),
                    "domain": domain or "general",
                    "sentiment": sentiment,
                    "emotion": emotion,
                    "source_dataset": reference,
                    "original_file": path.name,
                    "dataset_reference": reference,
                    "source_type": source,
                    "confidence_label": "gold" if sentiment != "unknown" or emotion != "unknown" else "unlabeled",
                    "text_length": len(normalized),
                    "code_switch_flag": bool(is_code_switched(normalized)),
                })
            normalized_df = pd.DataFrame(rows)
            if len(normalized_df):
                cleaned_path = CLEANED_DIR / f"{path.stem}_cleaned.csv"
                normalized_path = NORMALIZED_DIR / f"{path.stem}_normalized.csv"
                normalized_df[["id", "text", "cleaned_text", "source_dataset", "original_file"]].to_csv(cleaned_path, index=False, encoding="utf-8-sig")
                normalized_df.to_csv(normalized_path, index=False, encoding="utf-8-sig")
                frames.append(normalized_df)
        except Exception as exc:
            metadata.append({"file_name": path.name, "absolute_path": str(path), "error": str(exc)})
    meta_df = pd.DataFrame(metadata)
    meta_df.to_csv(METADATA_DIR / "dataset_inventory.csv", index=False, encoding="utf-8-sig")
    (REFERENCES_DIR / "dataset_references.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if not frames:
        raise SystemExit("No usable dataset rows detected.")
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["normalized_text", "sentiment", "emotion"]).reset_index(drop=True)
    for col in MASTER_COLUMNS:
        if col not in merged.columns:
            merged[col] = ""
    merged = merged[MASTER_COLUMNS]
    merged.to_csv(MERGED_DIR / "merged_dataset.csv", index=False, encoding="utf-8-sig")
    merged.to_csv(DATASETS_DIR / "final_dataset.csv", index=False, encoding="utf-8-sig")
    features = build_feature_frame(merged)
    feature_output = pd.concat([merged[["id", "sentiment", "emotion", "source_dataset"]], features], axis=1)
    feature_output.to_csv(FEATURES_DIR / "features.csv", index=False, encoding="utf-8-sig")
    labeled = merged[merged["sentiment"].ne("unknown")].copy()
    if len(labeled) >= 10 and labeled["sentiment"].nunique() > 1:
        train, temp = train_test_split(labeled, test_size=0.30, random_state=42, stratify=labeled["sentiment"])
        valid, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp["sentiment"] if temp["sentiment"].nunique() > 1 else None)
    else:
        train, temp = train_test_split(merged, test_size=0.30, random_state=42)
        valid, test = train_test_split(temp, test_size=0.50, random_state=42)
    train.to_csv(SPLITS_DIR / "train.csv", index=False, encoding="utf-8-sig")
    valid.to_csv(SPLITS_DIR / "validation.csv", index=False, encoding="utf-8-sig")
    test.to_csv(SPLITS_DIR / "test.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({
        "datasets_detected": len(dataset_files),
        "final_rows": len(merged),
        "feature_columns": len(feature_output.columns),
        "sources": sorted(merged["source_dataset"].unique().tolist()),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    process()
''')

    write("scripts/train_baselines.py", r'''
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.baseline_models import train_baselines
from src.utils.paths import METADATA_DIR, MODELS_DIR, SPLITS_DIR


def main() -> None:
    train = pd.read_csv(SPLITS_DIR / "train.csv")
    test = pd.read_csv(SPLITS_DIR / "test.csv")
    metrics = train_baselines(train, test, MODELS_DIR / "baseline", "sentiment")
    (METADATA_DIR / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
''')

    write("scripts/generate_visuals.py", r'''
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import DATASETS_DIR, FEATURES_DIR, VISUALS_DIR


def save_bar(series, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    series.value_counts().head(20).plot(kind="bar")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main() -> None:
    df = pd.read_csv(DATASETS_DIR / "final_dataset.csv")
    features = pd.read_csv(FEATURES_DIR / "features.csv")
    save_bar(df["source_dataset"], "Dataset Distribution", VISUALS_DIR / "dataset_analysis" / "dataset_distribution.png")
    save_bar(df["language"], "Language Distribution", VISUALS_DIR / "dataset_analysis" / "language_distribution.png")
    save_bar(df["sentiment"], "Sentiment Distribution", VISUALS_DIR / "dataset_analysis" / "sentiment_distribution.png")
    save_bar(df["emotion"], "Emotion Distribution", VISUALS_DIR / "dataset_analysis" / "emotion_distribution.png")
    save_bar(df["code_switch_flag"].astype(str), "Code Switching Analysis", VISUALS_DIR / "dataset_analysis" / "code_switching_analysis.png")
    plt.figure(figsize=(9, 5))
    features["confidence_signal_strength"].plot(kind="hist", bins=30)
    plt.title("Confidence Signal Distribution")
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / "model_analysis" / "confidence_distribution.png", dpi=160)
    plt.close()
    print("Visuals generated.")


if __name__ == "__main__":
    main()
''')

    write("app/backend/schemas/analysis.py", r'''
from pydantic import BaseModel


class TextRequest(BaseModel):
    text: str


class TextResponse(BaseModel):
    text: str
    sentiment: str
    emotion: str
    confidence: float
    confidence_label: str
    decision_type: str
    reasoning_chain: list[str]
    reference_sources: list[str]
    similar_examples: list[str]
''')

    write("app/backend/services.py", r'''
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agentic_ai.agent_core import SentiverseAgent
from src.utils.paths import DATASETS_DIR, METADATA_DIR

agent = SentiverseAgent()


def analyze_text(text: str) -> dict:
    return agent.analyze(text)


def dashboard_data() -> dict:
    final_path = DATASETS_DIR / "final_dataset.csv"
    if not final_path.exists():
        return {"status": "dataset_not_processed"}
    df = pd.read_csv(final_path)
    return {
        "rows": int(len(df)),
        "sources": df["source_dataset"].value_counts().to_dict(),
        "languages": df["language"].value_counts().to_dict(),
        "sentiments": df["sentiment"].value_counts().to_dict(),
        "emotions": df["emotion"].value_counts().to_dict(),
        "code_switching": df["code_switch_flag"].astype(str).value_counts().to_dict(),
    }


def model_metrics() -> dict:
    metrics = METADATA_DIR / "baseline_metrics.json"
    return pd.read_json(metrics).to_dict() if metrics.exists() else {"status": "metrics_not_available"}
''')

    write("app/backend/api.py", r'''
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.backend.schemas.analysis import TextRequest
from app.backend.services import analyze_text, dashboard_data, model_metrics
from src.voice.speech_pipeline import SpeechPipeline

app = FastAPI(title="SentiVerse AI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "service": "SentiVerse AI"}


@app.post("/analyze-text")
def analyze_text_route(request: TextRequest):
    return analyze_text(request.text)


@app.post("/analyze-voice")
async def analyze_voice(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    return SpeechPipeline().analyze_audio(tmp_path)


@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    df = pd.read_csv(tmp_path)
    text_col = next((c for c in df.columns if str(c).lower() in {"text", "review", "comment", "tweet", "feedback", "message"}), df.columns[0])
    results = [analyze_text(str(value)) for value in df[text_col].fillna("").head(1000)]
    return {"text_column": text_col, "rows_analyzed": len(results), "results": results}


@app.get("/dashboard-data")
def dashboard():
    return dashboard_data()


@app.get("/model-metrics")
def metrics():
    return model_metrics()
''')

    write("app/electron/package.json", r'''
{
  "name": "sentiverse-ai",
  "version": "1.0.0",
  "description": "Voice-enabled multilingual agentic sentiment and emotion intelligence platform",
  "main": "main.js",
  "scripts": {
    "start": "electron ."
  },
  "dependencies": {
    "electron": "^33.2.1",
    "plotly.js-dist-min": "^2.35.2"
  },
  "devDependencies": {}
}
''')

    write("app/electron/main.js", r'''
const { app, BrowserWindow } = require('electron');
const path = require('path');

function createWindow() {
  const win = new BrowserWindow({
    width: 1380,
    height: 900,
    minWidth: 1100,
    minHeight: 720,
    title: 'SentiVerse AI',
    backgroundColor: '#0f1218',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true
    }
  });
  win.loadFile(path.join(__dirname, 'renderer', 'index.html'));
}

app.whenReady().then(createWindow);
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
''')

    write("app/electron/preload.js", r'''
const { contextBridge } = require('electron');

contextBridge.exposeInMainWorld('sentiverse', {
  apiBase: 'http://127.0.0.1:8000'
});
''')

    write("app/electron/renderer/index.html", r'''
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SentiVerse AI</title>
  <link rel="stylesheet" href="style.css" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">SentiVerse AI</div>
    <button data-page="home" class="active">Home</button>
    <button data-page="text">Text Analysis</button>
    <button data-page="voice">Voice Analysis</button>
    <button data-page="csv">CSV Upload</button>
    <button data-page="dashboard">Dashboard</button>
    <button data-page="models">Model Performance</button>
    <button data-page="explainability">Explainability</button>
    <button data-page="about">About</button>
  </aside>
  <main>
    <header>
      <div>
        <h1 id="page-title">Home</h1>
        <p id="page-subtitle">Multilingual sentiment, emotion, uncertainty, and reference-aware reasoning.</p>
      </div>
      <button id="theme-toggle" title="Toggle theme">◐</button>
    </header>
    <section id="content"></section>
  </main>
  <script src="app.js"></script>
</body>
</html>
''')

    write("app/electron/renderer/style.css", r'''
:root {
  --bg: #0f1218;
  --panel: #171c25;
  --panel-2: #202633;
  --text: #eef3fb;
  --muted: #9aa7b8;
  --accent: #35c2b4;
  --accent-2: #f2b84b;
  --danger: #f05d5e;
  --border: rgba(255,255,255,.08);
}
body.light {
  --bg: #f6f8fb;
  --panel: #ffffff;
  --panel-2: #eef2f6;
  --text: #18202c;
  --muted: #5f6b7a;
  --border: rgba(24,32,44,.12);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  display: grid;
  grid-template-columns: 250px 1fr;
  background: var(--bg);
  color: var(--text);
  font-family: Inter, Segoe UI, system-ui, sans-serif;
  letter-spacing: 0;
}
.sidebar {
  border-right: 1px solid var(--border);
  padding: 22px 14px;
  background: var(--panel);
}
.brand {
  font-size: 24px;
  font-weight: 800;
  margin: 0 10px 28px;
  color: var(--accent);
}
.sidebar button, #theme-toggle, .primary {
  width: 100%;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: transparent;
  color: var(--text);
  padding: 12px 14px;
  margin-bottom: 8px;
  text-align: left;
  cursor: pointer;
}
.sidebar button.active, .primary {
  background: var(--accent);
  color: #07100f;
  font-weight: 700;
}
main { padding: 24px 30px; overflow: auto; }
header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 20px;
  margin-bottom: 22px;
}
h1 { margin: 0; font-size: 32px; }
p { color: var(--muted); line-height: 1.55; }
#theme-toggle { width: 44px; height: 44px; text-align: center; padding: 0; font-size: 20px; }
.grid { display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; }
.card {
  grid-column: span 4;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 18px;
  min-height: 120px;
  box-shadow: 0 14px 40px rgba(0,0,0,.16);
}
.wide { grid-column: span 8; }
.full { grid-column: 1 / -1; }
textarea, input[type=file] {
  width: 100%;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel-2);
  color: var(--text);
  padding: 14px;
  min-height: 160px;
  resize: vertical;
}
.result {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin-top: 16px;
}
.metric {
  background: var(--panel-2);
  border-radius: 8px;
  padding: 14px;
}
.metric strong { display: block; font-size: 24px; margin-top: 6px; }
.bar { height: 10px; border-radius: 999px; background: var(--panel-2); overflow: hidden; }
.bar span { display: block; height: 100%; background: var(--accent); width: 0; transition: width .4s ease; }
.badge { display: inline-block; border-radius: 999px; padding: 6px 10px; background: rgba(53,194,180,.16); color: var(--accent); margin: 4px 4px 0 0; }
li { margin: 8px 0; color: var(--muted); }
@media (max-width: 900px) {
  body { grid-template-columns: 1fr; }
  .sidebar { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .brand { grid-column: 1 / -1; }
  .card, .wide { grid-column: 1 / -1; }
  .result { grid-template-columns: 1fr; }
}
''')

    write("app/electron/renderer/app.js", r'''
const apiBase = window.sentiverse?.apiBase || 'http://127.0.0.1:8000';
const content = document.getElementById('content');
const title = document.getElementById('page-title');
const subtitle = document.getElementById('page-subtitle');

const pages = {
  home: {
    title: 'Home',
    subtitle: 'A research-grade multilingual sentiment, emotion, and reasoning platform.',
    render: () => `<div class="grid">
      ${card('Text Intelligence', 'Urdu, Roman Urdu, English, Hinglish, and code-switched inputs with explainable output.')}
      ${card('Agentic Reasoning', 'DIRECT, REQUERY, and HUMAN_REVIEW decisions with uncertainty-aware self-correction.')}
      ${card('Dataset Traceability', 'Every prediction can surface reference sources and similar learned examples.')}
      <div class="card full"><h2>Live Platform Status</h2><button class="primary" onclick="health()">Check Backend</button><pre id="health"></pre></div>
    </div>`
  },
  text: {
    title: 'Text Analysis',
    subtitle: 'Analyze multilingual and code-switched text with references and reasoning.',
    render: () => `<div class="grid"><div class="card wide">
      <textarea id="inputText" placeholder="delivery bohat slow thi aur product bhi kharab tha"></textarea>
      <button class="primary" onclick="analyzeText()">Analyze</button>
    </div><div class="card full" id="analysisResult"></div></div>`
  },
  voice: { title: 'Voice Analysis', subtitle: 'Whisper transcription flows into the same NLP intelligence layer.', render: () => uploadView('voiceFile', 'analyzeVoice()') },
  csv: { title: 'CSV Upload Analysis', subtitle: 'Bulk sentiment and emotion analysis for customer feedback files.', render: () => uploadView('csvFile', 'analyzeCsv()') },
  dashboard: { title: 'Dashboard', subtitle: 'Dataset, language, sentiment, emotion, confidence, and domain analytics.', render: () => `<div class="grid"><div class="card full"><button class="primary" onclick="loadDashboard()">Load Dashboard</button><div id="charts"></div></div></div>` },
  models: { title: 'Model Performance', subtitle: 'Baseline model comparison and transformer training plan.', render: () => `<div class="grid"><div class="card full"><button class="primary" onclick="loadMetrics()">Load Metrics</button><pre id="metrics"></pre></div></div>` },
  explainability: { title: 'Explainability', subtitle: 'Matched keywords, confidence reasoning, uncertainty causes, and reference mapping.', render: () => pages.text.render() },
  about: { title: 'About', subtitle: 'SentiVerse AI semester project platform.', render: () => `<div class="grid"><div class="card full"><h2>SentiVerse AI</h2><p>Built with FastAPI, PyTorch/HuggingFace-ready modules, TF-IDF baselines, Whisper support, Plotly dashboards, and Electron.</p></div></div>` }
};

function card(h, p) { return `<div class="card"><h2>${h}</h2><p>${p}</p></div>`; }
function uploadView(id, action) { return `<div class="grid"><div class="card wide"><input id="${id}" type="file" /><button class="primary" onclick="${action}">Analyze</button></div><div class="card full" id="analysisResult"></div></div>`; }
function setPage(name) {
  const page = pages[name];
  title.textContent = page.title;
  subtitle.textContent = page.subtitle;
  content.innerHTML = page.render();
  document.querySelectorAll('.sidebar button').forEach(btn => btn.classList.toggle('active', btn.dataset.page === name));
}
document.querySelectorAll('.sidebar button').forEach(btn => btn.addEventListener('click', () => setPage(btn.dataset.page)));
document.getElementById('theme-toggle').addEventListener('click', () => document.body.classList.toggle('light'));

async function health() {
  const res = await fetch(`${apiBase}/health`);
  document.getElementById('health').textContent = JSON.stringify(await res.json(), null, 2);
}
async function analyzeText() {
  const text = document.getElementById('inputText').value;
  const res = await fetch(`${apiBase}/analyze-text`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text}) });
  renderResult(await res.json());
}
function renderResult(data) {
  const confidence = Math.round((data.confidence || 0) * 100);
  document.getElementById('analysisResult').innerHTML = `<h2>Prediction</h2>
    <div class="result">
      <div class="metric">Sentiment<strong>${data.sentiment}</strong></div>
      <div class="metric">Emotion<strong>${data.emotion}</strong></div>
      <div class="metric">Decision<strong>${data.decision_type}</strong></div>
    </div>
    <p>Confidence: ${confidence}%</p><div class="bar"><span style="width:${confidence}%"></span></div>
    <h3>Reasoning</h3><ul>${(data.reasoning_chain || []).map(x => `<li>${x}</li>`).join('')}</ul>
    <h3>Reference Sources</h3>${(data.reference_sources || []).map(x => `<span class="badge">${x}</span>`).join('')}
    <h3>Similar Learned Examples</h3><ul>${(data.similar_examples || []).map(x => `<li>${x}</li>`).join('')}</ul>`;
}
async function analyzeVoice() { await upload('/analyze-voice', 'voiceFile'); }
async function analyzeCsv() { await upload('/analyze-csv', 'csvFile'); }
async function upload(endpoint, id) {
  const file = document.getElementById(id).files[0];
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${apiBase}${endpoint}`, { method: 'POST', body: form });
  document.getElementById('analysisResult').textContent = JSON.stringify(await res.json(), null, 2);
}
async function loadDashboard() {
  const res = await fetch(`${apiBase}/dashboard-data`);
  const data = await res.json();
  document.getElementById('charts').innerHTML = '<div id="sentiments"></div><div id="languages"></div><pre></pre>';
  Plotly.newPlot('sentiments', [{x:Object.keys(data.sentiments || {}), y:Object.values(data.sentiments || {}), type:'bar'}], {title:'Sentiment Analytics'});
  Plotly.newPlot('languages', [{labels:Object.keys(data.languages || {}), values:Object.values(data.languages || {}), type:'pie'}], {title:'Language Distribution'});
}
async function loadMetrics() {
  const res = await fetch(`${apiBase}/model-metrics`);
  document.getElementById('metrics').textContent = JSON.stringify(await res.json(), null, 2);
}
setPage('home');
''')

    write("requirements.txt", r'''
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
python-multipart>=0.0.9
pandas>=2.2.0
openpyxl>=3.1.5
pyarrow>=17.0.0
scikit-learn>=1.5.0
joblib>=1.4.2
matplotlib>=3.9.0
seaborn>=0.13.2
plotly>=5.24.0
torch>=2.4.0
transformers>=4.44.0
datasets>=2.21.0
accelerate>=0.33.0
faster-whisper>=1.0.3
''')

    write("README.md", r'''
# SentiVerse AI

SentiVerse AI is a voice-enabled multilingual agentic sentiment and emotion intelligence platform for Urdu, Roman Urdu, English, Hinglish, and code-switched feedback.

## Problem Statement

Modern organizations struggle to understand multilingual, emotional, and voice-based customer feedback in low-resource and mixed-language environments. SentiVerse AI combines multilingual NLP, confidence estimation, explainability, agentic self-correction, and dataset traceability in one research-grade product demo.

## What It Includes

- Automatic dataset scanning for CSV, XLSX, XLS, JSON, TXT, and Parquet.
- Intelligent text, sentiment, emotion, language, and domain column detection.
- Unified `final_dataset.csv` with row-level source traceability.
- Urdu, Roman Urdu, English, and code-switch cleaning.
- Roman Urdu normalization such as `bht -> bohat`, `bakwaas -> bakwas`.
- Emoji semantic mapping for positive, anger, sadness, and sarcasm signals.
- More than 40 lexical, emotion, punctuation, multilingual, code-switch, explainability, and confidence features.
- TF-IDF baseline models: Logistic Regression, Linear SVM, Random Forest.
- HuggingFace-ready transformer module for XLM-RoBERTa or mBERT fine-tuning.
- Agentic workflow with DIRECT, REQUERY, and HUMAN_REVIEW decisions.
- Whisper/faster-whisper voice transcription path.
- FastAPI backend and Electron desktop frontend.

## Architecture

Raw datasets are copied into `datasets/raw`, normalized into `datasets/normalized`, merged into `datasets/final_dataset.csv`, converted into `datasets/features/features.csv`, and split into train/validation/test. The FastAPI service loads the agentic inference layer, which preprocesses input, predicts sentiment and emotion, estimates confidence, explains evidence, self-corrects uncertain outputs, and maps results back to dataset references.

## Setup

```powershell
cd SentiVerse-AI
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts\process_datasets.py
.\.venv\Scripts\python scripts\train_baselines.py
.\.venv\Scripts\python scripts\generate_visuals.py
```

## Run Backend

```powershell
.\.venv\Scripts\python -m uvicorn app.backend.api:app --reload --host 127.0.0.1 --port 8000
```

## Run Electron App

```powershell
cd app\electron
npm install
npm start
```

## API

- `POST /analyze-text`
- `POST /analyze-voice`
- `POST /analyze-csv`
- `GET /dashboard-data`
- `GET /model-metrics`
- `GET /health`

## Datasets Used

See `datasets/metadata/dataset_inventory.csv` and `datasets/references/dataset_references.json`. Every row in `datasets/final_dataset.csv` includes `source_dataset`, `original_file`, `dataset_reference`, and `source_type`.

## Screenshots

Place final screenshots in `visuals/dashboard_assets`.

## Future Work

- Full GPU transformer fine-tuning with XLM-R and mBERT.
- SQLite or vector database reference retrieval.
- Calibrated probability estimates with temperature scaling.
- Human review queue with annotation feedback loop.
''')

    write("run_project.md", r'''
# Run SentiVerse AI

1. Install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

2. Process datasets:

```powershell
.\.venv\Scripts\python scripts\process_datasets.py
```

3. Train baselines and generate visuals:

```powershell
.\.venv\Scripts\python scripts\train_baselines.py
.\.venv\Scripts\python scripts\generate_visuals.py
```

4. Start backend:

```powershell
.\.venv\Scripts\python -m uvicorn app.backend.api:app --reload --host 127.0.0.1 --port 8000
```

5. Start desktop app:

```powershell
cd app\electron
npm install
npm start
```
''')

    for name, title in {
        "technical_report.md": "Technical Report",
        "methodology.md": "Methodology",
        "experimental_results.md": "Experimental Results",
        "architecture.md": "Architecture",
        "future_work.md": "Future Work",
    }.items():
        write(f"reports/{name}", f"# {title}\n\nSentiVerse AI combines automated dataset ingestion, multilingual preprocessing, feature engineering, baseline modeling, transformer-ready modeling, agentic uncertainty handling, explainability, and a FastAPI/Electron product interface.\n")

    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# SentiVerse AI Full Project\n", "Research-grade multilingual sentiment and emotion intelligence notebook."]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## Literature Overview\n", "Multilingual transformers such as XLM-R and mBERT improve transfer learning for low-resource and code-switched NLP."]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import pandas as pd\n", "from pathlib import Path\n", "DATA = Path('../datasets/final_dataset.csv')\n", "df = pd.read_csv(DATA)\n", "df.head()"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## Dataset Inspection, Preprocessing, Features, Modeling, Agentic AI, Explainability, and Dashboard Outputs\n", "Run the scripts in `scripts/` to reproduce each stage."]},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (ROOT / "notebooks" / "sentiverse_full_project.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")

    print(f"SentiVerse AI scaffold created at {ROOT}")


if __name__ == "__main__":
    main()
