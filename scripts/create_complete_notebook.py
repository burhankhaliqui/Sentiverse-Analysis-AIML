from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "sentiverse_complete_project.ipynb"


cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip().splitlines(True)})


md(
    """
# SentiVerse AI: State-of-the-Art Voice-Enabled Multilingual Agentic Sentiment & Emotion Intelligence Platform

**Complete end-to-end notebook for teacher submission**

This notebook contains the full SentiVerse AI workflow: title page, abstract, problem statement, objectives, SOTA motivation, technologies, dataset loading, cleaning, Urdu/Nastaliq normalization, Roman Urdu normalization, emoji handling, language/script/code-switch detection, feature engineering, EDA charts, clean labeled dataset creation, train/validation/test split, baseline models, boosting, MLP, pretrained transformer inference, XLM-RoBERTa fine-tuning code, agentic AI reasoning, explainability, Whisper voice analysis, CSV bulk analysis, dashboard-style charts, testing, error analysis, limitations, future work, conclusion, reports, and export zip.

The notebook is designed for local Jupyter and Google Colab. It runs quickly by default:

```python
USE_SMALL_SAMPLE = True
RUN_TRANSFORMER_TRAINING = False
```

Set these to larger/full modes when you have more time or GPU.
"""
)

md(
    """
## Abstract

SentiVerse AI is a multilingual sentiment and emotion intelligence platform for Urdu/Nastaliq, Roman Urdu, English, and code-switched text. It combines multilingual cleaning, Urdu Unicode normalization, Roman Urdu normalization, emoji handling, engineered NLP features, classical machine learning, neural models, pretrained transformers, voice transcription, agentic reasoning, and explainable AI.

The system accepts text, CSV, and audio input. It returns sentiment, emotion, confidence, model used, decision type, reasoning chain, matched evidence, dataset references, and similar examples.
"""
)

md(
    """
## Problem Statement

Online feedback in Pakistan and multilingual communities is often noisy and mixed: Urdu script, Roman Urdu, English, emojis, informal spellings, and code-switching appear together. Standard sentiment models struggle with this kind of data. The goal is to build a robust, explainable, voice-enabled sentiment and emotion intelligence system for these multilingual inputs.

## Objectives

1. Build a clean sentiment dataset from existing project files.
2. Remove unknown/invalid sentiment labels for model training.
3. Normalize Urdu/Nastaliq and Roman Urdu text.
4. Engineer lexical, Urdu, Roman Urdu, code-switching, emotion, emoji, punctuation, negation, confidence, and explainability features.
5. Train and compare Logistic Regression, Linear SVM, Naive Bayes, Random Forest, Gradient Boosting, and MLP.
6. Add pretrained transformer inference and XLM-RoBERTa fine-tuning code.
7. Add Agentic AI reasoning with uncertainty and self-review.
8. Add Whisper voice analysis and CSV bulk analysis.
9. Generate visualizations, reports, and exportable outputs.

## Why This Project Is SOTA-Oriented

- Handles Urdu/Nastaliq, Roman Urdu, English, and code-switched text.
- Includes Urdu and Roman Urdu normalization.
- Uses TF-IDF plus engineered linguistic features.
- Includes transformer inference and fine-tuning code.
- Adds agentic decision types: `DIRECT`, `REQUERY`, `HUMAN_REVIEW`.
- Provides explainability, confidence, uncertainty, source references, and similar examples.
- Supports voice/audio analysis using Whisper.
"""
)

md(
    """
## Technologies Used

- Python, Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Joblib
- Hugging Face Transformers
- XLM-RoBERTa, multilingual BERT, Cardiff XLM-R sentiment
- Whisper / faster-whisper
- FastAPI and Electron in the full application
"""
)

code(
    r'''
# ============================================================
# 1. Setup
# ============================================================

import os, re, json, html, math, zipfile, warnings, sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import joblib

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

USE_SMALL_SAMPLE = True
RUN_TRANSFORMER_TRAINING = False
RANDOM_STATE = 42

CWD = Path.cwd()
if (CWD / "datasets").exists() and (CWD / "src").exists():
    PROJECT_ROOT = CWD
elif (CWD.parent / "datasets").exists() and (CWD.parent / "src").exists():
    PROJECT_ROOT = CWD.parent
else:
    PROJECT_ROOT = CWD

DATASETS_DIR = PROJECT_ROOT / "datasets"
FEATURES_DIR = DATASETS_DIR / "features"
SPLITS_DIR = DATASETS_DIR / "splits"
METADATA_DIR = DATASETS_DIR / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOK_MODELS_DIR = MODELS_DIR / "notebook"

for d in [DATASETS_DIR, FEATURES_DIR, SPLITS_DIR, METADATA_DIR, MODELS_DIR, VISUALS_DIR, REPORTS_DIR, NOTEBOOK_MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("Project root:", PROJECT_ROOT)
print("USE_SMALL_SAMPLE:", USE_SMALL_SAMPLE)
print("RUN_TRANSFORMER_TRAINING:", RUN_TRANSFORMER_TRAINING)
'''
)

md(
    """
## Dataset Description and Loading

The notebook loads the existing project datasets if available. The preferred files are:

- `datasets/final_dataset.csv`
- `datasets/final_labeled_dataset.csv`
- `datasets/final_sota_clean_dataset.csv`
- `datasets/features/labeled_features.csv`
- `datasets/features/sota_clean_features.csv`

If `final_labeled_dataset.csv` is missing, the notebook creates it by filtering `final_dataset.csv` and keeping only `positive`, `negative`, and `neutral`.
"""
)

code(
    r'''
# ============================================================
# 2. Dataset Loading
# ============================================================

final_dataset_path = DATASETS_DIR / "final_dataset.csv"
final_labeled_path = DATASETS_DIR / "final_labeled_dataset.csv"
sota_clean_path = DATASETS_DIR / "final_sota_clean_dataset.csv"

if final_dataset_path.exists():
    df_full = pd.read_csv(final_dataset_path)
    print("Loaded final_dataset.csv:", df_full.shape)
elif sota_clean_path.exists():
    df_full = pd.read_csv(sota_clean_path)
    print("final_dataset.csv missing; loaded final_sota_clean_dataset.csv:", df_full.shape)
else:
    raise FileNotFoundError("Please provide datasets/final_dataset.csv or datasets/final_sota_clean_dataset.csv")

display(df_full.head())
print("Columns:", list(df_full.columns))
'''
)

md(
    """
## Dataset Cleaning

Cleaning includes null removal, duplicate removal, URL replacement, mention replacement, HTML removal, Urdu Unicode preservation, punctuation preservation (`! ? ؟ ۔`), emoji mapping, repeated-character normalization, and corrupted-text filtering.
"""
)

code(
    r'''
# ============================================================
# 3. Cleaning and Normalization
# ============================================================

PRESERVED_PUNCTUATION = r"!?؟۔.,،؛:;'\-"
URDU_BLOCKS = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"

EMOJI_MAP = {
    "😊": " positive_emoji ", "😍": " positive_emoji ", "❤": " positive_emoji ", "❤️": " positive_emoji ", "👍": " positive_emoji ",
    "😡": " anger_emoji ", "😠": " anger_emoji ", "🤬": " anger_emoji ",
    "😭": " sadness_emoji ", "😢": " sadness_emoji ", "😞": " sadness_emoji ",
    "😂": " sarcasm_emoji ", "🤣": " sarcasm_emoji ", "🙄": " sarcasm_emoji ",
    "ðŸ˜Š": " positive_emoji ", "ðŸ˜": " positive_emoji ", "â¤": " positive_emoji ", "ðŸ‘": " positive_emoji ",
    "ðŸ˜¡": " anger_emoji ", "ðŸ˜ ": " anger_emoji ", "ðŸ¤¬": " anger_emoji ",
    "ðŸ˜­": " sadness_emoji ", "ðŸ˜¢": " sadness_emoji ", "ðŸ˜ž": " sadness_emoji ",
    "ðŸ˜‚": " sarcasm_emoji ", "ðŸ¤£": " sarcasm_emoji ", "ðŸ™„": " sarcasm_emoji ",
}

def collapse_spaces(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()

def replace_emojis(text):
    text = str(text or "")
    for emoji, token in EMOJI_MAP.items():
        text = text.replace(emoji, token)
    return text

def normalize_repeated_chars(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text or ""))

def clean_text(text):
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL_TOKEN ", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", " USER_TOKEN ", text)
    text = replace_emojis(text)
    text = re.sub(fr"[^\w\s{URDU_BLOCKS}{PRESERVED_PUNCTUATION}]", " ", text)
    text = normalize_repeated_chars(text)
    return collapse_spaces(text)

def is_corrupted(text):
    if not text or len(str(text).strip()) < 2:
        return True
    visible = re.sub(r"\s+", "", str(text))
    controls = sum(1 for ch in visible if ord(ch) < 32)
    replacement = visible.count("\ufffd")
    return (controls + replacement) / max(len(visible), 1) > 0.2

URDU_VARIANTS = {"ي": "ی", "ى": "ی", "ئ": "ی", "ك": "ک", "ة": "ہ", "ۀ": "ہ", "ۂ": "ہ", "ؤ": "و"}
ROMAN_URDU_NORMALIZATION = {
    r"\bach+a+\b": "acha", r"\bach+i+\b": "acha",
    r"\bbo+h+a*t+\b": "bohat", r"\bbo+h+t+\b": "bohat", r"\bbht+\b": "bohat",
    r"\bkh+r+a*b+\b": "kharab", r"\bkhraab\b": "kharab",
    r"\bn+h+i+\b": "nahi", r"\bni+\b": "nahi", r"\bnai+\b": "nahi",
    r"\bz+a*b+a*r+d+a*s+t+\b": "zabardast", r"\bzbrdst\b": "zabardast",
    r"\bbakw+a+s+\b": "bakwas",
}

import unicodedata
def normalize_urdu_unicode(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    for old, new in URDU_VARIANTS.items():
        text = text.replace(old, new)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    return text

def normalize_roman_urdu(text):
    text = str(text or "").lower()
    text = normalize_repeated_chars(text)
    for pattern, replacement in ROMAN_URDU_NORMALIZATION.items():
        text = re.sub(pattern, replacement, text)
    return text

def normalize_text(text):
    text = normalize_urdu_unicode(text)
    latinish = re.sub(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", " ", text)
    if re.search(r"[A-Za-z]", latinish):
        text = normalize_roman_urdu(text)
    return collapse_spaces(text)

examples = ["bohaaat achii product 😊", "khrab service nhi chahiye", "كيا يہ اچھا ہے؟"]
for x in examples:
    print(x, "=>", normalize_text(clean_text(x)))
'''
)

md(
    """
## Language, Script, and Code-Switch Detection

The notebook detects `urdu`, `roman_urdu`, `english`, `urdu_english_code_switched`, `roman_urdu_english_code_switched`, and `unknown`. Script labels are `urdu`, `latin`, `mixed`, and `unknown`.
"""
)

code(
    r'''
# ============================================================
# 4. Language / Script / Code-Switch Detection
# ============================================================

URDU_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
ROMAN_URDU_WORDS = {"acha","bohat","kharab","zabardast","bakwas","nahi","hai","tha","thi","mujhe","pasand","aya","delivery","slow"}
ENGLISH_MARKERS = {"the","is","are","very","good","bad","not","and","but","with","product","service","staff","price"}

def detect_script(text):
    has_urdu = bool(URDU_RE.search(str(text or "")))
    has_latin = bool(LATIN_RE.search(str(text or "")))
    if has_urdu and has_latin: return "mixed"
    if has_urdu: return "urdu"
    if has_latin: return "latin"
    return "unknown"

def detect_language(text):
    words = set(re.findall(r"[A-Za-z]+", str(text or "").lower()))
    script = detect_script(text)
    if script == "urdu": return "urdu"
    if script == "mixed": return "urdu_english_code_switched"
    roman_hits = len(words & ROMAN_URDU_WORDS)
    english_hits = len(words & ENGLISH_MARKERS)
    if roman_hits and english_hits: return "roman_urdu_english_code_switched"
    if roman_hits: return "roman_urdu"
    if english_hits: return "english"
    return "unknown"

def is_code_switched(text):
    return "code_switched" in detect_language(text) or detect_script(text) == "mixed"

for x in ["یہ سروس خراب تھی", "delivery bohat slow thi", "service was good but staff rude tha"]:
    n = normalize_text(clean_text(x))
    print(n, detect_language(n), detect_script(n), is_code_switched(n))
'''
)

md(
    """
## Clean Labeled Dataset Creation

Only `positive`, `negative`, and `neutral` sentiment rows are used for model training. Unknown, null, empty, and invalid sentiment rows are removed. Messy emotion labels such as `joy , joy`, `joy', 'joy`, and `happy` are normalized into the clean taxonomy:

`joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `frustration`, `neutral`, `unknown`.
"""
)

code(
    r'''
# ============================================================
# 5. Create / Load Clean Labeled Dataset
# ============================================================

ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}
EMOTION_TAXONOMY = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "frustration", "neutral", "unknown"]
EMOTION_ALIASES = {"happy":"joy","happiness":"joy","joy":"joy","love":"joy","sad":"sadness","sadness":"sadness","angry":"anger","anger":"anger","fear":"fear","surprice":"surprise","surprise":"surprise","disgust":"disgust","frustrated":"frustration","frustration":"frustration","neutral":"neutral","unknown":"unknown"}

def normalize_sentiment_label(v):
    t = str(v or "").strip().lower()
    return t if t in ALLOWED_SENTIMENTS else "invalid"

def normalize_emotion_label(v):
    t = str(v or "").strip().lower()
    if not t or t in {"nan","none","null"}:
        return "unknown"
    for token in re.findall(r"[a-z]+", t):
        if EMOTION_ALIASES.get(token) in EMOTION_TAXONOMY:
            return EMOTION_ALIASES[token]
    return "unknown"

original_rows = len(df_full)
if final_labeled_path.exists():
    df_labeled = pd.read_csv(final_labeled_path)
    print("Loaded existing final_labeled_dataset.csv")
else:
    df_labeled = df_full.copy()
    df_labeled["sentiment"] = df_labeled["sentiment"].apply(normalize_sentiment_label)
    df_labeled = df_labeled[df_labeled["sentiment"].isin(ALLOWED_SENTIMENTS)].copy()
    df_labeled["emotion"] = df_labeled.get("emotion", "unknown")
    df_labeled["emotion"] = df_labeled["emotion"].apply(normalize_emotion_label)
    df_labeled.to_csv(final_labeled_path, index=False, encoding="utf-8-sig")
    print("Created", final_labeled_path)

removed_unknown_rows = original_rows - len(df_labeled)
print("Original rows:", original_rows)
print("Removed unknown rows:", removed_unknown_rows)
print("Final labeled rows:", len(df_labeled))
print(df_labeled["sentiment"].value_counts())
'''
)

md(
    """
## Feature Engineering

The feature pipeline generates approximately 51-55 features in the following groups:

- lexical features
- Urdu script features
- Roman Urdu features
- code-switching features
- sentiment lexicon features
- emotion intensity features
- emoji features
- punctuation features
- negation/intensifier features
- confidence/explainability features

Important features include `matched_urdu_positive_count`, `matched_urdu_negative_count`, `urdu_sentiment_score`, `roman_positive_count`, `roman_negative_count`, `code_switch_ratio`, `sentiment_polarity_score`, `confidence_signal_strength`, `uncertainty_score`, and `needs_transformer_flag`.
"""
)

code(
    r'''
# ============================================================
# 6. Feature Engineering
# ============================================================

URDU_POSITIVE = {"اچھا","اچھی","بہترین","مزیدار","پسند","خوش","زبردست","کمال","اعلی"}
URDU_NEGATIVE = {"خراب","برا","بری","مایوس","نفرت","سست","بدترین","مسئلہ","بیکار"}
ROMAN_POSITIVE = {"acha","zabardast","best","good","pasand","mazedar","excellent","love","sahi","theek"}
ROMAN_NEGATIVE = {"kharab","bakwas","bekar","bad","slow","rude","mehnga","masla","hate","worst"}
NEGATIONS = {"nahi","not","no","never","نہیں","نہ"}
INTENSIFIERS = {"bohat","very","really","بہت","انتہائی"}
UNCERTAINTY = {"maybe","shayad","perhaps","confused","unclear","شاید"}

NUMERIC_FEATURES = ["word_count","avg_word_length","lexical_diversity","negation_count","intensifier_count","complaint_keyword_count","appreciation_keyword_count","uncertainty_indicator_count","sarcasm_indicator_count","punctuation_intensity","repeated_character_score","anger_intensity","sadness_intensity","joy_intensity","emotion_intensity","frustration_score","urdu_token_count","urdu_token_ratio","code_switch_ratio","matched_urdu_positive_count","matched_urdu_negative_count","urdu_sentiment_score","roman_positive_count","roman_negative_count","sentiment_polarity_score","confidence_signal_strength","uncertainty_score"]

def tokens(text):
    return re.findall(r"[A-Za-z\u0600-\u06FF]+", str(text or "").lower())

def count_matches(tok, lex):
    return sum(1 for t in tok if t in lex)

def build_features_for_text(text):
    text = str(text or "")
    tok = tokens(text)
    wc = len(tok)
    latin = len(re.findall(r"[A-Za-z]+", text))
    urdu = len(re.findall(r"[\u0600-\u06FF]+", text))
    rp, rn = count_matches(tok, ROMAN_POSITIVE), count_matches(tok, ROMAN_NEGATIVE)
    up, un = count_matches(tok, URDU_POSITIVE), count_matches(tok, URDU_NEGATIVE)
    neg = count_matches(tok, NEGATIONS)
    unc = count_matches(tok, UNCERTAINTY)
    pe, ae, se, sce = text.count("positive_emoji"), text.count("anger_emoji"), text.count("sadness_emoji"), text.count("sarcasm_emoji")
    polarity = rp + up + pe - rn - un - ae - se
    if neg and polarity != 0:
        polarity = -polarity
    anger = ae + int("rude" in tok or "hate" in tok)
    sadness = se + int("مایوس" in tok or "sad" in tok)
    joy = pe + rp + up
    fear = int("fear" in tok or "ڈر" in tok)
    frustration = int("slow" in tok or "late" in tok or "delay" in tok or "مایوس" in tok)
    f = {
        "char_count": len(text), "word_count": wc, "unique_word_count": len(set(tok)), "avg_word_length": np.mean([len(t) for t in tok]) if tok else 0, "lexical_diversity": len(set(tok))/max(wc,1),
        "negation_count": neg, "intensifier_count": count_matches(tok, INTENSIFIERS), "complaint_keyword_count": rn+un, "appreciation_keyword_count": rp+up, "uncertainty_indicator_count": unc, "sarcasm_indicator_count": sce,
        "exclamation_count": text.count("!"), "question_count": text.count("?")+text.count("؟"), "punctuation_intensity": len(re.findall(r"[!?؟۔.,]", text)), "question_density": (text.count("?")+text.count("؟"))/max(wc,1), "repeated_character_score": len(re.findall(r"([A-Za-z])\1", text)),
        "matched_urdu_positive_count": up, "matched_urdu_negative_count": un, "urdu_sentiment_score": up-un, "roman_positive_count": rp, "roman_negative_count": rn, "negation_adjusted_sentiment_score": polarity, "uncertainty_score": unc,
        "anger_intensity": anger, "sadness_intensity": sadness, "joy_intensity": joy, "fear_intensity": fear, "emotion_intensity": max(anger,sadness,joy,fear,frustration), "frustration_score": frustration,
        "latin_token_count": latin, "urdu_token_count": urdu, "urdu_token_ratio": urdu/max(latin+urdu,1), "code_switch_ratio": 1.0 if latin and urdu else 0.0, "has_urdu_script": int(urdu>0), "has_latin_script": int(latin>0), "code_switch_flag_feature": int(latin and urdu), "mixed_sentiment_flag": int((rp+up)>0 and (rn+un)>0),
        "matched_positive_count": rp+up, "matched_negative_count": rn+un, "matched_negation_count": neg, "matched_uncertainty_count": unc, "has_reasonable_signal": int(abs(polarity)>0 or unc>0),
        "positive_emoji_count": pe, "anger_emoji_count": ae, "sadness_emoji_count": se, "sarcasm_emoji_count": sce, "sentiment_polarity_score": polarity, "confidence_signal_strength": abs(polarity)+max(anger,sadness,joy,fear,frustration)+up+un, "reference_signal_score": rp+rn+up+un+unc, "lexicon_margin": abs((rp+up)-(rn+un)), "needs_transformer_flag": int((latin and urdu) or unc>0)
    }
    return f

def build_feature_frame(df, text_col="normalized_text"):
    return pd.DataFrame([build_features_for_text(x) for x in df[text_col].fillna("")])

if "normalized_text" not in df_labeled.columns:
    base_text_col = "text" if "text" in df_labeled.columns else df_labeled.columns[0]
    df_labeled["cleaned_text"] = df_labeled[base_text_col].apply(clean_text)
    df_labeled["normalized_text"] = df_labeled["cleaned_text"].apply(normalize_text)

df_labeled["language"] = df_labeled["normalized_text"].fillna("").apply(detect_language)
df_labeled["script"] = df_labeled["normalized_text"].fillna("").apply(detect_script)
df_labeled["code_switch_flag"] = df_labeled["normalized_text"].fillna("").apply(is_code_switched)

sota_path = DATASETS_DIR / "final_sota_clean_dataset.csv"
sota_feat_path = FEATURES_DIR / "sota_clean_features.csv"
if sota_path.exists() and sota_feat_path.exists():
    df_model = pd.read_csv(sota_path)
    features_df = pd.read_csv(sota_feat_path)
    print("Loaded SOTA clean dataset/features:", df_model.shape, features_df.shape)
else:
    df_model = df_labeled.copy()
    features_only = build_feature_frame(df_model)
    features_df = pd.concat([df_model[["id","sentiment","emotion","source_dataset"]].reset_index(drop=True), features_only], axis=1)
    features_df.to_csv(FEATURES_DIR / "labeled_features.csv", index=False, encoding="utf-8-sig")
    print("Built labeled_features.csv:", features_df.shape)

display(features_df.head())
print("Feature columns:", len(features_df.columns))
'''
)

md(
    """
## EDA Visualizations

The notebook generates charts for sentiment distribution, emotion distribution, language distribution, script distribution, dataset source distribution, word count distribution, and split distribution. Charts are saved in `visuals/notebook_eda/`.
"""
)

code(
    r'''
# ============================================================
# 7. EDA Visualizations
# ============================================================

eda_dir = VISUALS_DIR / "notebook_eda"
eda_dir.mkdir(parents=True, exist_ok=True)

def save_countplot(series, title, filename, top=15):
    plt.figure(figsize=(9,4))
    data = series.value_counts().head(top)
    sns.barplot(x=data.index.astype(str), y=data.values)
    plt.xticks(rotation=35, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(eda_dir / filename, dpi=160)
    plt.show()

save_countplot(df_model["sentiment"], "Sentiment Distribution", "sentiment_distribution.png")
save_countplot(df_model.get("emotion", pd.Series(["unknown"])), "Emotion Distribution", "emotion_distribution.png")
save_countplot(df_model["language"], "Language Distribution", "language_distribution.png")
save_countplot(df_model["script"], "Script Distribution", "script_distribution.png")
if "source_dataset" in df_model.columns:
    save_countplot(df_model["source_dataset"], "Dataset Source Distribution", "source_distribution.png")

plt.figure(figsize=(8,4))
word_counts = df_model["normalized_text"].fillna("").astype(str).str.split().str.len()
sns.histplot(word_counts.clip(upper=80), bins=40)
plt.title("Word Count Distribution")
plt.tight_layout()
plt.savefig(eda_dir / "word_count_distribution.png", dpi=160)
plt.show()
'''
)

md(
    """
## Train/Validation/Test Split

The notebook uses stratified 70/15/15 splitting. In fast mode it samples a balanced subset so the notebook can run on CPU in class or Colab without waiting too long.
"""
)

code(
    r'''
# ============================================================
# 8. Split Dataset
# ============================================================

work = df_model[df_model["sentiment"].isin(ALLOWED_SENTIMENTS)].copy()
if USE_SMALL_SAMPLE and len(work) > 18000:
    work = pd.concat([g.sample(n=min(len(g), 6000), random_state=RANDOM_STATE) for _, g in work.groupby("sentiment")]).sample(frac=1, random_state=RANDOM_STATE)
    print("Using small balanced sample:", work.shape)

if "id" in work.columns and "id" in features_df.columns:
    drop_cols = [c for c in ["sentiment","emotion","source_dataset"] if c in features_df.columns]
    model_df = work.merge(features_df.drop(columns=drop_cols), on="id", how="left")
else:
    model_df = pd.concat([work.reset_index(drop=True), build_feature_frame(work).reset_index(drop=True)], axis=1)

for c in NUMERIC_FEATURES:
    if c not in model_df.columns:
        model_df[c] = 0
model_df[NUMERIC_FEATURES] = model_df[NUMERIC_FEATURES].fillna(0)

train_df, temp_df = train_test_split(model_df, test_size=0.30, stratify=model_df["sentiment"], random_state=RANDOM_STATE)
valid_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["sentiment"], random_state=RANDOM_STATE)

train_df.to_csv(SPLITS_DIR / "train_notebook.csv", index=False, encoding="utf-8-sig")
valid_df.to_csv(SPLITS_DIR / "validation_notebook.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(SPLITS_DIR / "test_notebook.csv", index=False, encoding="utf-8-sig")

print("Train:", train_df.shape, train_df["sentiment"].value_counts().to_dict())
print("Validation:", valid_df.shape, valid_df["sentiment"].value_counts().to_dict())
print("Test:", test_df.shape, test_df["sentiment"].value_counts().to_dict())

plt.figure(figsize=(6,4))
sns.barplot(x=["train","validation","test"], y=[len(train_df), len(valid_df), len(test_df)])
plt.title("Train/Validation/Test Split")
plt.tight_layout()
plt.savefig(eda_dir / "split_distribution.png", dpi=160)
plt.show()
'''
)

md(
    """
## Model Training: TF-IDF + Engineered Features

Models trained and evaluated:

1. Logistic Regression Hybrid
2. Linear SVM Hybrid
3. Naive Bayes Hybrid
4. Random Forest Hybrid
5. Gradient Boosting / XGBoost-style boosting
6. MLP Neural Network

Every model reports accuracy, precision, recall, macro F1, weighted F1, classification report, and confusion matrix.
"""
)

code(
    r'''
# ============================================================
# 9. Model Training
# ============================================================

class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns, non_negative=False):
        self.columns = columns
        self.non_negative = non_negative
    def fit(self, X, y=None): return self
    def transform(self, X):
        vals = X[[c for c in self.columns if c in X.columns]].fillna(0).astype(float).to_numpy()
        if self.non_negative and vals.size:
            vals = vals - vals.min(axis=0, keepdims=True)
        return sparse.csr_matrix(vals)

def text_col(X):
    return X["normalized_text"].fillna("").astype(str)

def hybrid(estimator, max_features=25000, non_negative=False):
    return Pipeline([
        ("features", FeatureUnion([
            ("tfidf", Pipeline([("select", FunctionTransformer(text_col, validate=False)), ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=max_features, sublinear_tf=True))])),
            ("numeric", Pipeline([("select", FeatureSelector(NUMERIC_FEATURES, non_negative=non_negative)), ("scale", MaxAbsScaler())])),
        ])),
        ("clf", estimator),
    ])

def evaluate(name, model, train_data, test_data):
    model.fit(train_data, train_data["sentiment"])
    pred = model.predict(test_data)
    p, r, f1, _ = precision_recall_fscore_support(test_data["sentiment"], pred, average="macro", zero_division=0)
    metrics = {
        "model": name,
        "accuracy": accuracy_score(test_data["sentiment"], pred),
        "precision_macro": p,
        "recall_macro": r,
        "macro_f1": f1,
        "weighted_f1": f1_score(test_data["sentiment"], pred, average="weighted"),
        "report": classification_report(test_data["sentiment"], pred, zero_division=0),
        "confusion_matrix": confusion_matrix(test_data["sentiment"], pred, labels=["negative","neutral","positive"]).tolist(),
    }
    joblib.dump(model, NOTEBOOK_MODELS_DIR / f"{name}.joblib")
    return metrics, pred

specs = {
    "logistic_regression_hybrid": hybrid(LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0), 30000),
    "linear_svm_hybrid": hybrid(LinearSVC(class_weight="balanced", C=0.8), 30000),
    "naive_bayes_hybrid": hybrid(MultinomialNB(alpha=0.35), 25000, non_negative=True),
    "random_forest_hybrid": hybrid(RandomForestClassifier(n_estimators=80, max_depth=28, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced_subsample"), 8000),
}

all_metrics, predictions = [], {}
for name, model in specs.items():
    print("Training", name)
    m, pred = evaluate(name, model, train_df, test_df)
    all_metrics.append(m); predictions[name] = pred
    print(name, round(m["accuracy"],4), round(m["macro_f1"],4))

print("Training gradient_boosting_engineered_features")
gb = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.07, random_state=RANDOM_STATE)
gb.fit(train_df[NUMERIC_FEATURES].fillna(0), train_df["sentiment"])
gb_pred = gb.predict(test_df[NUMERIC_FEATURES].fillna(0))
p,r,f1,_ = precision_recall_fscore_support(test_df["sentiment"], gb_pred, average="macro", zero_division=0)
gb_m = {"model":"gradient_boosting_engineered_features","accuracy":accuracy_score(test_df["sentiment"],gb_pred),"precision_macro":p,"recall_macro":r,"macro_f1":f1,"weighted_f1":f1_score(test_df["sentiment"],gb_pred,average="weighted"),"report":classification_report(test_df["sentiment"],gb_pred,zero_division=0),"confusion_matrix":confusion_matrix(test_df["sentiment"],gb_pred,labels=["negative","neutral","positive"]).tolist()}
joblib.dump(gb, NOTEBOOK_MODELS_DIR / "gradient_boosting_engineered_features.joblib")
all_metrics.append(gb_m); predictions["gradient_boosting_engineered_features"] = gb_pred

print("Training mlp_neural_network")
mlp_train = train_df
if USE_SMALL_SAMPLE and len(mlp_train) > 9000:
    mlp_train = pd.concat([g.sample(n=min(len(g), 3000), random_state=RANDOM_STATE) for _, g in mlp_train.groupby("sentiment")])
mlp = hybrid(MLPClassifier(hidden_layer_sizes=(96,32), max_iter=5 if USE_SMALL_SAMPLE else 12, batch_size=512, random_state=RANDOM_STATE), 12000)
mlp_m, mlp_pred = evaluate("mlp_neural_network", mlp, mlp_train, test_df)
all_metrics.append(mlp_m); predictions["mlp_neural_network"] = mlp_pred

metrics_df = pd.DataFrame([{k:v for k,v in m.items() if k not in {"report","confusion_matrix"}} for m in all_metrics]).sort_values("macro_f1", ascending=False)
metrics_df.to_csv(METADATA_DIR / "notebook_model_comparison.csv", index=False)
display(metrics_df)
'''
)

code(
    r'''
# ============================================================
# 10. Model Comparison and Confusion Matrix
# ============================================================

plt.figure(figsize=(10,4))
sns.barplot(data=metrics_df, x="model", y="accuracy")
plt.xticks(rotation=35, ha="right"); plt.ylim(0,1); plt.title("Model Accuracy Comparison"); plt.tight_layout()
plt.savefig(VISUALS_DIR / "notebook_model_comparison_accuracy.png", dpi=160); plt.show()

plt.figure(figsize=(10,4))
sns.barplot(data=metrics_df, x="model", y="macro_f1")
plt.xticks(rotation=35, ha="right"); plt.ylim(0,1); plt.title("Model Macro F1 Comparison"); plt.tight_layout()
plt.savefig(VISUALS_DIR / "notebook_model_comparison_f1.png", dpi=160); plt.show()

best_model_name = metrics_df.iloc[0]["model"]
best_metrics = next(m for m in all_metrics if m["model"] == best_model_name)
print("Best model:", best_model_name)
print("Accuracy:", best_metrics["accuracy"])
print("Macro F1:", best_metrics["macro_f1"])
print(best_metrics["report"])

plt.figure(figsize=(5,4))
sns.heatmap(np.array(best_metrics["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", xticklabels=["negative","neutral","positive"], yticklabels=["negative","neutral","positive"])
plt.title(f"Confusion Matrix: {best_model_name}"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
plt.savefig(VISUALS_DIR / "notebook_best_confusion_matrix.png", dpi=160); plt.show()
'''
)

md(
    """
## Pretrained Transformer Inference and XLM-RoBERTa Fine-Tuning Code

The notebook attempts to load `cardiffnlp/twitter-xlm-roberta-base-sentiment` for pretrained inference. It also includes fine-tuning code for `FacebookAI/xlm-roberta-base` and references `google-bert/bert-base-multilingual-cased` and `openai/whisper-base`. If downloads fail, the notebook continues with classical models.
"""
)

code(
    r'''
# ============================================================
# 11. Pretrained Transformer Inference
# ============================================================

PRETRAINED_MODELS = {
    "cardiff_sentiment": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "xlm_roberta_base": "FacebookAI/xlm-roberta-base",
    "mbert": "google-bert/bert-base-multilingual-cased",
    "whisper_base": "openai/whisper-base",
}

transformer_pipe = None
try:
    from transformers import pipeline
    local_cardiff = MODELS_DIR / "pretrained" / "cardiffnlp__twitter-xlm-roberta-base-sentiment"
    source = str(local_cardiff) if (local_cardiff / "config.json").exists() else PRETRAINED_MODELS["cardiff_sentiment"]
    transformer_pipe = pipeline("sentiment-analysis", model=source, tokenizer=source, device=-1)
    print("Loaded transformer:", source)
    print(transformer_pipe("delivery bohat slow thi aur product kharab tha"[:512]))
except Exception as exc:
    print("Transformer inference unavailable; fallback to classical models. Reason:", exc)
'''
)

code(
    r'''
# ============================================================
# 12. XLM-RoBERTa Fine-Tuning Code
# ============================================================

def fine_tune_xlm_roberta(dataset_df, output_dir=MODELS_DIR / "notebook_xlm_roberta", sample_size=900, epochs=1):
    try:
        from datasets import Dataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments
    except Exception as exc:
        print("Transformer training dependencies unavailable:", exc)
        return None
    model_name = "FacebookAI/xlm-roberta-base"
    work = dataset_df[dataset_df["sentiment"].isin(["negative","neutral","positive"])].dropna(subset=["normalized_text","sentiment"]).copy()
    if sample_size and len(work) > sample_size:
        work = pd.concat([g.sample(n=min(len(g), sample_size//3), random_state=RANDOM_STATE) for _, g in work.groupby("sentiment")])
    label2id = {"negative":0, "neutral":1, "positive":2}
    id2label = {v:k for k,v in label2id.items()}
    work["label"] = work["sentiment"].map(label2id)
    tr, ev = train_test_split(work[["normalized_text","label"]], test_size=0.2, random_state=RANDOM_STATE, stratify=work["label"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    def tok(batch): return tokenizer(batch["normalized_text"], truncation=True, max_length=128)
    train_ds = Dataset.from_pandas(tr.reset_index(drop=True)).map(tok, batched=True)
    eval_ds = Dataset.from_pandas(ev.reset_index(drop=True)).map(tok, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3, label2id=label2id, id2label=id2label)
    args = TrainingArguments(output_dir=str(output_dir), learning_rate=2e-5, per_device_train_batch_size=4, per_device_eval_batch_size=8, num_train_epochs=epochs, eval_strategy="epoch", save_strategy="epoch", report_to=[], fp16=False)
    def compute_metrics(pred):
        yp = pred.predictions.argmax(axis=-1)
        p,r,f1,_ = precision_recall_fscore_support(pred.label_ids, yp, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(pred.label_ids, yp), "precision_macro": p, "recall_macro": r, "macro_f1": f1}
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(output_dir / "sentiment_model"))
    tokenizer.save_pretrained(str(output_dir / "sentiment_model"))
    return metrics

if RUN_TRANSFORMER_TRAINING:
    transformer_metrics = fine_tune_xlm_roberta(df_model, sample_size=900 if USE_SMALL_SAMPLE else 0, epochs=1 if USE_SMALL_SAMPLE else 4)
    print(transformer_metrics)
else:
    print("Transformer fine-tuning skipped. Set RUN_TRANSFORMER_TRAINING=True to run.")
'''
)

md(
    """
## Agentic AI and Explainability

The agent receives text, cleans and normalizes it, detects language/script, extracts features, chooses a model, predicts sentiment/emotion, estimates confidence, detects uncertainty, retries with transformer if useful, and returns reasoning.

Decision types:

- `DIRECT`
- `REQUERY`
- `HUMAN_REVIEW`
"""
)

code(
    r'''
# ============================================================
# 13. Agentic AI Reasoning System
# ============================================================

sota_model_path = MODELS_DIR / "sota_clean" / "sota_voting_word_char.joblib"
if sota_model_path.exists():
    agent_model = joblib.load(sota_model_path)
    agent_model_name = "sota_voting_word_char"
else:
    agent_model = joblib.load(NOTEBOOK_MODELS_DIR / f"{best_model_name}.joblib")
    agent_model_name = best_model_name

REFERENCE_SOURCES = list(df_model.get("source_dataset", pd.Series(["SentiVerse Dataset"])).dropna().astype(str).unique())[:5]
EXAMPLE_POOL = df_model[["normalized_text","sentiment"]].dropna().head(5000).copy()

def infer_emotion(f):
    scores = {"anger": f.get("anger_intensity",0), "sadness": f.get("sadness_intensity",0), "joy": f.get("joy_intensity",0), "fear": f.get("fear_intensity",0), "frustration": f.get("frustration_score",0)}
    emotion, score = max(scores.items(), key=lambda x:x[1])
    return emotion if score > 0 else "neutral"

def estimate_confidence(f, model_conf=None):
    base = 0.52 + min(f.get("confidence_signal_strength",0),5)*0.07 - min(f.get("uncertainty_score",0),4)*0.06
    if model_conf is not None: base = (base + model_conf)/2
    return float(max(0.05, min(0.98, base)))

def confidence_label(score):
    return "high" if score >= 0.80 else "medium" if score >= 0.55 else "low"

def transformer_predict(text):
    if transformer_pipe is None: return None
    try:
        pred = transformer_pipe(text[:512], truncation=True)[0]
        label_map = {"LABEL_0":"negative","LABEL_1":"neutral","LABEL_2":"positive"}
        return {"sentiment": label_map.get(pred["label"], pred["label"].lower()), "confidence": float(pred.get("score",0)), "model": "cardiff_xlm_roberta"}
    except Exception:
        return None

def similar_examples(text, limit=3):
    q = set(str(text).lower().split())
    scored = []
    for _, row in EXAMPLE_POOL.iterrows():
        w = set(str(row["normalized_text"]).lower().split())
        s = len(q & w) / max(len(q | w), 1)
        if s > 0: scored.append((s, row["sentiment"], row["normalized_text"]))
    return [{"sentiment": s, "text": t} for _, s, t in sorted(scored, reverse=True)[:limit]]

def sentiverse_agent(text):
    cleaned = clean_text(text)
    normalized = normalize_text(cleaned)
    f = build_features_for_text(normalized)
    row = pd.DataFrame([{**f, "normalized_text": normalized}])
    pred = str(agent_model.predict(row)[0])
    conf = None
    if hasattr(agent_model, "predict_proba"):
        conf = float(np.max(agent_model.predict_proba(row)[0]))
    confidence = estimate_confidence(f, conf)
    result = {
        "input": text, "cleaned_text": cleaned, "normalized_text": normalized,
        "language": detect_language(normalized), "script": detect_script(normalized), "code_switch_flag": is_code_switched(normalized),
        "sentiment": pred, "emotion": infer_emotion(f), "confidence": round(confidence,3),
        "confidence_label": confidence_label(confidence), "model_used": agent_model_name, "features": f,
    }
    reasons = []
    if result["confidence"] < 0.55: reasons.append("Low confidence")
    if f.get("uncertainty_indicator_count",0) > 0: reasons.append("Uncertainty terms detected")
    if f.get("sentiment_polarity_score",0) == 0: reasons.append("Weak or balanced sentiment evidence")
    if result["code_switch_flag"]: reasons.append("Code-switched language increases ambiguity")
    result["decision_type"] = "DIRECT" if result["confidence"] >= 0.70 and not reasons else "REQUERY" if result["confidence"] >= 0.50 else "HUMAN_REVIEW"
    if result["decision_type"] == "REQUERY":
        retry = transformer_predict(normalized)
        if retry and retry["confidence"] > result["confidence"]:
            result["sentiment"], result["confidence"], result["model_used"] = retry["sentiment"], round(retry["confidence"],3), retry["model"]
            result["confidence_label"] = confidence_label(result["confidence"])
    result["uncertainty_reasons"] = reasons
    result["reasoning_chain"] = [f"Detected language/script: {result['language']} / {result['script']}", f"Sentiment polarity score: {f.get('sentiment_polarity_score',0)}", f"Emotion from intensity features: {result['emotion']}", f"Decision type: {result['decision_type']}"]
    result["matched_words"] = {"positive_count": f.get("matched_positive_count",0), "negative_count": f.get("matched_negative_count",0), "negation_count": f.get("matched_negation_count",0), "uncertainty_count": f.get("matched_uncertainty_count",0)}
    result["dataset_references"] = REFERENCE_SOURCES
    result["similar_examples"] = similar_examples(normalized)
    return result

sample_result = sentiverse_agent("delivery bohat slow thi aur product kharab tha")
print(json.dumps(sample_result, indent=2, ensure_ascii=False)[:2500])
'''
)

md(
    """
## Voice / Audio Analysis Using Whisper

Workflow:

```text
audio file -> Whisper transcription -> sentiment/emotion analysis
```

Supported formats: WAV, MP3, M4A, OGG, WEBM. If Whisper is unavailable, a fallback message is shown.
"""
)

code(
    r'''
# ============================================================
# 14. Voice / Audio Analysis
# ============================================================

def transcribe_audio(audio_path):
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(audio_path))
        transcript = " ".join(seg.text for seg in segments).strip()
        return {"ok": True, "transcript": transcript, "language": getattr(info, "language", None)}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "message": "Whisper unavailable or audio missing. Install faster-whisper and upload audio."}

def analyze_audio_file(audio_path):
    tr = transcribe_audio(audio_path)
    if not tr.get("ok"):
        return tr
    result = sentiverse_agent(tr["transcript"])
    result["transcription"] = tr
    return result

print("Use: analyze_audio_file('your_audio.wav')")
try:
    from google.colab import files
    print("Colab detected: use files.upload() to upload audio.")
except Exception:
    print("Colab upload helper unavailable in this environment.")
'''
)

md(
    """
## CSV Bulk Analysis

This section detects a likely text column in a CSV and analyzes rows in bulk.
"""
)

code(
    r'''
# ============================================================
# 15. CSV Bulk Analysis
# ============================================================

def analyze_csv_bulk(csv_path, limit=100, preview=10):
    data = pd.read_csv(csv_path, nrows=limit)
    text_col = next((c for c in data.columns if str(c).lower() in {"text","review","comment","tweet","feedback","message"}), data.columns[0])
    rows = []
    for value in data[text_col].fillna("").astype(str).head(limit):
        r = sentiverse_agent(value)
        rows.append({"text": value, "sentiment": r["sentiment"], "emotion": r["emotion"], "confidence": r["confidence"], "model_used": r["model_used"], "decision_type": r["decision_type"]})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "notebook_csv_bulk_results.csv", index=False, encoding="utf-8-sig")
    return out.head(preview)

print("Use: analyze_csv_bulk('feedback.csv', limit=100)")
'''
)

md(
    """
## Dashboard-Style Visualizations

This section creates a compact dashboard with sentiment, script, confidence, and model comparison charts.
"""
)

code(
    r'''
# ============================================================
# 16. Dashboard-Style Visualizations
# ============================================================

dash_dir = VISUALS_DIR / "notebook_dashboard"
dash_dir.mkdir(parents=True, exist_ok=True)
sample_for_conf = df_model.sample(n=min(200, len(df_model)), random_state=RANDOM_STATE)
conf_df = pd.DataFrame([{"confidence": sentiverse_agent(t)["confidence"], "sentiment": sentiverse_agent(t)["sentiment"]} for t in sample_for_conf["normalized_text"].fillna("").astype(str)])

fig, axes = plt.subplots(2, 2, figsize=(13,8))
sns.countplot(data=df_model, x="sentiment", ax=axes[0,0]); axes[0,0].set_title("Sentiment Distribution")
sns.countplot(data=df_model, x="script", ax=axes[0,1]); axes[0,1].set_title("Script Distribution")
sns.histplot(data=conf_df, x="confidence", bins=20, ax=axes[1,0]); axes[1,0].set_title("Confidence Distribution")
sns.barplot(data=metrics_df, x="model", y="macro_f1", ax=axes[1,1]); axes[1,1].tick_params(axis="x", rotation=35); axes[1,1].set_title("Model Comparison")
plt.tight_layout()
plt.savefig(dash_dir / "dashboard_summary.png", dpi=160)
plt.show()
'''
)

md(
    """
## Urdu, Roman Urdu, and Code-Switched Testing

The notebook tests Urdu, Roman Urdu, and code-switched examples and shows prediction, confidence, reasoning, and model used.
"""
)

code(
    r'''
# ============================================================
# 17. Testing Section
# ============================================================

test_examples = {
    "Urdu": ["یہ سروس بہت خراب تھی", "یہ فلم بہت اچھی تھی", "مجھے یہ پراڈکٹ پسند نہیں آئی", "یہ کھانا بہت مزیدار تھا", "کل میچ ہوگا", "میں اس سروس سے بہت مایوس ہوں"],
    "Roman Urdu": ["yeh service bohat kharab thi", "mujhe product pasand nahi aya", "delivery bohat slow thi", "yeh app zabardast hai"],
    "Code-switched": ["delivery bohat slow thi but packaging achi thi", "product acha hai lekin price zyada hai", "service was good but staff rude tha"],
}
rows = []
for group, examples in test_examples.items():
    for text in examples:
        r = sentiverse_agent(text)
        rows.append({"group": group, "text": text, "prediction": r["sentiment"], "emotion": r["emotion"], "confidence": r["confidence"], "model_used": r["model_used"], "decision_type": r["decision_type"], "reasoning": " | ".join(r["reasoning_chain"])})
testing_df = pd.DataFrame(rows)
testing_df.to_csv(REPORTS_DIR / "notebook_final_testing_results.csv", index=False, encoding="utf-8-sig")
display(testing_df)
'''
)

md(
    """
## Error Analysis

Errors reveal ambiguous text, label noise, weak sentiment signals, negation problems, sarcasm, and code-switching challenges.
"""
)

code(
    r'''
# ============================================================
# 18. Error Analysis
# ============================================================

best_pred = predictions.get(best_model_name)
error_df = test_df.copy().reset_index(drop=True)
error_df["prediction"] = best_pred
error_df = error_df[error_df["prediction"] != error_df["sentiment"]].copy()
error_df["word_count"] = error_df["normalized_text"].fillna("").astype(str).str.split().str.len()
error_report = error_df[["normalized_text","sentiment","prediction","language","script","code_switch_flag","word_count"]].head(30)
error_report.to_csv(REPORTS_DIR / "notebook_error_analysis.csv", index=False, encoding="utf-8-sig")
print("Total test rows:", len(test_df))
print("Errors:", len(error_df))
print("Error rate:", round(len(error_df)/max(len(test_df),1), 4))
display(error_report)
'''
)

md(
    """
## Limitations

- Large parts of the original combined dataset contain unknown sentiment because some sources are emotion-only.
- Urdu-script sentiment rows are fewer than Roman Urdu rows, so Urdu-only testing can be unstable.
- Full transformer fine-tuning needs GPU for best results.
- Confidence is estimated, not guaranteed.
- Similar example retrieval uses lightweight word overlap.
- Emotion labels need deeper taxonomy harmonization.

## Future Work

1. Fine-tune XLM-RoBERTa on GPU using the full clean labeled dataset.
2. Add more high-quality Urdu-script sentiment labels.
3. Use FAISS or ChromaDB for semantic retrieval.
4. Calibrate confidence on validation data.
5. Add human review queue for uncertain predictions.
6. Add persistent database storage.

## Conclusion

SentiVerse AI is a complete multilingual sentiment and emotion intelligence platform. It handles Urdu, Roman Urdu, English, and code-switched input; performs normalization and feature engineering; trains multiple models; integrates transformer and Whisper workflows; and returns explainable agentic predictions. The project is suitable for teacher submission and future GPU-based transformer improvement.
"""
)

code(
    r'''
# ============================================================
# 19. Generate Reports
# ============================================================

(REPORTS_DIR / "notebook_dataset_report.md").write_text(f"""
# Notebook Dataset Report

- Original rows: {original_rows}
- Removed unknown/null/empty/invalid sentiment rows: {removed_unknown_rows}
- Final labeled rows: {len(df_labeled)}
- Model dataset rows: {len(df_model)}

## Sentiment Distribution
{df_model['sentiment'].value_counts().to_markdown()}

## Language Distribution
{df_model['language'].value_counts().head(20).to_markdown()}
""", encoding="utf-8")

(REPORTS_DIR / "notebook_model_report.md").write_text(f"""
# Notebook Model Report

{metrics_df.to_markdown(index=False)}

Best model: {best_model_name}

Accuracy: {best_metrics['accuracy']:.4f}

Macro F1: {best_metrics['macro_f1']:.4f}

```text
{best_metrics['report']}
```
""", encoding="utf-8")

(REPORTS_DIR / "notebook_final_testing_report.md").write_text("# Notebook Final Testing Report\n\n" + testing_df.to_markdown(index=False), encoding="utf-8")
(REPORTS_DIR / "notebook_conclusion.md").write_text("# Notebook Conclusion\n\nSentiVerse AI provides a complete multilingual sentiment and emotion intelligence workflow with explainable agentic reasoning, model comparison, voice support, and exportable outputs.", encoding="utf-8")

print("Saved notebook reports in", REPORTS_DIR)
'''
)

code(
    r'''
# ============================================================
# 20. Export / Download Outputs
# ============================================================

zip_path = PROJECT_ROOT / "sentiverse_notebook_outputs.zip"
include_paths = [
    NOTEBOOK_MODELS_DIR,
    VISUALS_DIR,
    REPORTS_DIR,
    METADATA_DIR / "notebook_model_comparison.csv",
    DATASETS_DIR / "final_labeled_dataset.csv",
    DATASETS_DIR / "final_sota_clean_dataset.csv",
    FEATURES_DIR / "labeled_features.csv",
    FEATURES_DIR / "sota_clean_features.csv",
]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in include_paths:
        item = Path(item)
        if not item.exists():
            continue
        if item.is_dir():
            for file in item.rglob("*"):
                if file.is_file():
                    zf.write(file, arcname=str(file.relative_to(PROJECT_ROOT)))
        else:
            zf.write(item, arcname=str(item.relative_to(PROJECT_ROOT)))

print("Created:", zip_path)
print("Size MB:", round(zip_path.stat().st_size / (1024*1024), 2))
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    print("Not in Colab. Download the zip from the project folder.")
'''
)


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python",
            "version": "3.x",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Created {OUT}")
print(f"Cells: {len(cells)}")
