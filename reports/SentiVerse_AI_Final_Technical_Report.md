# SentiVerse AI: Final Technical Report

**Project:** State-of-the-Art Voice-Enabled Multilingual Agentic Sentiment & Emotion Intelligence Platform

**Course/Project Name:** [Course/project name placeholder]

**Student Name:** [Student name placeholder]

**Department:** [Department placeholder]

**Supervisor/Teacher:** [Supervisor/teacher placeholder]

**Date:** 2026-05-20

## Abstract

SentiVerse AI is a multilingual sentiment and emotion intelligence platform built for Urdu/Nastaliq, Roman Urdu, English, and code-switched text. The system combines data cleaning, Urdu Unicode normalization, Roman Urdu spelling normalization, emoji handling, language and script detection, code-switch detection, feature engineering, hybrid classical machine learning, neural models, pretrained transformer inference, agentic reasoning, explainability, voice transcription, FastAPI services, and an Electron desktop interface. The project addresses a practical gap in low-resource multilingual NLP: users often express opinions in informal mixed language rather than clean English. SentiVerse AI handles text, CSV, and audio inputs, predicts sentiment and emotion, estimates confidence, identifies uncertainty, and explains its reasoning through matched words, feature signals, dataset references, and similar examples. The strongest current local model is the SOTA word-plus-character voting model when available in the current run; transformer fine-tuning is implemented but requires GPU for full-scale training. The system preserves dataset traceability and exposes dashboard-ready summaries for model performance and dataset transparency. This report documents the complete technical workflow, including datasets, preprocessing, feature engineering, model methodology, evaluation results, agentic design, backend/frontend implementation, limitations, and future work.

## Introduction

Sentiment analysis classifies opinions as positive, negative, or neutral. Emotion analysis goes further by identifying affective states such as joy, sadness, anger, fear, and frustration. Multilingual NLP is significantly more challenging because models must handle different scripts, vocabularies, spelling habits, and cultural expressions. Urdu and Roman Urdu add extra difficulty: the same word can be written in multiple forms, Urdu Unicode has variant characters, and Roman Urdu is informal and not standardized. Code-switched text mixes Urdu, Roman Urdu, and English in the same sentence. SentiVerse AI is important because real customer reviews, social media comments, voice messages, and support feedback often appear exactly in these mixed forms.

## Background and Motivation

Urdu NLP is difficult because Urdu is a low-resource language compared with English, has rich morphology, uses right-to-left Nastaliq script, and contains Unicode variants that may look similar but differ internally. Roman Urdu is difficult because it has no single spelling standard; for example, boht, bht, and bohaat may all mean bohat. Code-switching is difficult because one sentence may contain English syntax, Roman Urdu vocabulary, and Urdu sentiment expressions. Voice-enabled sentiment analysis is useful because many users communicate through speech, recordings, and mobile voice notes. A practical system must therefore combine transcription, multilingual preprocessing, robust models, and explainability.

## Problem Statement

Existing systems struggle with multilingual, low-resource, code-switched, and voice-based sentiment and emotion analysis. They often assume English input, clean spelling, a single script, and direct text entry. They also frequently return predictions without explaining uncertainty or source evidence. SentiVerse AI addresses this by combining multilingual preprocessing, hybrid feature engineering, model routing, explainable predictions, and voice support.

## Proposed Solution

SentiVerse AI provides multilingual text analysis, voice/audio analysis, Agentic AI reasoning, explainable output, dataset traceability, and a dashboard GUI. User input moves through preprocessing, feature engineering, model routing, prediction, agentic reasoning, explainability, and GUI/API output. The system supports direct text, CSV bulk input, and audio transcription. It uses classical ML for speed and interpretability, neural and transformer components for stronger language understanding, and a reasoning layer for confidence and uncertainty handling.

## Project Objectives

- Build a multilingual sentiment and emotion system.

- Support Urdu, Roman Urdu, English, and code-switched text.

- Process text, CSV, and voice input.

- Use ML, deep learning, and SOTA transformer components.

- Provide explainable predictions with confidence and uncertainty.

- Build FastAPI backend and Electron frontend surfaces.

## System Architecture

Runtime flow: User Input -> Preprocessing -> Feature Engineering -> Model Routing -> Prediction -> Agentic Reasoning -> Explainability -> GUI/API Output.

Architecture diagram: `visuals\report_generated\system_architecture.png`

## Dataset Description

Final dataset size: 1,006,774.

Labeled dataset rows before SOTA conflict cleanup: 112,742.

SOTA clean labeled rows: 104,100.

| Dataset | Rows | Text Column | Sentiment Column | Emotion Column | Domain Column | Status |

|---|---|---|---|---|---|---|

| Daraz Labelled Review Dataset With Sentiments And Features | 3,923 | Reviews | Sentiment |  | Product_ID | processed |

| RomanUrdu NLP Sentiment Corpus | 134,053 | message | label |  |  | processed |

| RU EN Emotion Dataset | 20,000 | Tweets |  | Level 2 |  | processed |

| Urdu Tweets Dataset | 1,048,000 | Text |  | Category | Category | processed |

| Train | 2,730 | text |  | emotion | source | processed |



### Sentiment Distribution

| Value | Rows |

|---|---|

| unknown | 894,032 |

| negative | 45,042 |

| neutral | 37,454 |

| positive | 30,246 |



### Emotion Distribution

| Value | Rows |

|---|---|

| unknown | 512,333 |

| joy | 341,451 |

| joy , joy | 46,796 |

| sadness | 39,833 |

| disgust , | 13,930 |

| joy', 'joy | 13,060 |

| neutral | 11,499 |

| anger | 6,028 |

| disgust , joy | 3,172 |

| joy', 'joy', 'joy | 2,965 |

| sad', 'sad | 2,437 |

| joy, sad | 2,078 |

| surprice | 1,405 |

| fear , | 1,388 |

| disgust | 1,070 |

| disgust , sad | 828 |

| joy', 'joy', 'joy', 'joy | 706 |

| disgust, joy , joy | 506 |

| fear | 488 |

| joy', 'sad | 434 |



### Language Distribution

| Value | Rows |

|---|---|

| urdu_english_code_switched | 463,487 |

| urdu | 410,639 |

| unknown | 65,323 |

| roman_urdu | 47,410 |

| roman_urdu_english_code_switched | 10,695 |

| english | 9,142 |

| hi | 39 |

| en | 39 |



### Script Distribution

| Value | Rows |

|---|---|

| mixed | 463,487 |

| urdu | 410,639 |

| latin | 132,490 |

| unknown | 158 |



### Dataset Source Distribution

| Value | Rows |

|---|---|

| Urdu Tweets Dataset | 874,233 |

| RomanUrdu NLP Sentiment Corpus | 108,890 |

| RU EN Emotion Dataset | 19,721 |

| Daraz Labelled Review Dataset With Sentiments And Features | 3,852 |

| Train | 78 |



### Train/Validation/Test Split

| Split | Rows |

|---|---|

| train | 72,870 |

| validation | 15,615 |

| test | 15,615 |



## Dataset Sources

The project uses the Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and an additional train.csv emotion dataset. Dataset traceability is preserved through source_dataset, original_file, dataset_reference, and source_type.

## Data Cleaning

The cleaning layer removes nulls, handles duplicates, replaces URLs with URL_TOKEN, replaces usernames with USER_TOKEN, removes HTML, maps emoji into semantic tokens, filters corrupted text, and removes extremely weak text. Cleaning improves accuracy by reducing noise before vectorization and feature extraction.

## Urdu/Nastaliq Normalization

Urdu normalization applies Unicode normalization, maps character variants such as ي to ی, ك to ک, and ة to ہ, removes diacritics, and preserves Urdu text. This is crucial because two visually similar Urdu strings may otherwise be treated as different tokens.

## Roman Urdu Normalization

Roman Urdu normalization handles informal spellings such as boht/bht/bohaat -> bohat, nhi/ni/nai -> nahi, khraab/khrab -> kharab, zbrdst -> zabardast, and bakwaas -> bakwas. This improves model accuracy by merging spelling variants into common forms.

## Language, Script, and Code-Switch Detection

The system detects Urdu script, Latin/Roman script, mixed script, and code-switching. This matters because Urdu-only, Roman Urdu, English, and mixed-language inputs have different error patterns and may benefit from different routing or transformer handling.

## Feature Engineering Example

For the text 'یہ فلم بہت اچھی تھی', the system detects Urdu script, the positive Urdu word 'اچھی', the intensifier 'بہت', a positive sentiment score, and a likely positive prediction.

## Why These Models Were Used

Classical ML models are fast and interpretable. Hybrid models combine TF-IDF with linguistic features. MLP provides a deep-learning baseline. Transformers provide SOTA multilingual understanding. Whisper adds voice transcription.

## Evaluation Metrics

Accuracy measures overall correctness. Precision measures correctness among predictions for a class. Recall measures how many true examples of a class are found. Macro F1 treats all classes equally. Weighted F1 accounts for class support. Confusion matrices show class-level mistakes.

## Why Accuracy Is Not 90% Yet

Accuracy is limited by unknown labels, inconsistent emotion labels, code-switching difficulty, Roman Urdu spelling variation, noisy social media data, small Urdu-script sentiment subsets, and the fact that XLM-RoBERTa has not been fully fine-tuned on GPU in the current run.

## Agentic AI Design

Agentic AI means the system does more than run a classifier. It preprocesses input, selects or routes models, estimates confidence, detects uncertainty, may retry with a transformer route, and returns a reasoning chain. Decision types are DIRECT, REQUERY, and HUMAN_REVIEW.

## Explainable AI

Explainability includes matched positive/negative/negation/uncertainty words, confidence labels, feature scores, dataset references, and similar learned examples. This helps a teacher or user understand why a prediction was made.

## Voice Engineering

Voice analysis accepts uploaded audio or live microphone recordings in the application, transcribes speech with Whisper/faster-whisper, and sends the transcript into the same sentiment pipeline. Raw speech emotion modeling is intentionally not the core method; transcription plus multilingual NLP is the implemented workflow.

## Performance Optimization

The backend uses summary JSON caching, lazy model loading, cached reference examples, and lazy transformer/Whisper initialization. Cached dashboard endpoints avoid reading million-row CSV files on every request. First model requests are slower because joblib or transformer weights load into memory; warm requests are faster.

## Privacy and Transparency

Processing is local to the project environment. Dataset traceability is preserved. Audio uploads are temporary processing inputs rather than permanent dataset artifacts. Confidence is an estimate and uncertain predictions should be reviewed by a human.

## Limitations

Full transformer fine-tuning needs GPU. Emotion label harmonization still needs work. Sarcasm remains difficult. Similar examples use lightweight matching. A full human review queue and production database are future improvements.

## Future Work

Future improvements include GPU XLM-R fine-tuning, better emotion taxonomy, FAISS or ChromaDB vector search, human review queue, SQLite/PostgreSQL storage, deployment, authentication, and stronger voice emotion analysis.

## Conclusion

SentiVerse AI is a complete multilingual sentiment and emotion platform. It handles Urdu, Roman Urdu, English, code-switched text, CSV files, and voice input; provides explainable predictions; and includes a desktop dashboard and API. The project is ready for teacher submission and future GPU-based transformer enhancement.

## Feature Engineering

Feature artifact columns available in current run: 55.

| Feature Group | Example Features | Purpose |

|---|---|---|

| Lexical | char_count, word_count, lexical_diversity | Capture length and vocabulary richness. |

| Urdu script | matched_urdu_positive_count, urdu_sentiment_score | Capture Urdu sentiment words and script behavior. |

| Roman Urdu | roman_positive_count, roman_negative_count | Capture informal Roman Urdu sentiment markers. |

| Code-switching | code_switch_ratio, mixed_sentiment_flag | Identify mixed-language ambiguity. |

| Emotion | anger_intensity, sadness_intensity, joy_intensity | Infer emotion from lexical and emoji cues. |

| Emoji/punctuation | positive_emoji_count, punctuation_intensity | Use expressive short-text signals. |

| Negation/intensifier | negation_count, intensifier_count | Adjust polarity and intensity. |

| Confidence/explainability | confidence_signal_strength, uncertainty_score, needs_transformer_flag | Support reasoning and routing. |



## Models Used

### Logistic Regression Hybrid

A linear classifier over TF-IDF and engineered features. It is fast, strong for sparse text, and interpretable.

### Linear SVM Hybrid

A max-margin linear model that often performs well on high-dimensional text data.

### Naive Bayes Hybrid

A probabilistic baseline that is efficient and useful for comparing stronger models.

### Random Forest

An ensemble of decision trees that can capture nonlinear feature interactions.

### Gradient Boosting / XGBoost-style Boosting

A boosting approach over engineered features that builds sequential learners to reduce errors.

### MLP Neural Network

A dense neural classifier using hidden layers and ReLU-style nonlinear learning. It is a deep-learning baseline over hybrid vectors.

### Ensemble Voting Model

Combines several models to improve robustness and reduce single-model bias.

### Pretrained Transformer Model

Cardiff multilingual XLM-R sentiment model provides multilingual transformer inference.

### XLM-RoBERTa Fine-Tuning

Fine-tuning adapts a pretrained multilingual transformer to the project dataset, useful for Urdu/Roman Urdu/code-switched input.

### Multilingual BERT Backup

mBERT can act as a fallback multilingual transformer architecture.

### Whisper Voice Model

Whisper/faster-whisper transcribes audio into text before sentiment and emotion analysis.

## Model Training Methodology

Training uses TF-IDF text features plus engineered numeric features. The hybrid vector is passed to classical classifiers, neural classifiers, or voting ensembles. Evaluation uses a held-out test split and records accuracy, precision, recall, macro F1, weighted behavior, and confusion matrices.

## Model Results

| Model | Accuracy | Precision Macro | Recall Macro | Macro F1 | Urdu Acc | Roman Urdu Acc | Code-Switched Acc |

|---|---|---|---|---|---|---|---|

| sota_voting_word_char | 0.7883 | 0.7861 | 0.7850 | 0.7851 | 0.3333 | 0.7770 | 0.7930 |

| sota_logistic_word_char | 0.7869 | 0.7842 | 0.7846 | 0.7838 | 0.3333 | 0.7764 | 0.7964 |

| sota_linear_svm_word_char | 0.7829 | 0.7803 | 0.7790 | 0.7794 | 0.3333 | 0.7712 | 0.7839 |

| sota_sgd_modified_huber | 0.7748 | 0.7810 | 0.7644 | 0.7694 | 0.0000 | 0.7603 | 0.7624 |

| sota_extra_trees_word_char | 0.7456 | 0.7469 | 0.7465 | 0.7442 | 0.3333 | 0.7261 | 0.7353 |

| sota_complement_nb_word_char | 0.7443 | 0.7407 | 0.7402 | 0.7402 | 0.3333 | 0.7273 | 0.7217 |

| logistic_regression_hybrid | 0.7346 | 0.7326 | 0.7337 | 0.7324 | 0.5000 | 0.7269 | 0.7194 |

| sota_mlp_word_char | 0.7297 | 0.7266 | 0.7320 | 0.7276 | 0.3333 | 0.7265 | 0.7353 |

| ensemble_voting_hybrid | 0.7266 | 0.7311 | 0.7206 | 0.7232 | 0.5000 | 0.7187 | 0.7155 |

| linear_svm_hybrid | 0.7258 | 0.7228 | 0.7227 | 0.7226 | 0.2500 | 0.7148 | 0.7175 |

| naive_bayes_hybrid | 0.7121 | 0.7143 | 0.7046 | 0.7078 | 0.5000 | 0.6998 | 0.7107 |

| mlp_neural_network | 0.6866 | Not available | Not available | 0.6840 | 0.5000 | 0.6813 | 0.6641 |

| random_forest_hybrid | 0.6407 | 0.6668 | 0.6379 | 0.6372 | 0.2500 | 0.6590 | 0.6437 |

| sota_gradient_boosting_features | 0.5828 | 0.5960 | 0.5690 | 0.5679 | 0.3333 | 0.6072 | 0.6131 |

| gradient_boosting_engineered_features | 0.5713 | 0.5843 | 0.5566 | 0.5570 | 0.2500 | 0.6050 | 0.5631 |



Best model in current metrics: **sota_voting_word_char** with macro F1 0.7851.

## Backend Implementation

FastAPI endpoints include /health, /analyze-text, /analyze-voice, /analyze-csv, /dashboard-data, /model-metrics, /dataset-summary, /feature-summary, and /privacy-info.

## GUI / Frontend Implementation

The Electron frontend includes Home, Text Analysis, Voice Analysis, CSV Upload, Dashboard, Our Training Models, Explainability, Dataset & Privacy, and About pages.

## Dashboard and Visualizations

- System architecture diagram: `visuals\report_generated\system_architecture.png`

- Dataset distribution: `visuals\dataset_analysis\dataset_distribution.png`

- Sentiment distribution: `visuals\dataset_analysis\sentiment_distribution.png`

- Emotion distribution: `visuals\dataset_analysis\emotion_distribution.png`

- Language distribution: `visuals\dataset_analysis\language_distribution.png`

- Code-switching analysis: `visuals\dataset_analysis\code_switching_analysis.png`

- Confidence distribution: `visuals\model_analysis\confidence_distribution.png`

- Logistic Regression confusion matrix: `visuals\model_analysis\logistic_regression_hybrid_confusion_matrix.png`

- SOTA/model comparison: `visuals\report_generated\model_comparison.png`

## Testing

# Final Testing Report

## Data Pipeline

- Recursive dataset scan detected 7 candidates.
- 5 source files were processed.
- 2 duplicate Excel sources were skipped because clean CSV equivalents were available.
- 201,253 duplicate normalized rows were removed.
- Final unified dataset rows: 1,006,774.
- Required final columns are present: `id`, `text`, `cleaned_text`, `normalized_text`, `language`, `script`, `domain`, `sentiment`, `emotion`, `source_dataset`, `original_file`, `dataset_reference`, `source_type`, `confidence_label`, `text_length`, `code_switch_flag`.

## Feature Pipeline

- `datasets/features/features.csv` rebuilt successfully.
- Final feature artifact: 1,006,774 rows and 55 total columns.
- Engineered signal count is compact at 51 non-metadata features.
- Urdu, Roman Urdu, code-switching, emotion, emoji, punctuation, negation, confidence, and explainability groups are represented.

## Model Training

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression Hybrid | 0.7330 | 0.7308 |
| Linear SVM Hybrid | 0.7235 | 0.7202 |
| Naive Bayes Hybrid | 0.7134 | 0.7090 |
| Random Forest Hybrid | 0.6314 | 0.6282 |
| Ensemble Voting Hybrid | 0.7249 | 0.7216 |
| Gradient Boosting Engineered | 0.5681 | 0.5535 |
| MLP Neural Network | 0.6866 | 0.6840 |

Best current trained model: `logistic_regression_hybrid`.

## API Verification

Verified endpoints:

- `GET /health`
- `POST /analyze-text`
- `GET /dashboard-data`
- `GET /dataset-summary`
- `GET /feature-summary`
- `GET /privacy-info`
- `GET /model-metrics`

Voice upload route imports successfully and uses the same agentic analysis path after transcription. Invalid/unavailable Whisper conditions are caught by the voice engine and returned as JSON errors rather than backend crashes.

## NLP Behavior Checks

- Urdu negation: `یہ فلم بری نہیں تھی` returns positive after negation-scope correction.
- Roman Urdu: `bohaat acha product hai` normalizes to `bohat acha product hai` and returns positive/joy.
- Code-switched text routes through transformer when available and falls back to classical models otherwise.

## Frontend Verification

- Electron package is callable.
- Text Analysis includes model selection: Auto Best Model, Logistic Regression, SVM, Random Forest, Neural Network, XLM-RoBERTa.
- Voice Analysis includes live microphone recording, timer, preview, recording analysis, live speech-recognition fallback, and upload.
- Dashboard renders backend-driven Plotly charts for sentiment, emotion, language, script, source, confidence, code-switching, and model comparison.
- Our Training Models page displays classical ML, MLP, XLM-RoBERTa, mBERT, and Whisper cards.

## Code Snippets

Urdu normalization:

```python
import re
import unicodedata

from .transliteration import normalize_roman_urdu
from ..utils.helpers import collapse_spaces


URDU_VARIANTS = {
    "ي": "ی",
    "ى": "ی",
    "ئ": "ی",
    "ك": "ک",
    "ة": "ہ",
    "ۀ": "ہ",
    "ۂ": "ہ",
    "ؤ": "و",
}


def normalize_urdu_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    for old, new in URDU_VARIANTS.items():
# ... trimmed for report ...
```

Dataset cleaning:

```python
import html
import re

from .emoji_handler import replace_emojis
from .transliteration import normalize_repeated_chars
from ..utils.helpers import collapse_spaces


PRESERVED_PUNCTUATION = r"!?؟.,،؛:;'\-"
URDU_BLOCKS = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"


def clean_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL_TOKEN ", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", " USER_TOKEN ", text)
    text = replace_emojis(text)
    text = re.sub(fr"[^\w\s{URDU_BLOCKS}{PRESERVED_PUNCTUATION}]", " ", text)
    text = normalize_repeated_chars(text)
    return collapse_spaces(text)


def is_corrupted(text: str) -> bool:
# ... trimmed for report ...
```

Feature extraction:

```python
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
    base_score = positive_signal - negative_signal
# ... trimmed for report ...
```

Agentic decision logic:

```python
def uncertainty_reasons(result: dict) -> list[str]:
    reasons = []
    features = result.get("features", {})
    if result.get("confidence", 1) < 0.55:
        reasons.append("Low model/heuristic confidence")
    if features.get("uncertainty_indicator_count", 0) > 0:
        reasons.append("Uncertainty terms detected")
    if features.get("sentiment_polarity_score", 0) == 0:
        reasons.append("Weak or balanced sentiment evidence")
    if result.get("sentiment") == "neutral" and abs(features.get("urdu_sentiment_score", 0)) > 0:
        reasons.append("Neutral prediction conflicts with Urdu sentiment lexicon")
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
```

FastAPI endpoint example:

```python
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
# ... trimmed for report ...
```

## References

- Conneau et al. XLM-R: Unsupervised Cross-lingual Representation Learning at Scale.

- Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.

- Radford et al. Whisper: Robust Speech Recognition via Large-Scale Weak Supervision.

- Hugging Face model: cardiffnlp/twitter-xlm-roberta-base-sentiment.

- Hugging Face model: FacebookAI/xlm-roberta-base.

- Hugging Face model: google-bert/bert-base-multilingual-cased.

- Scikit-learn documentation: TF-IDF, Logistic Regression, Linear SVM, Naive Bayes, Random Forest, Gradient Boosting, and MLPClassifier.

- Project datasets: Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and train.csv.

## Missing Data Notes

- datasets/final_labeled_dataset.csv is not present after cleanup; labeled counts were read from datasets/metadata/labeled_dataset_counts.json.

- datasets/features/features.csv is not present after cleanup; current feature summary uses datasets/features/sota_clean_features.csv.

- datasets/features/labeled_features.csv is not present after cleanup; SOTA clean features are available.

- datasets/splits/train.csv is not present after cleanup; SOTA split files are used instead.

- datasets/splits/validation.csv is not present after cleanup; SOTA split files are used instead.

- datasets/splits/test.csv is not present after cleanup; SOTA split files are used instead.
