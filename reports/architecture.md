# Architecture

## Data Layer

Raw and converted datasets are stored under `datasets/`. The final master dataset is `datasets/final_dataset.csv`, and the engineered feature matrix is `datasets/features/features.csv`.

## NLP Layer

The NLP layer includes cleaning, Urdu Unicode normalization, Roman Urdu normalization, language detection, script detection, code-switch detection, lexicon matching, and feature engineering.

## Model Layer

The model layer includes:

- TF-IDF + Logistic Regression
- TF-IDF + Linear SVM
- TF-IDF + Naive Bayes
- TF-IDF + Random Forest
- Engineered-feature Gradient Boosting
- Voting Ensemble
- Transformer fine-tuning module for XLM-R/mBERT

## Agentic AI Layer

The agent receives user input, preprocesses it, predicts sentiment/emotion, estimates confidence, checks uncertainty, performs self-correction, and returns explainable output.

## Voice Layer

Audio upload and live microphone recording are sent to `/analyze-voice`. Whisper/faster-whisper transcribes the audio, then the transcript enters the agentic NLP pipeline.

## Application Layer

FastAPI provides REST endpoints. Electron provides a desktop dashboard with text analysis, voice analysis, CSV analysis, dashboards, model metrics, explainability, and dataset/privacy views.
# Verified Architecture Update

Runtime flow:

`Electron UI -> FastAPI backend -> SentiverseAgent -> preprocessing -> feature extraction -> model router -> confidence/uncertainty -> explainability/reference mapper -> JSON response`

Auto Best Model routing uses fast trained classical models for simple inputs, transformer inference for Urdu/multilingual/code-switched/uncertain inputs when available, and lexicon fallback when artifacts are unavailable. Voice input follows:

`audio upload or microphone recording -> Whisper/faster-whisper transcription -> SentiverseAgent analysis`.

## Performance Layer

Summary endpoints no longer read the million-row dataset on every request. Dashboard, dataset, feature, model, and reference summaries are precomputed as JSON under `datasets/metadata` and served through an in-memory `lru_cache`.

Dataset processing now uses a source fingerprint manifest. A normal run reuses existing outputs when raw files are unchanged; `--force` performs a full rebuild. Model artifacts are lazy-loaded on first use and kept in memory for later requests. Transformer and Whisper objects are only created when their routes need them.
