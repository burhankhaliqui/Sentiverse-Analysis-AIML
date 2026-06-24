# Methodology

## 1. Dataset Rescan

The workspace is recursively scanned for CSV, XLSX, XLS, JSON, TXT, and Parquet files. Generated artifacts, virtual environments, node modules, reports, and model files are excluded.

## 2. Schema Detection

The detector identifies likely text, sentiment, emotion, domain, and language columns using column-name hints and sample-value inspection. For the Urdu tweets dataset, `Text` is used as the text column and `Category` is treated as the emotion column when emotion-like values are present.

## 3. Cleaning

The cleaner removes corrupted/null rows, URLs, usernames, HTML, and useless symbols while preserving Urdu Unicode ranges, Urdu punctuation, useful punctuation, and emoji-derived semantic tokens.

## 4. Normalization

Urdu Unicode variants are normalized, Roman Urdu spellings are mapped to canonical forms, repeated Roman characters are reduced, and language/script/code-switching metadata is generated.

## 5. Feature Engineering

The feature pipeline creates compact but expressive features for word statistics, Urdu lexicon matches, Roman Urdu lexicon matches, negation, intensifiers, sarcasm, emotion clues, emoji counts, punctuation, code switching, uncertainty, and confidence signals.

## 6. Modeling

Hybrid models combine TF-IDF n-grams with selected engineered features. Models are evaluated with accuracy, precision, recall, macro F1, confusion matrices, and Urdu/Roman/code-switched subgroup accuracy.

## 7. Agentic AI

The agent predicts sentiment/emotion, estimates confidence, detects uncertainty, retries with augmented context when needed, and routes difficult cases to `HUMAN_REVIEW`.
# Verified Methodology Update

The current pipeline performs recursive dataset discovery, duplicate source detection, Excel-to-CSV conversion, row-level duplicate removal, multilingual cleaning, Urdu Unicode normalization, Roman Urdu spelling normalization, compact feature generation, stratified train/validation/test splitting, classical model training, MLP training, transformer routing, and backend/frontend runtime verification.

Final feature design intentionally keeps the table compact: 55 total columns, with 51 engineered features after id/label/source metadata.
