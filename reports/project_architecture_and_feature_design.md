# SentiVerse AI - Project Architecture and Feature Design

**Project title:** SentiVerse AI: State-of-the-Art Voice-Enabled Multilingual Agentic Sentiment & Emotion Intelligence Platform  
**Purpose of this document:** Explain which folder contains which files, what every important file does, how data moves through the project, how models are trained, and which Urdu/Roman/code-switched features are extracted from the datasets.

![Project architecture](../visuals/report_generated/project_architecture_feature_map.png)

---

## 1. High-Level System Flow

SentiVerse AI follows this complete pipeline:

```text
Raw CSV datasets
  -> dataset scanning and metadata detection
  -> text cleaning
  -> Urdu/Nastaliq normalization
  -> Roman Urdu normalization
  -> emoji, language, script, and code-switch detection
  -> clean labeled dataset creation
  -> feature engineering
  -> train/validation/test split
  -> model training
  -> model inference
  -> agentic reasoning and explainability
  -> FastAPI backend
  -> Electron desktop interface
  -> reports, charts, notebooks, and final outputs
```

The project is not only a model-training project. It is a full sentiment and emotion intelligence platform with dataset processing, hybrid ML models, pretrained transformer support, voice transcription, explainable AI, an API backend, and a desktop GUI.

---

## 2. Main Folder Architecture

| Folder/File | What It Contains | What It Does |
|---|---|---|
| `data_sources/` | Original source CSV datasets | Keeps raw downloaded datasets separate from cleaned/generated datasets. |
| `datasets/` | Final merged dataset, clean SOTA dataset, feature files, splits, metadata | Stores data that the system actually uses after processing. |
| `datasets/features/` | Feature-engineered CSV files | Stores engineered numeric features used by ML models. |
| `datasets/splits/` | Train, validation, and test CSV files | Stores stratified model-training splits. |
| `datasets/metadata/` | Dataset summaries, feature summaries, model metrics | Stores fast dashboard/report metadata. |
| `src/preprocessing/` | Cleaner, normalizer, transliteration, emoji, language detection | Converts noisy multilingual text into normalized usable text. |
| `src/feature_engineering/` | Lexical, Urdu, Roman Urdu, code-switching, emotion, explainability features | Creates the hybrid engineered feature space. |
| `src/models/` | Baselines, SOTA model wrappers, inference engine, confidence engine, transformer model | Loads, trains, and serves sentiment/emotion models. |
| `src/agentic_ai/` | Agent core, reasoning, uncertainty handling, self-correction, context augmentation | Adds decision-making logic around model predictions. |
| `src/explainability/` | Prediction explanations, reasoning chain, dataset reference mapping | Produces human-readable prediction reasons. |
| `src/voice/` | Audio handling, Whisper engine, speech pipeline | Converts voice/audio input into text, then analyzes sentiment. |
| `src/data_ingestion/` | Dataset scanner, detector, converter, metadata builder | Detects text/sentiment/emotion columns and builds dataset metadata. |
| `src/utils/` | Paths, config, helpers, logging, summary cache | Shared utilities used across backend, scripts, and reports. |
| `scripts/` | One-time and repeatable pipeline scripts | Runs dataset processing, model training, visuals, notebooks, and report generation. |
| `models/` | Trained model artifacts and pretrained model files | Stores `.joblib` ML models and downloaded transformer config/tokenizer/model files. |
| `app/backend/` | FastAPI backend | Provides API endpoints for text, voice, CSV, metrics, summaries, privacy, and dashboard data. |
| `app/electron/` | Electron desktop app | Provides the desktop GUI for users. |
| `visuals/` | Generated charts and diagrams | Used by reports, notebooks, and dashboard outputs. |
| `reports/` | Markdown/DOCX reports and training reports | Stores technical reports, model reports, testing reports, and this architecture document. |
| `notebooks/` | Complete Jupyter notebook | Teacher-friendly notebook containing the whole workflow. |
| `README.md` | Main project documentation | Explains how to run and understand the project. |
| `requirements.txt` | Python dependencies | Lists packages required for the project. |

---

## 3. Dataset Files and Their Purpose

### 3.1 Raw Source Datasets

| Source Dataset | Main Use | Detected Text Column | Label Column |
|---|---|---|---|
| `Urdu Tweets Dataset.csv` | Urdu text and emotion/domain data | `Text` | `Category` as emotion/domain |
| `RomanUrdu_NLP_Sentiment-Corpus.csv` | Roman Urdu sentiment training | `message` | `label` |
| `RU-EN-Emotion Dataset.csv` | Urdu-English emotion data | `Tweets` | `Level 2` emotion |
| `Daraz Labelled Review Dataset with Sentiments and Features.csv` | Product review sentiment/domain data | `Reviews` | `Sentiment` |
| `train.csv` | Additional emotion/language/source examples | `text` | `emotion` |

### 3.2 Generated Dataset Files

| File | Rows / Role | Purpose |
|---|---:|---|
| `datasets/final_dataset.csv` | 1,006,774 rows | Full merged dataset with many unknown labels preserved for traceability. |
| `datasets/final_sota_clean_dataset.csv` | 104,100 rows | Clean high-quality labeled dataset used for best current SOTA training. |
| `datasets/features/sota_clean_features.csv` | 55 columns | Feature-engineered table for the clean SOTA dataset. |
| `datasets/splits/train_sota_clean.csv` | 72,870 rows | Training split. |
| `datasets/splits/validation_sota_clean.csv` | 15,615 rows | Validation split. |
| `datasets/splits/test_sota_clean.csv` | 15,615 rows | Test split. |

### 3.3 Clean SOTA Dataset Statistics

| Metric | Value |
|---|---:|
| Input labeled rows | 112,742 |
| Rows after text-quality filter | 111,988 |
| Low-quality text rows removed | 754 |
| Conflicting texts detected | 3,922 |
| Conflicting rows removed | 7,888 |
| Final clean rows | 104,100 |
| Negative rows | 42,363 |
| Neutral rows | 34,155 |
| Positive rows | 27,582 |

---

## 4. Important Script Responsibilities

| Script | Responsibility |
|---|---|
| `scripts/process_datasets.py` | Reads raw CSV files, detects columns, cleans, normalizes, merges, and creates `final_dataset.csv`. |
| `scripts/clean_labeled_training.py` | Creates labeled-only data, removes invalid/unknown sentiment rows, rebuilds features and splits, trains labeled models. |
| `scripts/train_sota_clean.py` | Builds the stronger clean SOTA dataset and trains tuned word+character hybrid models. |
| `scripts/train_baselines.py` | Trains baseline classical ML models. |
| `scripts/train_mlp.py` | Trains MLP neural network model. |
| `scripts/download_pretrained_models.py` | Downloads Hugging Face pretrained transformer assets where available. |
| `scripts/generate_summary_cache.py` | Builds cached JSON summaries for dashboards and reports. |
| `scripts/generate_visuals.py` | Creates dataset/model charts in `visuals/`. |
| `scripts/create_complete_notebook.py` | Generates the complete Jupyter notebook workflow. |
| `scripts/generate_final_technical_report.py` | Generates the final DOCX/Markdown technical report. |

---

## 5. Preprocessing Files

| File | Role |
|---|---|
| `src/preprocessing/cleaner.py` | Removes HTML noise, nulls, invalid text, URLs/mentions handling, duplicate/noisy text rules. |
| `src/preprocessing/normalizer.py` | Performs Urdu Unicode normalization and calls Roman Urdu normalization when Latin text is detected. |
| `src/preprocessing/transliteration.py` | Normalizes common Roman Urdu spelling variants such as `boht/bht/bohaat -> bohat`. |
| `src/preprocessing/language_detector.py` | Detects Urdu, Roman Urdu, English, mixed-script, and code-switched text. |
| `src/preprocessing/emoji_handler.py` | Maps emoji signals into sentiment/emotion feature signals. |

### Urdu/Nastaliq Normalization Used

The system normalizes common Urdu/Arabic Unicode variants into consistent Urdu characters:

| Variant | Normalized |
|---|---|
| `ي` | `ی` |
| `ى` | `ی` |
| `ئ` | `ی` |
| `ك` | `ک` |
| `ة` | `ہ` |
| `ۀ` | `ہ` |
| `ۂ` | `ہ` |
| `ؤ` | `و` |

This matters because the same Urdu word can appear with different Unicode forms. Without normalization, the model may treat the same word as different tokens, reducing accuracy.

---

## 6. Feature Engineering Architecture

The final clean feature file contains **55 columns**. These include ID/label/source columns plus engineered features from lexical text structure, Urdu words, Roman Urdu words, code-switching, emotion intensity, emoji/punctuation, and explainability signals.

### 6.1 Feature Engineering Files

| File | Main Feature Type |
|---|---|
| `src/feature_engineering/feature_pipeline.py` | Combines all feature groups and creates final feature table. |
| `src/feature_engineering/lexical_features.py` | Character count, word count, diversity, negation, intensifier, punctuation, complaint/appreciation signals. |
| `src/feature_engineering/code_switch_features.py` | Urdu/Latin token counts, Urdu ratio, code-switch ratio, mixed-script flags. |
| `src/feature_engineering/emotion_features.py` | Anger, sadness, joy, fear, frustration, and emotion intensity. |
| `src/feature_engineering/explainability_features.py` | Matched positive/negative/negation/uncertainty counts and explainability signals. |

---

## 7. Urdu Language Features Extracted

These are the Urdu-specific features directly useful for Urdu script, Nastaliq-style text, and Urdu sentiment understanding.

| Feature | Meaning | Why It Helps |
|---|---|---|
| `matched_urdu_positive_count` | Count of Urdu positive sentiment words found in text | Helps detect Urdu positive phrases such as good, liked, excellent, tasty, etc. |
| `matched_urdu_negative_count` | Count of Urdu negative sentiment words found in text | Helps detect Urdu negative phrases such as bad, poor, disappointed, slow, etc. |
| `urdu_sentiment_score` | Urdu positive count minus Urdu negative count | Gives a direct Urdu lexicon-based sentiment direction. |
| `urdu_token_count` | Number of Urdu-script tokens | Identifies how much of the sentence is Urdu script. |
| `urdu_token_ratio` | Ratio of Urdu tokens to all tokens | Separates Urdu-only text from mixed text. |
| `has_urdu_script` | Boolean flag for Urdu script presence | Helps route Urdu text through Urdu-aware features and models. |
| `code_switch_ratio` | Amount of mixed Urdu/Latin scripting | Important for Urdu-English or Urdu-Roman mixed text. |
| `code_switch_flag_feature` | Whether text is code-switched | Helps the system treat mixed text differently from pure Urdu. |
| `mixed_sentiment_flag` | Detects both positive and negative signals | Useful for sentences like “service good thi lekin staff rude tha.” |
| `matched_positive_count` | General matched positive words across lexicons | Supports explainability and confidence. |
| `matched_negative_count` | General matched negative words across lexicons | Supports explainability and confidence. |
| `matched_negation_count` | Urdu/Roman/English negation count | Helps with phrases like “pasand nahi” or “اچھی نہیں”. |
| `confidence_signal_strength` | Strength of detected sentiment clues | Helps decide whether prediction is direct or uncertain. |
| `needs_transformer_flag` | Marks difficult/uncertain text | Routes complex Urdu or code-switched examples to stronger models when needed. |

### Urdu Feature Example

Text:

```text
یہ فلم بہت اچھی تھی
```

Expected feature behavior:

| Signal | Detected Meaning |
|---|---|
| Script | Urdu |
| `has_urdu_script` | 1 |
| `urdu_token_count` | High |
| Positive word | `اچھی` |
| Intensifier | `بہت` |
| `matched_urdu_positive_count` | Increased |
| `urdu_sentiment_score` | Positive |
| Likely prediction | Positive |

---

## 8. Roman Urdu Features Extracted

Roman Urdu is Urdu written in Latin letters. It is hard because there is no single official spelling. The project normalizes common variations before feature extraction.

| Feature | Meaning | Why It Helps |
|---|---|---|
| `roman_positive_count` | Roman Urdu positive words found | Detects words like `acha`, `zabardast`, `pasand`. |
| `roman_negative_count` | Roman Urdu negative words found | Detects words like `kharab`, `slow`, `bakwas`, `nahi`. |
| `latin_token_count` | Number of Latin-script tokens | Helps identify Roman Urdu/English text. |
| `has_latin_script` | Boolean flag for Latin script presence | Helps identify Roman Urdu and code-switched input. |
| `code_switch_ratio` | Mixed Latin/Urdu ratio | Useful when Roman Urdu appears with Urdu or English. |
| `negation_adjusted_sentiment_score` | Sentiment corrected using negation | Handles `acha nahi`, `pasand nahi`, `not good`. |

### Roman Urdu Normalization Examples

| Messy Input | Normalized |
|---|---|
| `achaa`, `achi`, `achii` | `acha` |
| `bohaat`, `boht`, `bht` | `bohat` |
| `kharab`, `khraab` | `kharab` |
| `nhi`, `ni`, `nai` | `nahi` |
| `zbrdst` | `zabardast` |
| `bakwaas` | `bakwas` |

---

## 9. Code-Switching Features

Code-switching means more than one language/script appears in the same text, for example:

```text
delivery bohat slow thi but packaging achi thi
```

| Feature | Meaning |
|---|---|
| `latin_token_count` | Count of Latin words. |
| `urdu_token_count` | Count of Urdu-script words. |
| `urdu_token_ratio` | Urdu-script portion of text. |
| `code_switch_ratio` | Balance between scripts/languages. |
| `has_urdu_script` | Urdu script exists. |
| `has_latin_script` | Latin script exists. |
| `code_switch_flag_feature` | Text is mixed/code-switched. |
| `mixed_sentiment_flag` | Text contains opposing sentiment signals. |

These features are important because code-switched text often has sentiment split across languages, such as English product words with Roman Urdu opinion words.

---

## 10. Other Feature Groups from All Datasets

### 10.1 Lexical Features

| Feature | Purpose |
|---|---|
| `char_count` | Measures text length in characters. |
| `word_count` | Measures number of tokens/words. |
| `unique_word_count` | Measures vocabulary variety. |
| `avg_word_length` | Captures writing style and token shape. |
| `lexical_diversity` | Unique words divided by total words. |
| `repeated_character_score` | Detects expressive text like `bohaaaat`. |

### 10.2 Sentiment and Emotion Features

| Feature | Purpose |
|---|---|
| `negation_count` | Counts negation words. |
| `intensifier_count` | Counts words like `bohat`, `بہت`, `very`. |
| `complaint_keyword_count` | Detects complaint-style language. |
| `appreciation_keyword_count` | Detects praise/appreciation language. |
| `anger_intensity` | Anger signal strength. |
| `sadness_intensity` | Sadness signal strength. |
| `joy_intensity` | Joy signal strength. |
| `fear_intensity` | Fear signal strength. |
| `emotion_intensity` | Overall emotion strength. |
| `frustration_score` | Frustration/complaint strength. |
| `sentiment_polarity_score` | Combined positive/negative polarity signal. |

### 10.3 Emoji and Punctuation Features

| Feature | Purpose |
|---|---|
| `positive_emoji_count` | Positive emoji sentiment. |
| `anger_emoji_count` | Angry emoji sentiment. |
| `sadness_emoji_count` | Sad/sadness emoji sentiment. |
| `sarcasm_emoji_count` | Sarcasm-like emoji clues. |
| `exclamation_count` | Emotional emphasis. |
| `question_count` | Question/uncertainty style. |
| `punctuation_intensity` | Overall punctuation emphasis. |
| `question_density` | Question marks relative to text length. |

### 10.4 Explainability and Confidence Features

| Feature | Purpose |
|---|---|
| `matched_positive_count` | Words that explain positive prediction. |
| `matched_negative_count` | Words that explain negative prediction. |
| `matched_uncertainty_count` | Uncertain words detected. |
| `uncertainty_indicator_count` | More general uncertainty signal. |
| `uncertainty_score` | Confidence risk score. |
| `has_reasonable_signal` | Whether text has enough evidence. |
| `confidence_signal_strength` | How strong model/lexicon clues are. |
| `reference_signal_score` | How much useful traceable signal exists. |
| `lexicon_margin` | Difference between positive and negative lexicon clues. |
| `needs_transformer_flag` | Whether model should use stronger transformer-style reasoning. |

---

## 11. Which Dataset Contributes Which Feature Strength

| Dataset | Main Strength | Features It Helps Most |
|---|---|---|
| Urdu Tweets Dataset | Urdu script, emotions, Urdu social text, mixed Urdu-English text | `has_urdu_script`, `urdu_token_count`, `urdu_token_ratio`, emotion features, code-switching features. |
| RomanUrdu NLP Sentiment Corpus | Roman Urdu sentiment labels | `roman_positive_count`, `roman_negative_count`, `latin_token_count`, negation-adjusted sentiment, TF-IDF vocabulary. |
| RU-EN Emotion Dataset | Emotion classification and Urdu-English social language | `joy_intensity`, `sadness_intensity`, `anger_intensity`, `fear_intensity`, code-switch features. |
| Daraz Review Dataset | Product review sentiment and complaint language | `complaint_keyword_count`, `appreciation_keyword_count`, sentiment polarity, product/domain review vocabulary. |
| train.csv | Extra emotion/source/language examples | emotion normalization, language/source metadata, small additional labeled examples. |

---

## 12. Model Training Architecture

### 12.1 Training Data

Current best training uses:

```text
datasets/final_sota_clean_dataset.csv
datasets/features/sota_clean_features.csv
datasets/splits/train_sota_clean.csv
datasets/splits/validation_sota_clean.csv
datasets/splits/test_sota_clean.csv
```

### 12.2 Model Files

| Model Artifact | Purpose |
|---|---|
| `models/sota_clean/sota_voting_word_char.joblib` | Best current local hybrid model. |
| `models/sota_clean/sota_logistic_word_char.joblib` | Logistic Regression with word+character TF-IDF. |
| `models/sota_clean/sota_linear_svm_word_char.joblib` | Linear SVM hybrid model. |
| `models/sota_clean/sota_sgd_modified_huber.joblib` | SGD model with modified Huber loss. |
| `models/sota_clean/sota_complement_nb_word_char.joblib` | Complement Naive Bayes model. |
| `models/sota_clean/sota_extra_trees_word_char.joblib` | Extra Trees ensemble model. |
| `models/sota_clean/sota_gradient_boosting_features.joblib` | Feature-only Gradient Boosting model. |
| `models/sota_clean/sota_mlp_word_char.joblib` | MLP neural network hybrid model. |
| `models/pretrained/cardiffnlp__twitter-xlm-roberta-base-sentiment/` | Downloaded pretrained multilingual sentiment transformer assets. |

### 12.3 Current Best Model

| Metric | Value |
|---|---:|
| Best model | `sota_voting_word_char` |
| Accuracy | 0.7883 |
| Macro F1 | 0.7851 |
| Roman Urdu accuracy | 0.7770 |
| Code-switched accuracy | 0.7930 |
| Urdu-only accuracy | 0.3333, but this test subset is extremely small in the current clean sentiment-labeled split |

The best model is the voting hybrid because it combines multiple strong text models and is more robust than a single classifier.

---

## 13. Inference and Agentic AI Architecture

| File | What It Does |
|---|---|
| `src/models/inference_engine.py` | Loads trained models, chooses model alias, predicts sentiment/emotion/confidence. |
| `src/models/sota_text_models.py` | Defines reusable SOTA model wrapper classes needed when loading `.joblib` models. |
| `src/models/confidence_engine.py` | Estimates confidence and uncertainty. |
| `src/agentic_ai/agent_core.py` | Main agentic prediction controller. |
| `src/agentic_ai/reasoning_engine.py` | Builds reasoning chain for output. |
| `src/agentic_ai/uncertainty_handler.py` | Decides if result is uncertain or needs review. |
| `src/agentic_ai/self_correction.py` | Supports retry/correction behavior. |
| `src/agentic_ai/context_augmenter.py` | Adds extra context/similar examples where available. |

Agentic AI decision types:

| Decision Type | Meaning |
|---|---|
| `DIRECT` | Prediction is confident enough to return directly. |
| `REQUERY` | Prediction is uncertain; retry or stronger model may be needed. |
| `HUMAN_REVIEW` | The system should flag the text for manual review. |

---

## 14. Backend and Desktop App Architecture

### Backend: `app/backend/`

| File | Role |
|---|---|
| `api.py` | FastAPI application and endpoints. |
| `services.py` | Business logic for text, voice, CSV, dashboard, metrics, summaries. |
| `schemas.py` | Request/response schemas. |

Important endpoints include:

```text
/health
/analyze-text
/analyze-voice
/analyze-csv
/dashboard-data
/model-metrics
/dataset-summary
/feature-summary
/privacy-info
```

### Frontend: `app/electron/`

| File | Role |
|---|---|
| `main.js` | Starts Electron desktop window. |
| `preload.js` | Safe bridge between Electron and renderer. |
| `renderer/index.html` | Desktop GUI structure. |
| `renderer/app.js` | UI logic and API calls. |
| `renderer/style.css` | App styling. |

Frontend pages include Home, Text Analysis, Voice Analysis, CSV Upload, Dashboard, Training Models, Explainability, Dataset & Privacy, and About.

---

## 15. Reports, Notebook, and Visual Outputs

| Output | Purpose |
|---|---|
| `notebooks/sentiverse_complete_project.ipynb` | Complete teacher-submission notebook. |
| `reports/SentiVerse_AI_Final_Technical_Report.docx` | Final professional technical DOCX report. |
| `reports/SentiVerse_AI_Final_Technical_Report.md` | Markdown version of final report. |
| `reports/project_architecture_and_feature_design.md` | This architecture and feature map document. |
| `visuals/report_generated/project_architecture_feature_map.png` | Architecture diagram image. |
| `visuals/` | Dataset distributions, model comparison, report figures. |

---

## 16. Summary for Viva/Teacher Explanation

SentiVerse AI is built as a complete multilingual NLP platform. The raw datasets are stored in `data_sources/`, processed into clean and labeled datasets inside `datasets/`, transformed into 55 engineered features in `datasets/features/`, and split into train/validation/test files in `datasets/splits/`.

The preprocessing layer handles Urdu Unicode normalization, Roman Urdu spelling normalization, emoji mapping, language/script detection, and code-switch detection. The feature engineering layer extracts Urdu sentiment words, Roman Urdu sentiment words, code-switch ratios, emotion intensity, punctuation, emoji, negation, confidence, and explainability signals.

The model layer trains multiple classical, ensemble, neural, and SOTA-inspired hybrid models. The current best local model is `sota_voting_word_char`, with about **78.83% accuracy** and **78.51% macro F1** on the clean SOTA test split. The agentic AI layer adds model routing, uncertainty detection, confidence handling, and explainable reasoning. The system is served through a FastAPI backend and used through an Electron desktop GUI.

