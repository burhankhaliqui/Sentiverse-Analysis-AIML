# SentiVerse AI - Final Sir README

## 1. Project Overview

SentiVerse AI is a voice-enabled multilingual sentiment and emotion analysis system. It supports Urdu, Roman Urdu, English, and code-switched text. The project is not only a machine learning notebook; it is a complete application with dataset processing, cleaning, feature engineering, trained models, explainable AI, voice transcription, FastAPI backend, Electron desktop frontend, dashboards, reports, and visualizations.

In simple words, the app takes text, CSV, or audio input and tells whether the input is positive, negative, or neutral. It also predicts emotion, confidence, language, script, reasoning, matched words, uncertainty, and dataset references.

## 2. Our Main Approach

Our approach was to build the project in a full ML pipeline style:

1. Collect multilingual sentiment and emotion datasets.
2. Scan and detect useful columns automatically.
3. Clean noisy social media/review text.
4. Normalize Urdu and Roman Urdu text.
5. Detect language, script, and code-switching.
6. Engineer NLP features for Urdu, Roman Urdu, English, emojis, negation, emotion, and confidence.
7. Create train, validation, and test splits.
8. Train multiple ML models and compare them.
9. Select the best model for inference.
10. Add agentic AI reasoning, explainability, uncertainty handling, and dataset traceability.
11. Serve the system through FastAPI.
12. Build an Electron desktop GUI for text, voice, CSV, dashboards, and model results.

High-level flow:

```text
Raw datasets
  -> dataset scanning
  -> cleaning
  -> Urdu/Roman Urdu normalization
  -> language and code-switch detection
  -> feature engineering
  -> train/validation/test split
  -> model training
  -> model inference
  -> agentic reasoning
  -> explainability
  -> FastAPI backend
  -> Electron desktop app
```

## 3. App Structure

```text
SentiVerse-AI/
  app/
    backend/              FastAPI backend API and service layer
    electron/             Desktop frontend made with Electron
  data_sources/           Original collected CSV datasets
  datasets/
    final_dataset.csv     Full merged dataset
    final_sota_clean_dataset.csv
    features/             Engineered feature files
    splits/               Train, validation, and test splits
    metadata/             Dataset summaries, model metrics, dashboard data
  models/
    baseline/             Baseline trained ML models
    sota_clean/           Best clean trained models
    pretrained/           Local pretrained transformer files
  notebooks/              Full project notebooks
  reports/                Technical, methodology, testing, and training reports
  scripts/                Processing, training, visualization, and report scripts
  src/
    data_ingestion/       Dataset scanning and schema detection
    preprocessing/        Cleaning, normalization, emoji and language handling
    feature_engineering/  Feature extraction pipeline
    models/               Model training/inference/confidence/transformer logic
    agentic_ai/           Reasoning, uncertainty, self-correction
    explainability/       Prediction explanation and reference mapping
    voice/                Audio handling and Whisper transcription
    utils/                Shared paths, helpers, config, summary cache
  visuals/                Generated charts and architecture diagrams
  requirements.txt        Python dependencies
  run_project.md          Quick run commands
```

## 4. How the App Runs

The application has two main runtime parts:

```text
Electron desktop frontend
  -> calls FastAPI backend at http://127.0.0.1:8000
  -> backend calls SentiverseAgent
  -> SentiverseAgent calls InferenceEngine
  -> text is cleaned, normalized, featurized
  -> model predicts sentiment
  -> emotion, confidence, uncertainty, explanation, and references are added
  -> JSON result is returned to the frontend
```

Backend command:

```powershell
.\.venv\Scripts\python -m uvicorn app.backend.api:app --reload --host 127.0.0.1 --port 8000
```

Frontend command:

```powershell
cd app\electron
npm install
npm start
```

Dataset processing command:

```powershell
.\.venv\Scripts\python scripts\process_datasets.py
```

Model training commands:

```powershell
.\.venv\Scripts\python scripts\train_baselines.py
.\.venv\Scripts\python scripts\train_sota_clean.py
.\.venv\Scripts\python scripts\train_mlp.py
```

## 5. Dataset Collection

We collected and placed the source datasets in the `data_sources/` folder. The project uses five main CSV datasets:

| Dataset | Rows Detected | Main Text Column | Label Column Used |
|---|---:|---|---|
| Urdu Tweets Dataset | 1,048,000 | `Text` | `Category` as emotion/domain |
| RomanUrdu NLP Sentiment Corpus | 134,053 | `message` | `label` as sentiment |
| RU-EN Emotion Dataset | 20,000 | `Tweets` | `Level 2` as emotion |
| Daraz Labelled Review Dataset with Sentiments and Features | 3,923 | `Reviews` | `Sentiment` |
| train.csv | 2,730 | `text` | `emotion` |

These datasets were selected because they cover the real language style of Pakistani/Urdu users: Urdu script, Roman Urdu, English, reviews, tweets, emotions, and mixed-language text.

## 6. Dataset Processing

The script `scripts/process_datasets.py` scans the dataset files, detects text/label columns, cleans the data, normalizes text, removes duplicates, builds metadata, creates the final dataset, builds features, and regenerates cached dashboard summaries.

Processing results:

| Item | Value |
|---|---:|
| Candidate dataset files detected | 7 |
| Source datasets processed | 5 |
| Duplicate source files skipped | 2 |
| Duplicate normalized rows removed | 201,253 |
| Final unified dataset rows | 1,006,774 |

Main final dataset:

```text
datasets/final_dataset.csv
```

Important final columns:

```text
id
text
cleaned_text
normalized_text
language
script
domain
sentiment
emotion
source_dataset
original_file
dataset_reference
source_type
confidence_label
text_length
code_switch_flag
```

Traceability is important in our project. Every row stores where it came from using `source_dataset`, `original_file`, `dataset_reference`, and `source_type`.

## 7. Data Cleaning

The cleaning stage removes or fixes noisy text before model training.

Cleaning steps:

- Remove null or empty rows.
- Remove corrupted and extremely weak text.
- Remove duplicate normalized rows.
- Remove HTML noise.
- Replace URLs with `URL_TOKEN`.
- Replace usernames with `USER_TOKEN`.
- Handle emojis by converting them into sentiment/emotion signals.
- Normalize extra spaces and noisy punctuation.
- Keep useful multilingual text instead of forcing everything into English.

Why cleaning was needed:

- Social media text is noisy.
- Roman Urdu has many spelling styles.
- Urdu text can contain Unicode variants.
- Duplicate rows can make model evaluation unfair.
- Some datasets are emotion datasets, so their sentiment label is unknown.

## 8. Urdu and Roman Urdu Normalization

Urdu normalization makes different Unicode forms consistent. For example, visually similar Urdu letters may have different internal Unicode values, so the model may treat the same word as different words if we do not normalize them.

Roman Urdu normalization handles informal spelling variants. Examples:

| Variants | Normalized Form |
|---|---|
| `boht`, `bht`, `bohaat` | `bohat` |
| `nhi`, `ni`, `nai` | `nahi` |
| `khraab`, `khrab` | `kharab` |
| `zbrdst` | `zabardast` |
| `bakwaas` | `bakwas` |

This improves model learning because the same meaning is mapped closer to one standard form.

## 9. Language, Script, and Code-Switch Detection

The system detects:

- Urdu script
- Latin/Roman script
- English
- Roman Urdu
- Mixed script
- Urdu-English code switching
- Roman Urdu-English code switching

This matters because the same sentiment can be written in different ways:

```text
Ye product bohat acha hai
یہ product بہت اچھا ہے
This product is very good
service good thi lekin delivery slow thi
```

The app can identify these as Roman Urdu, Urdu, English, or code-switched text.

## 10. Feature Engineering

The clean feature artifact contains 55 columns. Features are extracted from text so models can understand more than only raw words.

Feature groups:

| Group | Example Features | Purpose |
|---|---|---|
| Lexical | character count, word count, lexical diversity | Understand text length and richness |
| Urdu script | Urdu token count, Urdu ratio, Urdu sentiment score | Capture Urdu-specific signals |
| Roman Urdu | Roman positive/negative words | Capture informal Roman Urdu sentiment |
| Code-switching | code switch ratio, mixed sentiment flag | Understand mixed-language input |
| Emotion | anger, sadness, joy, fear, frustration intensity | Predict emotion |
| Emoji and punctuation | emoji counts, punctuation intensity | Capture social media expression |
| Negation and intensifier | negation count, intensifier count | Handle words like `nahi`, `not`, `bohat` |
| Explainability/confidence | matched words, uncertainty score, confidence signals | Help explain prediction |

Example:

```text
service good thi lekin delivery slow thi
```

The system can detect positive signal `good`, negative signal `slow`, mixed sentiment, Roman Urdu/English code switching, and uncertainty because the sentence contains both praise and complaint.

## 11. Clean SOTA Training Dataset

For best sentiment model training, we created a stricter clean labeled dataset:

```text
datasets/final_sota_clean_dataset.csv
```

Cleaning summary:

| Metric | Count |
|---|---:|
| Input labeled rows | 112,742 |
| Rows after text quality filter | 111,988 |
| Low-quality rows removed | 754 |
| Conflicting texts detected | 3,922 |
| Conflicting rows removed | 7,888 |
| Final clean rows | 104,100 |

Final clean sentiment distribution:

| Sentiment | Rows |
|---|---:|
| Negative | 42,363 |
| Neutral | 34,155 |
| Positive | 27,582 |

Train/validation/test split:

| Split | Rows |
|---|---:|
| Train | 72,870 |
| Validation | 15,615 |
| Test | 15,615 |

## 12. Models Used

We trained and used multiple models so we could compare performance and choose the best option.

| Model | Why We Used It |
|---|---|
| Logistic Regression Hybrid | Fast and strong for TF-IDF text classification |
| Linear SVM Hybrid | Good for high-dimensional text features |
| Naive Bayes Hybrid | Simple probabilistic baseline |
| Random Forest | Captures nonlinear feature relationships |
| Gradient Boosting | Uses engineered features in boosting style |
| MLP Neural Network | Deep-learning baseline over hybrid features |
| Ensemble Voting | Combines multiple models for more robust prediction |
| SOTA Word + Character TF-IDF Models | Stronger models using word and character n-grams |
| Cardiff multilingual XLM-R sentiment | Pretrained transformer for multilingual sentiment |
| XLM-RoBERTa fine-tuning pipeline | Implemented for future GPU-based improvement |
| Whisper/faster-whisper | Converts audio into text for voice analysis |

## 13. Best Model Results

The best current local model is:

```text
sota_voting_word_char
```

Best result:

| Metric | Value |
|---|---:|
| Accuracy | 0.7883 |
| Macro F1 | 0.7851 |
| Roman Urdu Accuracy | 0.7770 |
| Code-switched Accuracy | 0.7930 |

Model comparison:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| sota_voting_word_char | 0.7883 | 0.7851 |
| sota_logistic_word_char | 0.7869 | 0.7838 |
| sota_linear_svm_word_char | 0.7829 | 0.7794 |
| sota_sgd_modified_huber | 0.7748 | 0.7694 |
| sota_extra_trees_word_char | 0.7456 | 0.7442 |
| sota_complement_nb_word_char | 0.7443 | 0.7402 |
| sota_mlp_word_char | 0.7297 | 0.7276 |
| logistic_regression_hybrid | 0.7346 | 0.7324 |
| ensemble_voting_hybrid | 0.7266 | 0.7232 |
| linear_svm_hybrid | 0.7258 | 0.7226 |
| naive_bayes_hybrid | 0.7121 | 0.7078 |
| mlp_neural_network | 0.6866 | 0.6840 |
| random_forest_hybrid | 0.6407 | 0.6372 |
| gradient_boosting_engineered_features | 0.5713 | 0.5570 |

Accuracy is not 90% yet because the data is noisy, multilingual, code-switched, and contains inconsistent labels. Full transformer fine-tuning on GPU would likely improve the result further.

## 14. How Prediction Works Internally

When user enters text:

```text
Input text
  -> clean_text()
  -> normalize_text()
  -> build_features_for_text()
  -> detect_language()
  -> detect_script()
  -> detect code switching
  -> choose model route
  -> predict sentiment
  -> infer emotion from features
  -> calculate confidence
  -> agent checks uncertainty
  -> if needed, retry with transformer
  -> create reasoning chain
  -> attach matched words and references
  -> return final result
```

The main backend classes are:

| File | Purpose |
|---|---|
| `app/backend/api.py` | Defines API endpoints |
| `app/backend/services.py` | Calls the agent and cached summaries |
| `src/agentic_ai/agent_core.py` | Main agent orchestration |
| `src/models/inference_engine.py` | Cleaning, features, model routing, prediction |
| `src/models/confidence_engine.py` | Confidence score and confidence label |
| `src/explainability/prediction_explainer.py` | Matched words and explanation |
| `src/explainability/reference_mapper.py` | Dataset references and similar examples |

## 15. Agentic AI Layer

Our agentic AI layer means the system does not only return a raw classifier output. It also reasons about the prediction.

It adds:

- Decision type: `DIRECT`, `REQUERY`, or `HUMAN_REVIEW`.
- Uncertainty reasons.
- Confidence label.
- Reasoning chain.
- Matched sentiment words.
- Similar examples from learned data.
- Dataset reference sources.
- Self-correction by retrying difficult examples with transformer route when needed.

This makes the project more explainable and more practical for real users.

## 16. Explainable AI

The app explains predictions using:

- Matched positive words.
- Matched negative words.
- Negation words.
- Uncertainty words.
- Confidence score.
- Language and script.
- Code-switch flag.
- Feature signals.
- Dataset references.
- Similar examples.

Example output can include:

```text
Sentiment: negative
Emotion: frustration
Confidence: medium
Language: roman_urdu_english_code_switched
Decision: DIRECT
Matched words: slow, nahi, kharab
```

## 17. Voice Analysis Flow

Voice analysis uses transcription first, then the same NLP pipeline:

```text
Audio upload or microphone recording
  -> temporary audio file
  -> Whisper/faster-whisper transcription
  -> transcript text
  -> SentiverseAgent text analysis
  -> sentiment, emotion, confidence, reasoning, references
```

We are not directly classifying raw voice emotion from sound. We convert speech to text, then analyze the text.

## 18. CSV Bulk Analysis Flow

CSV flow:

```text
CSV upload
  -> backend reads CSV
  -> detects likely text column
  -> analyzes up to selected row limit
  -> returns preview results
```

The backend currently analyzes up to 1000 rows by default and previews the first 20 results in the frontend.

## 19. Backend API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check backend status |
| `/analyze-text` | POST | Analyze single text |
| `/analyze-voice` | POST | Upload audio and analyze transcript |
| `/analyze-csv` | POST | Analyze CSV rows |
| `/dashboard-data` | GET | Return cached dashboard data |
| `/model-metrics` | GET | Return model metrics |
| `/dataset-summary` | GET | Return dataset summary |
| `/feature-summary` | GET | Return feature summary |
| `/privacy-info` | GET | Return privacy and transparency notes |

## 20. Frontend Pages

The Electron desktop app includes:

- Home
- Text Analysis
- Voice Analysis
- CSV Bulk Analysis
- Dashboard
- Our Training Models
- Explainability
- Dataset and Privacy
- About

The frontend calls the local FastAPI backend and displays predictions, charts, confidence, reasoning, matched words, references, and recent local analyses.

## 21. Requirements

Python requirements are in:

```text
requirements.txt
```

Main Python libraries:

- FastAPI
- Uvicorn
- Pandas
- OpenPyXL
- PyArrow
- scikit-learn
- Joblib
- Matplotlib
- Seaborn
- Plotly
- Torch
- Transformers
- Hugging Face datasets
- Accelerate
- faster-whisper

Frontend requirements:

- Node.js
- npm
- Electron
- Plotly.js

Functional requirements completed:

- Text sentiment analysis
- Emotion analysis
- Urdu/Roman Urdu/English/code-switched support
- CSV analysis
- Voice/audio transcription and analysis
- Dashboard charts
- Model metrics page
- Explainability
- Dataset traceability
- Privacy/transparency information

Non-functional requirements:

- Local processing
- Fast cached dashboard summaries
- Lazy model loading
- Modular code structure
- Reproducible scripts
- Teacher-friendly reports and notebook

## 22. Visuals and Reports

Important visuals:

```text
visuals/report_generated/system_architecture.png
visuals/report_generated/project_architecture_feature_map.png
visuals/report_generated/model_comparison.png
visuals/dataset_analysis/sentiment_distribution.png
visuals/dataset_analysis/emotion_distribution.png
visuals/dataset_analysis/language_distribution.png
visuals/dataset_analysis/code_switching_analysis.png
```

Important reports:

```text
reports/SentiVerse_AI_Final_Technical_Report.md
reports/SentiVerse_AI_Final_Technical_Report.docx
reports/project_architecture_and_feature_design.md
reports/sota_clean_training_report.md
reports/final_testing_report.md
reports/methodology.md
```

## 23. How to Explain to Sir

You can explain the project like this:

SentiVerse AI is a complete multilingual sentiment and emotion intelligence platform. We collected Urdu, Roman Urdu, English, and code-switched datasets from tweets, reviews, and emotion corpora. Then we cleaned the data, removed duplicates, normalized Urdu Unicode and Roman Urdu spellings, detected language/script/code-switching, and created a unified dataset of more than one million rows.

For high-quality sentiment training, we created a clean labeled dataset of 104,100 rows by removing weak text and conflicting labels. We engineered 55 feature columns including lexical, Urdu, Roman Urdu, emoji, negation, emotion, code-switching, confidence, and explainability features. We trained multiple models including Logistic Regression, SVM, Naive Bayes, Random Forest, Gradient Boosting, MLP, ensemble models, and SOTA word-plus-character TF-IDF models.

The best model is `sota_voting_word_char`, with 78.83% accuracy and 78.51% macro F1. The system also includes transformer support using multilingual XLM-R and voice transcription using Whisper. At runtime, the Electron app sends requests to FastAPI, FastAPI calls the agent, the agent cleans and normalizes input, extracts features, routes to the best model, predicts sentiment/emotion, calculates confidence, handles uncertainty, and returns explainable results with matched words and dataset references.

## 24. Limitations and Future Work

Current limitations:

- Full transformer fine-tuning needs GPU.
- Urdu-only labeled sentiment examples are fewer than Roman Urdu examples.
- Social media labels are noisy.
- Sarcasm is difficult.
- Emotion labels need more harmonization.
- Similar examples currently use lightweight matching.

Future improvements:

- Fine-tune XLM-RoBERTa on GPU.
- Improve Urdu-only sentiment dataset size.
- Add FAISS or ChromaDB vector search for better similar examples.
- Add human review queue for uncertain predictions.
- Add database storage with SQLite or PostgreSQL.
- Add deployment, authentication, and production monitoring.
- Add stronger raw speech emotion analysis.

## 25. Final Conclusion

SentiVerse AI is a complete end-to-end ML application. It covers dataset collection, data cleaning, multilingual preprocessing, feature engineering, model training, model comparison, inference, explainable AI, voice input, backend API, desktop frontend, dashboards, reports, and privacy transparency. The project is ready to explain as both a machine learning project and a working software application.
