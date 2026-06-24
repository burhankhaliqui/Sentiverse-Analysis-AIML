# SentiVerse AI

SentiVerse AI is a voice-enabled multilingual sentiment and emotion intelligence platform for Urdu, Roman Urdu, English, and code-switched text. The project is not only a model-training notebook. It is a complete research-style and product-style system with dataset ingestion, multilingual preprocessing, feature engineering, trained machine learning models, transformer routing, explainable agentic reasoning, a FastAPI backend, an Electron desktop frontend, dashboard visualizations, and generated reports.

Verified project state: 2026-05-18 and 2026-05-19.

## One-Line Summary

SentiVerse AI takes text, CSV files, or audio input, cleans and normalizes multilingual Urdu/Roman Urdu/English content, predicts sentiment and emotion, estimates confidence, explains the decision, shows dataset references and similar examples, and exposes the result through an API and desktop dashboard.

## Main Capabilities

- Automatic dataset discovery across CSV, XLSX, XLS, JSON, TXT, and Parquet candidates.
- Excel-to-CSV reading/conversion support.
- Duplicate source detection and duplicate normalized row removal.
- Urdu Unicode normalization and Urdu script detection.
- Roman Urdu spelling normalization.
- English, Urdu, Roman Urdu, and code-switched language detection.
- Emoji, punctuation, sarcasm, uncertainty, negation, and intensity handling.
- A final traceable master dataset with source metadata for every row.
- A compact feature-engineered table with 55 total columns.
- Trained hybrid classical ML models using TF-IDF plus engineered linguistic features.
- Trained MLP neural network using the same hybrid feature space.
- Local transformer cache for Cardiff multilingual XLM-R sentiment inference.
- Transformer fine-tuning pipeline for XLM-R/mBERT.
- Auto Best Model routing for normal, Urdu, multilingual, code-switched, and uncertain inputs.
- Agentic reasoning with uncertainty handling, self-correction, and decision types.
- Explainable AI output with matched words, reasoning chains, confidence labels, source references, and similar examples.
- Voice workflow using Whisper/faster-whisper transcription followed by the same text-analysis pipeline.
- FastAPI backend with text, voice, CSV, dashboard, metrics, dataset, feature, and privacy endpoints.
- Electron desktop frontend with text analysis, voice analysis, CSV preview, dashboards, model page, explainability, and privacy transparency.
- Cached summary JSON files for fast dashboard and report endpoints.

## Project Folder

The main project is inside:

```text
SentiVerse-AI/
```

Important top-level paths:

```text
SentiVerse-AI/
  app/                  FastAPI backend and Electron desktop frontend
  data_sources/         Clean single location for original source CSV datasets
  datasets/             raw, cleaned, normalized, merged, final, features, splits, metadata
  models/               trained joblib models and local pretrained transformer cache
  notebooks/            project notebook
  reports/              architecture, methodology, testing, training, runtime, and results reports
  scripts/              dataset processing, model training, visual generation, cache generation
  src/                  core Python package for ingestion, preprocessing, features, models, agent, voice
  visuals/              generated dataset and model-analysis charts
  requirements.txt      Python dependency list
  run_project.md        local run notes
```

## What We Built

The project has three layers working together:

1. Research/data layer: datasets are scanned, cleaned, normalized, merged, split, featurized, and measured.
2. Modeling layer: several trained classifiers and transformer components predict sentiment and emotion signals.
3. Product layer: FastAPI and Electron expose the system for text, voice, CSV, dashboards, model metrics, explanations, and privacy information.

Runtime flow:

```text
Electron UI
  -> FastAPI backend
  -> SentiverseAgent
  -> cleaning and normalization
  -> feature extraction
  -> model router
  -> confidence and uncertainty logic
  -> explainability and reference mapping
  -> JSON response
```

Voice flow:

```text
audio upload or microphone recording
  -> Whisper/faster-whisper transcription
  -> SentiverseAgent text analysis
  -> sentiment, emotion, confidence, reasoning, references
```

## Datasets Used

The latest verified processing run handled five source datasets. Duplicate Excel copies were skipped when a clean CSV equivalent was already available.

| Dataset | Rows Detected | Format Used | Text Column | Sentiment Column | Emotion Column | Domain Column | Status |
|---|---:|---|---|---|---|---|---|
| Daraz Labelled Review Dataset with Sentiments and Features | 3,923 | CSV | `Reviews` | `Sentiment` | none | `Product_ID` | processed |
| RomanUrdu NLP Sentiment Corpus | 134,053 | CSV | `message` | `label` | none | none | processed |
| RU-EN Emotion Dataset | 20,000 | CSV | `Tweets` | none | `Level 2` | none | processed |
| Urdu Tweets Dataset | 1,048,000 | CSV | `Text` | none | `Category` | `Category` | processed |
| train.csv | 2,730 | CSV | `text` | none | `emotion` | `source` | processed |

The source CSV files are now kept in one clean location:

```text
data_sources/
```

Metadata and references are kept through:

```text
datasets/metadata/dataset_inventory.csv
datasets/references/dataset_references.json
datasets/metadata/dataset_references.json
```

## Final Dataset

Final unified dataset:

```text
datasets/final_dataset.csv
```

Verified rows:

```text
1,006,774 rows
```

The processing pipeline detected 7 candidate data files, processed 5 source datasets, skipped 2 duplicate Excel sources, and removed 201,253 duplicate normalized rows.

Final schema:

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

Every row keeps traceability through:

```text
source_dataset
original_file
dataset_reference
source_type
```

This is important because the system can explain which datasets contributed to the training data and can return source references during prediction.

## Dataset Distribution

Latest cached dataset summary:

| Item | Value |
|---|---:|
| Total rows | 1,006,774 |
| Training split rows | 78,919 |
| Validation split rows | 16,911 |
| Test split rows | 16,912 |

Source distribution after cleaning and duplicate removal:

| Source | Rows |
|---|---:|
| Urdu Tweets Dataset | 874,233 |
| RomanUrdu NLP Sentiment Corpus | 108,890 |
| RU EN Emotion Dataset | 19,721 |
| Daraz Labelled Review Dataset With Sentiments And Features | 3,852 |
| Train | 78 |

Language distribution:

| Language | Rows |
|---|---:|
| urdu_english_code_switched | 463,487 |
| urdu | 410,639 |
| unknown | 65,323 |
| roman_urdu | 47,410 |
| roman_urdu_english_code_switched | 10,695 |
| english | 9,142 |
| hi | 39 |
| en | 39 |

Script distribution:

| Script | Rows |
|---|---:|
| mixed | 463,487 |
| urdu | 410,639 |
| latin | 132,490 |
| unknown | 158 |

Sentiment distribution:

| Sentiment | Rows |
|---|---:|
| unknown | 894,032 |
| negative | 45,042 |
| neutral | 37,454 |
| positive | 30,246 |

The large `unknown` sentiment count is expected because several source datasets are emotion datasets rather than sentiment-labeled datasets.

Top emotion labels:

| Emotion | Rows |
|---|---:|
| unknown | 512,333 |
| joy | 341,451 |
| joy , joy | 46,796 |
| sadness | 39,833 |
| disgust , | 13,930 |
| joy', 'joy | 13,060 |
| neutral | 11,499 |
| anger | 6,028 |

Some emotion labels still reflect source-dataset formatting and should be harmonized in future work.

## Data Cleaning

Cleaning is implemented in:

```text
src/preprocessing/cleaner.py
```

The cleaner performs:

- HTML unescaping.
- HTML tag removal.
- URL replacement with `URL_TOKEN`.
- Username replacement with `USER_TOKEN`.
- Emoji replacement with semantic tokens.
- Removal of useless symbols.
- Preservation of meaningful punctuation such as `!`, `?`, `.`, comma, colon, semicolon, apostrophe, and hyphen.
- Repeated character normalization.
- Corrupted text filtering.
- Very short/empty row removal.

The corruption check removes text where control characters or replacement characters make up too much of the visible content.

## Urdu and Roman Urdu Normalization

Normalization is implemented in:

```text
src/preprocessing/normalizer.py
src/preprocessing/transliteration.py
```

Urdu normalization includes:

- Unicode NFKC normalization.
- Urdu variant replacement.
- Diacritic removal.
- Normalized Urdu character handling.

Roman Urdu normalization examples:

```text
achaa / achi / achii -> acha
bohaaat / bohat / bht -> bohat
khrab / khraab -> kharab
nhi / ni / nai -> nahi
zbrdst / zabardast -> zabardast
bakwaas -> bakwas
bekaar -> bekar
mehanga / mahenga -> mehnga
sahe -> sahi
thek -> theek
```

This is useful because Roman Urdu is often written informally with many spelling variations.

## Language, Script, and Code-Switch Detection

Language detection is implemented in:

```text
src/preprocessing/language_detector.py
```

The system detects:

- `urdu`
- `roman_urdu`
- `english`
- `urdu_english_code_switched`
- `roman_urdu_english_code_switched`
- `unknown`

Script labels:

- `urdu`
- `latin`
- `mixed`
- `unknown`

Code-switching is detected when the language label includes `code_switched` or when the text contains both Urdu and Latin scripts.

## Emoji Handling

Emoji handling is implemented in:

```text
src/preprocessing/emoji_handler.py
```

Emoji tokens are mapped into semantic features:

```text
positive_emoji
anger_emoji
sadness_emoji
sarcasm_emoji
surprise_emoji
fear_emoji
```

The final feature table includes emoji counts such as:

```text
positive_emoji_count
anger_emoji_count
sadness_emoji_count
sarcasm_emoji_count
```

## Feature Engineering

Feature engineering is implemented in:

```text
src/feature_engineering/
```

Main files:

```text
code_switch_features.py
emotion_features.py
explainability_features.py
feature_pipeline.py
lexical_features.py
```

Generated feature file:

```text
datasets/features/features.csv
```

Verified feature artifact:

```text
1,006,774 rows
55 total columns
```

The feature file contains 4 metadata/label/source columns plus 51 engineered signal columns.

Feature columns:

```text
id
sentiment
emotion
source_dataset
char_count
word_count
unique_word_count
avg_word_length
lexical_diversity
negation_count
intensifier_count
complaint_keyword_count
appreciation_keyword_count
uncertainty_indicator_count
sarcasm_indicator_count
exclamation_count
question_count
punctuation_intensity
question_density
repeated_character_score
matched_urdu_positive_count
matched_urdu_negative_count
urdu_sentiment_score
roman_positive_count
roman_negative_count
negation_adjusted_sentiment_score
uncertainty_score
anger_intensity
sadness_intensity
joy_intensity
fear_intensity
emotion_intensity
frustration_score
latin_token_count
urdu_token_count
urdu_token_ratio
code_switch_ratio
has_urdu_script
has_latin_script
code_switch_flag_feature
mixed_sentiment_flag
matched_positive_count
matched_negative_count
matched_negation_count
matched_uncertainty_count
has_reasonable_signal
positive_emoji_count
anger_emoji_count
sadness_emoji_count
sarcasm_emoji_count
sentiment_polarity_score
confidence_signal_strength
reference_signal_score
lexicon_margin
needs_transformer_flag
```

Feature groups:

- Lexical: character count, word count, unique words, average word length, lexical diversity.
- Urdu: Urdu positive/negative matches, Urdu sentiment score, Urdu token count, Urdu token ratio, Urdu script flag.
- Roman Urdu: Roman Urdu positive and negative lexical matches.
- Code-switching: code-switch ratio, mixed-script flags, mixed sentiment flags.
- Sentiment and emotion: polarity, negation-adjusted score, anger, sadness, joy, fear, frustration, emotion intensity.
- Confidence and explainability: uncertainty counts, matched sentiment terms, confidence signal strength, reference signal score.
- Emoji and punctuation: exclamation/question counts, punctuation intensity, emoji counts.

## Dataset Processing Pipeline

Main script:

```text
scripts/process_datasets.py
```

Pipeline steps:

1. Recursively search the workspace for candidate dataset files.
2. Ignore generated folders such as `datasets`, `.venv`, `node_modules`, `__pycache__`, `visuals`, `reports`, and `models`.
3. Detect duplicate dataset sources.
4. Prefer clean CSV copies over duplicate Excel copies.
5. Read CSV/Excel/other supported dataset formats.
6. Detect schema columns for text, sentiment, emotion, language, and domain.
7. Clean text.
8. Normalize Urdu and Roman Urdu text.
9. Detect language and script.
10. Detect code-switching.
11. Normalize sentiment labels into `positive`, `negative`, `neutral`, or `unknown`.
12. Normalize some emotion aliases, such as `happy` to `joy` and `sad` to `sadness`.
13. Add traceability fields.
14. Remove duplicate rows using normalized text plus sentiment and emotion.
15. Write cleaned, normalized, merged, and final datasets.
16. Build feature frame.
17. Split labeled sentiment data into train, validation, and test files.
18. Write dataset reports and cached dashboard summaries.

Default processing now uses a source fingerprint manifest:

```text
datasets/metadata/processing_manifest.json
```

If the raw files have not changed, the script reuses existing processed outputs and regenerates summary caches quickly.

Force a full rebuild:

```powershell
.venv\Scripts\python.exe scripts\process_datasets.py --force
```

Run cached mode:

```powershell
.venv\Scripts\python.exe scripts\process_datasets.py
```

## Generated Dataset Files

| File | Purpose |
|---|---|
| `datasets/final_dataset.csv` | Final unified master dataset |
| `datasets/final_sota_clean_dataset.csv` | Current high-quality conflict-free labeled dataset |
| `datasets/features/sota_clean_features.csv` | Current SOTA feature-engineered dataset |
| `datasets/splits/train_sota_clean.csv` | Current SOTA training split |
| `datasets/splits/validation_sota_clean.csv` | Current SOTA validation split |
| `datasets/splits/test_sota_clean.csv` | Current SOTA test split |
| `datasets/metadata/dataset_inventory.csv` | Dataset scan and schema metadata |
| `datasets/metadata/dataset_summary.json` | Cached dataset summary |
| `datasets/metadata/feature_summary.json` | Cached feature summary |
| `datasets/metadata/dashboard_data.json` | Cached dashboard data |
| `datasets/metadata/model_metrics.json` | Cached combined model metrics |
| `datasets/references/dataset_references.json` | Dataset source reference metadata |

## Models Trained

Model training is implemented in:

```text
src/models/baseline_models.py
scripts/train_baselines.py
scripts/train_mlp.py
```

Saved models are in:

```text
models/baseline/
```

Current saved model artifacts:

```text
ensemble_voting_hybrid.joblib
gradient_boosting_engineered_features.joblib
linear_svm_hybrid.joblib
linear_svm_sentiment.joblib
logistic_regression_hybrid.joblib
logistic_regression_sentiment.joblib
mlp_neural_network.joblib
naive_bayes_hybrid.joblib
random_forest_hybrid.joblib
random_forest_sentiment.joblib
```

The main verified models use a hybrid feature space:

```text
TF-IDF text vectors
+ engineered Urdu/Roman Urdu/code-switch/emotion/confidence features
```

Classical models:

- Logistic Regression Hybrid
- Linear SVM Hybrid
- Naive Bayes Hybrid
- Random Forest Hybrid
- Ensemble Voting Hybrid
- Gradient Boosting on engineered features

Neural model:

- MLP Neural Network using the same hybrid feature space

## Model Accuracy and F1

Latest verified SOTA clean metrics on the stricter conflict-free labeled test split:

| Model | Accuracy | Macro F1 | Urdu-only Accuracy | Roman Urdu Accuracy | Code-switched Accuracy |
|---|---:|---:|---:|---:|---:|
| SOTA Voting Word+Char | 0.7883 | 0.7851 | 0.3333 | 0.7770 | 0.7930 |
| SOTA Logistic Word+Char | 0.7867 | 0.7837 | 0.3333 | 0.7764 | 0.7964 |
| SOTA Linear SVM Word+Char | 0.7829 | 0.7794 | 0.3333 | 0.7712 | 0.7839 |
| SOTA SGD Modified Huber | 0.7748 | 0.7694 | 0.0000 | 0.7603 | 0.7624 |
| SOTA Extra Trees Word+Char | 0.7456 | 0.7442 | 0.3333 | 0.7261 | 0.7353 |
| SOTA Complement NB Word+Char | 0.7443 | 0.7402 | 0.3333 | 0.7273 | 0.7217 |
| SOTA MLP Word+Char | 0.7297 | 0.7276 | 0.3333 | 0.7265 | 0.7353 |
| SOTA Gradient Boosting Features | 0.5828 | 0.5679 | 0.3333 | 0.6072 | 0.6131 |

Previous labeled-data hybrid metrics:

| Model | Accuracy | Precision Macro | Recall Macro | Macro F1 | Urdu-only Accuracy | Roman-only Accuracy | Code-switched Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression Hybrid | 0.7330 | 0.7306 | 0.7321 | 0.7308 | 0.7500 | 0.7242 | 0.7208 |
| Linear SVM Hybrid | 0.7235 | 0.7204 | 0.7202 | 0.7202 | 0.7500 | 0.7123 | 0.7072 |
| Naive Bayes Hybrid | 0.7134 | 0.7138 | 0.7060 | 0.7090 | 0.7500 | 0.7013 | 0.7150 |
| Ensemble Voting Hybrid | 0.7249 | 0.7278 | 0.7191 | 0.7216 | 0.7500 | 0.7197 | 0.7072 |
| Random Forest Hybrid | 0.6314 | 0.6624 | 0.6304 | 0.6282 | 0.2500 | 0.6497 | 0.6284 |
| Gradient Boosting Engineered Features | 0.5681 | 0.5809 | 0.5537 | 0.5535 | 0.5000 | 0.5992 | 0.5652 |
| MLP Neural Network | 0.6866 | not stored | not stored | 0.6840 | 0.5000 | 0.6813 | 0.6641 |

Best verified trained model:

```text
sota_voting_word_char
```

Best verified accuracy:

```text
0.7883
```

Best verified macro F1:

```text
0.7851
```

## Classification Labels

Sentiment models classify:

```text
negative
neutral
positive
```

Emotion is inferred through engineered intensity features and source emotion labels. Runtime emotion output can include:

```text
anger
sadness
joy
fear
frustration
neutral
```

## Transformer and Pretrained Models

Transformer integration is implemented in:

```text
src/models/transformer_model.py
scripts/download_pretrained_models.py
```

Configured pretrained models:

| Role | Model |
|---|---|
| Runtime sentiment transformer | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Fine-tuning base | `xlm-roberta-base` |
| Backup multilingual model | `google-bert/bert-base-multilingual-cased` |
| Whisper config role | `openai/whisper-base` |

Local pretrained folders currently present:

```text
models/pretrained/cardiffnlp__twitter-xlm-roberta-base-sentiment/
models/pretrained/xlm-roberta-base/
```

The Cardiff XLM-R sentiment model is cached locally with:

```text
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

The `xlm-roberta-base` folder exists but was not fully verified as a complete local fine-tuned model in the current run. Runtime fallback logic is designed so the backend does not crash when transformer or Whisper artifacts are unavailable.

Transformer inference:

- Used for Urdu, mixed-script, code-switched, or uncertain input when Auto Best Model selects it and the model is loadable.
- Falls back to classical Logistic Regression or lexicon fallback when unavailable.

Transformer fine-tuning command:

```powershell
.venv\Scripts\python.exe -m src.models.transformer_model --dataset datasets/final_dataset.csv --output-dir models/transformer --label-col sentiment --sample-size 1200 --epochs 1
```

The command is CPU-safe for verification. A stronger result would use GPU, larger sample size, and more epochs.

## Inference and Auto Best Model Routing

Runtime inference is implemented in:

```text
src/models/inference_engine.py
```

Supported model choices from the API/frontend:

```text
auto
logistic_regression
svm
random_forest
naive_bayes
neural_network
xlm_roberta
transformer
```

Auto routing behavior:

- For normal text, the system prefers the trained classical route, especially Logistic Regression Hybrid.
- For Urdu script, mixed script, code-switched text, or uncertain text, Auto Best Model attempts transformer inference.
- If transformer inference is unavailable, it falls back to the trained classical model.
- If no trained model is available, it falls back to lexicon polarity features.

Extra correction logic:

- If negation is detected and polarity evidence is clear, a negation-scope override can adjust the sentiment.
- If the model predicts neutral but lexicon polarity is strong, the prediction can be reconsidered as positive or negative.

## Confidence and Uncertainty

Confidence logic is implemented in:

```text
src/models/confidence_engine.py
src/agentic_ai/uncertainty_handler.py
```

Confidence labels:

```text
high   score >= 0.80
medium score >= 0.55
low    score < 0.55
```

Confidence uses:

- Model probability or model margin when available.
- Confidence signal strength from features.
- Emotion intensity.
- Urdu positive/negative matches.
- Uncertainty indicators.

Uncertainty reasons can include:

- Low model/heuristic confidence.
- Uncertainty terms detected.
- Weak or balanced sentiment evidence.
- Neutral prediction conflicting with Urdu lexicon evidence.
- Code-switched language increasing ambiguity.

Agent decision types:

```text
DIRECT
REQUERY
HUMAN_REVIEW
```

`DIRECT` means confidence is strong and no major uncertainty reason was found. `REQUERY` means the agent attempts a second route, usually transformer, for correction. `HUMAN_REVIEW` means the output is too uncertain for high trust.

## Agentic AI Layer

Agent code is in:

```text
src/agentic_ai/
```

Main files:

```text
agent_core.py
reasoning_engine.py
self_correction.py
uncertainty_handler.py
context_augmenter.py
```

The `SentiverseAgent` workflow:

1. Receive text and selected model.
2. Run inference through `InferenceEngine`.
3. Determine decision type.
4. If needed, retry through transformer route.
5. Apply self-correction when retry result is better.
6. Generate uncertainty reasons.
7. Build reasoning chain.
8. Extract matched words.
9. Attach dataset reference sources.
10. Attach similar learned examples.

Example output fields:

```text
text
cleaned_text
normalized_text
language
script
code_switch_flag
sentiment
emotion
confidence
confidence_label
model_used
routing_reason
features
decision_type
uncertainty_reasons
reasoning_chain
matched_words
uncertainty
reference_sources
similar_examples
processing_time_ms
```

## Explainable AI

Explainability code is in:

```text
src/explainability/
```

Main files:

```text
prediction_explainer.py
reasoning_chain.py
reference_mapper.py
```

The system explains:

- Detected language and script.
- Sentiment evidence score.
- Emotion selected from intensity features.
- Confidence label and score.
- Matched positive terms.
- Matched negative terms.
- Matched negations.
- Matched uncertainty terms.
- Dataset reference sources.
- Similar learned examples from the final dataset.

Reference mapping uses:

```text
datasets/metadata/dataset_inventory.csv
datasets/final_dataset.csv
```

For speed, reference sources and the first 5000 similar-example candidates are cached in memory.

## Voice Support

Voice code is in:

```text
src/voice/
```

Main files:

```text
audio_handler.py
speech_pipeline.py
whisper_engine.py
```

Voice workflow:

```text
audio file or microphone recording
  -> faster-whisper transcription
  -> text normalization and analysis
  -> sentiment/emotion/confidence/explanation response
```

The project uses:

```text
faster-whisper
```

The default voice model size is reported as `base` in verification. Heavy speech emotion modeling was not added; voice is used for transcription, then the existing multilingual text-analysis pipeline handles sentiment and emotion.

## Backend API

Backend code:

```text
app/backend/api.py
app/backend/services.py
app/backend/schemas/analysis.py
```

Start backend:

```powershell
.venv\Scripts\python.exe -m uvicorn app.backend.api:app --host 127.0.0.1 --port 8000
```

Base URL:

```text
http://127.0.0.1:8000
```

Endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend health check |
| POST | `/analyze-text` | Analyze one text input |
| POST | `/analyze-voice` | Upload audio and analyze transcription |
| POST | `/analyze-csv` | Analyze CSV preview/batch |
| GET | `/dashboard-data` | Cached dashboard distributions |
| GET | `/model-metrics` | Cached model metrics |
| GET | `/dataset-summary` | Cached dataset summary |
| GET | `/feature-summary` | Cached feature summary |
| GET | `/privacy-info` | Dataset/model/privacy transparency notes |

The API includes timing middleware and returns:

```text
X-Processing-Time-ms
```

in response headers.

Text analysis request example:

```json
{
  "text": "delivery bohat slow thi aur product kharab tha",
  "model": "auto"
}
```

Expected behavior:

- Negative sentiment.
- Frustration emotion.
- Roman Urdu/English code-switch detection.
- Confidence score and label.
- Decision type such as `REQUERY` when ambiguity exists.
- Reasoning chain and matched words.
- Dataset references and similar examples.

CSV analysis supports:

```text
limit
preview
```

Example:

```text
/analyze-csv?limit=1000&preview=20
```

## Electron Frontend

Frontend code:

```text
app/electron/
```

Main files:

```text
package.json
preload.js
renderer/index.html
renderer/style.css
renderer/app.js
```

Start Electron:

```powershell
npm --prefix app\electron start
```

If Electron starts as Node and throws `app.whenReady()` errors, clear this environment variable:

```powershell
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
npm --prefix app\electron start
```

Frontend pages:

- Home
- Text Analysis
- Voice Analysis
- CSV Upload
- Dashboard
- Our Training Models
- Explainability
- Dataset & Privacy
- About

Frontend features:

- Dark/light theme toggle.
- Quick text analysis.
- Model dropdown.
- Voice file upload.
- Live microphone recording.
- Browser speech-recognition fallback when available.
- CSV preview analysis.
- Plotly dashboard charts.
- Model performance cards.
- Expandable reasoning, matched words, references, and examples.
- Local recent-analysis storage through `localStorage`.
- Dashboard refresh and recent prediction trend.

## Dashboard and Visuals

Generated visuals are in:

```text
visuals/
```

Dataset-analysis visuals:

```text
visuals/dataset_analysis/dataset_distribution.png
visuals/dataset_analysis/language_distribution.png
visuals/dataset_analysis/sentiment_distribution.png
visuals/dataset_analysis/emotion_distribution.png
visuals/dataset_analysis/code_switching_analysis.png
```

Model-analysis visuals:

```text
visuals/model_analysis/logistic_regression_hybrid_confusion_matrix.png
visuals/model_analysis/linear_svm_hybrid_confusion_matrix.png
visuals/model_analysis/naive_bayes_hybrid_confusion_matrix.png
visuals/model_analysis/random_forest_hybrid_confusion_matrix.png
visuals/model_analysis/ensemble_voting_hybrid_confusion_matrix.png
visuals/model_analysis/gradient_boosting_engineered_features_confusion_matrix.png
visuals/model_analysis/confidence_distribution.png
```

Regenerate visuals:

```powershell
.venv\Scripts\python.exe scripts\generate_visuals.py
```

## Performance Optimizations

The project was optimized so dashboard endpoints do not read million-row CSV files on every request.

Cached summary files:

```text
datasets/metadata/dataset_summary.json
datasets/metadata/feature_summary.json
datasets/metadata/dashboard_data.json
datasets/metadata/model_metrics.json
datasets/metadata/dataset_references.json
```

Generate caches:

```powershell
.venv\Scripts\python.exe scripts\generate_summary_cache.py
```

Verified cached endpoint timings:

| Endpoint | Backend Processing Time |
|---|---:|
| `/dashboard-data` | 0.88 ms |
| `/dataset-summary` | 0.67 ms |
| `/feature-summary` | 0.51 ms |
| `/model-metrics` | 0.68 ms |

Text analysis timing:

- First classical request can take about 16.4 seconds because the model is lazy-loaded from disk.
- Warm classical request after loading was verified around 78.27 ms.
- Transformer and Whisper first use can also be slower because large objects load lazily.

## Reports

Generated reports:

```text
reports/architecture.md
reports/completion_checklist.md
reports/dataset_rescan_report.md
reports/experimental_results.md
reports/final_testing_report.md
reports/future_work.md
reports/methodology.md
reports/model_training_report.md
reports/neural_network_report.md
reports/performance_optimization_report.md
reports/runtime_verification.md
reports/split_report.md
reports/technical_report.md
reports/transformer_training_report.md
```

Useful reports:

- `architecture.md`: system architecture and runtime flow.
- `technical_report.md`: overall project technical summary.
- `methodology.md`: project methodology.
- `experimental_results.md`: dataset, feature, model, transformer, and app results.
- `model_training_report.md`: model comparison and classification reports.
- `neural_network_report.md`: MLP details.
- `runtime_verification.md`: commands executed and verified artifacts.
- `performance_optimization_report.md`: speed and caching improvements.
- `final_testing_report.md`: final validation of data, model, API, and frontend.
- `completion_checklist.md`: completed project tasks.

Notebook:

```text
notebooks/sentiverse_full_project.ipynb
```

## Installation

Use the project virtual environment if it already exists:

```powershell
cd "c:\Users\burha\OneDrive\Desktop\ass\ml project\SentiVerse-AI"
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `.venv` does not exist, create it:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install Electron dependencies:

```powershell
npm --prefix app\electron install
```

Important runtime note: the verified environment used `.venv\Scripts\python.exe`. The base Windows `python` command may point to a different Python installation without the required packages.

## How To Run the Full Project

From the project root:

```powershell
cd "c:\Users\burha\OneDrive\Desktop\ass\ml project\SentiVerse-AI"
```

Start backend:

```powershell
.venv\Scripts\python.exe -m uvicorn app.backend.api:app --host 127.0.0.1 --port 8000
```

Open health check:

```text
http://127.0.0.1:8000/health
```

Start desktop app:

```powershell
npm --prefix app\electron start
```

Regenerate cached dashboard summaries:

```powershell
.venv\Scripts\python.exe scripts\generate_summary_cache.py
```

Process datasets in cached mode:

```powershell
.venv\Scripts\python.exe scripts\process_datasets.py
```

Force full dataset rebuild:

```powershell
.venv\Scripts\python.exe scripts\process_datasets.py --force
```

Retrain classical baselines:

```powershell
.venv\Scripts\python.exe scripts\train_baselines.py
```

Train MLP:

```powershell
.venv\Scripts\python.exe scripts\train_mlp.py
```

Download pretrained transformer artifacts:

```powershell
.venv\Scripts\python.exe scripts\download_pretrained_models.py
```

Regenerate visuals:

```powershell
.venv\Scripts\python.exe scripts\generate_visuals.py
```

## Python Dependencies

Declared in `requirements.txt`:

```text
fastapi
uvicorn[standard]
python-multipart
pandas
openpyxl
pyarrow
scikit-learn
joblib
matplotlib
seaborn
plotly
torch
transformers
datasets
accelerate
faster-whisper
```

## JavaScript Dependencies

Declared in `app/electron/package.json`:

```text
electron
plotly.js-dist-min
```

## Verification Summary

Verified on 2026-05-18:

- Dataset processing completed.
- Final dataset has 1,006,774 rows.
- Feature file has 1,006,774 rows and 55 columns.
- Train/validation/test splits were generated.
- Classical models were trained and saved.
- MLP model was trained and saved.
- Cardiff XLM-R sentiment model was downloaded locally.
- FastAPI import and endpoints were verified.
- Electron package was callable.
- Voice module import succeeded.

Verified on 2026-05-19:

- Cached summary generation was added.
- Dataset processing gained fingerprint-based cached mode.
- Summary endpoints were optimized with cached JSON and `lru_cache`.
- Model, transformer, Whisper, and reference lookup use lazy loading/caching.
- Electron dashboard and frontend pages were improved with live charts and cached data loading.

## Known Limitations

- Full fine-tuned transformer checkpoints are not yet the main verified model; the current best verified trained model is `sota_voting_word_char`.
- Some emotion labels still need stronger harmonization because source datasets use inconsistent labels and formatting.
- Confidence is an estimated signal, not a mathematical guarantee of correctness.
- Similar example retrieval uses lightweight word overlap over cached examples, not vector search.
- First request to a lazy-loaded model is slower than warm requests.
- Full async background CSV job processing is not implemented; current CSV route is optimized for preview/batch analysis.
- Human review queue UI is not fully implemented even though the agent can output `HUMAN_REVIEW`.
- Authentication, deployment, Docker, and production database storage are not included.

## Recommended Future Improvements

1. Fine-tune XLM-RoBERTa or multilingual BERT on the full labeled dataset using GPU.
2. Harmonize emotion labels into a fixed taxonomy such as `joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `frustration`, and `neutral`.
3. Add calibrated probabilities with temperature scaling or validation-set calibration.
4. Replace lightweight similar-example matching with FAISS or ChromaDB vector search.
5. Add a human review queue for uncertain predictions.
6. Store analysis history in SQLite instead of only localStorage/CSV artifacts.
7. Add authentication and deployment packaging.
8. Add more notebook explanation, screenshots, and dashboard assets for presentation.

## Final Project Summary

SentiVerse AI is a complete multilingual sentiment and emotion analysis system. It processes Urdu, Roman Urdu, English, and code-switched data from multiple datasets; cleans and normalizes text; preserves dataset traceability; builds 55-column feature artifacts; trains hybrid ML and neural models; integrates local transformer inference and fallback routing; exposes explainable agentic predictions through FastAPI; supports voice transcription through faster-whisper; and provides an Electron dashboard for text, voice, CSV, model metrics, dataset transparency, and visual analytics.

The strongest verified trained model is `sota_voting_word_char` with `0.7883` accuracy and `0.7851` macro F1 after stricter conflict removal and word+character TF-IDF training. The project is runnable locally, and the main remaining research upgrade for pushing toward 90% is GPU-based XLM-RoBERTa fine-tuning plus stronger label cleanup.
