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
