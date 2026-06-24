# Experimental Results

## Dataset Results

The latest rebuild processed five source datasets, including the large Urdu Tweets Dataset. Duplicate source files and duplicate rows were skipped. See `dataset_rescan_report.md` for exact details.

## Feature Results

The rebuilt feature file contains 55 total columns. Feature groups cover lexical, Urdu, Roman Urdu, code-switching, sentiment, emotion, emoji, punctuation, confidence, and explainability.

## Model Results

See `model_training_report.md` for the full model table. The current strongest model is the hybrid Logistic Regression pipeline, which combines TF-IDF and engineered features.

## Transformer Results

Transformer training code is implemented. Full results depend on running `src.models.transformer_model` with an available CPU/GPU budget.

## Application Results

The backend exposes analysis, dashboard, model, dataset, feature, and privacy endpoints. The Electron app includes live microphone recording, audio upload, CSV upload, dashboards, and privacy transparency.
# Verified Results Update

Latest verified run on 2026-05-18:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression Hybrid | 0.7330 | 0.7308 |
| Linear SVM Hybrid | 0.7235 | 0.7202 |
| Naive Bayes Hybrid | 0.7134 | 0.7090 |
| Random Forest Hybrid | 0.6314 | 0.6282 |
| Ensemble Voting Hybrid | 0.7249 | 0.7216 |
| Gradient Boosting Engineered | 0.5681 | 0.5535 |
| MLP Neural Network | 0.6866 | 0.6840 |

The strongest verified trained model is `logistic_regression_hybrid`. Auto Best Model can still route Urdu, multilingual, code-switched, or uncertain inputs to the cached Cardiff XLM-R transformer when available.
