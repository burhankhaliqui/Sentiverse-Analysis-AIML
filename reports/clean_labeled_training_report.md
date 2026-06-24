# Clean Labeled Training Report

This report rebuilds sentiment training artifacts from `datasets/final_dataset.csv` after removing unlabeled or invalid sentiment rows. The original `final_dataset.csv` was not deleted or overwritten.

## Dataset Before and After

| Metric | Count |
|---|---:|
| Original rows | 1006774 |
| Removed unknown/empty/null/invalid sentiment rows | 894032 |
| Remaining labeled rows | 112742 |
| Positive rows | 30246 |
| Negative rows | 45042 |
| Neutral rows | 37454 |

## Final Sentiment Distribution

| Sentiment | Rows |
|---|---:|
| negative | 45042 |
| neutral | 37454 |
| positive | 30246 |

## Clean Emotion Taxonomy

`joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `frustration`, `neutral`, `unknown`

Messy labels such as `joy , joy`, `joy', 'joy`, and `happy` are normalized into `joy`. Unrecognized emotion labels are mapped to `unknown`.

## Old vs New Model Metrics

| Model | Accuracy Before | Accuracy After | Macro F1 Before | Macro F1 After | Urdu-only Acc | Roman Urdu Acc | Code-switched Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression_hybrid | 0.7330 | 0.7346 | 0.7308 | 0.7324 | 0.5000 | 0.7269 | 0.7194 |
| linear_svm_hybrid | 0.7235 | 0.7258 | 0.7202 | 0.7226 | 0.2500 | 0.7148 | 0.7175 |
| naive_bayes_hybrid | 0.7134 | 0.7121 | 0.7090 | 0.7078 | 0.5000 | 0.6998 | 0.7107 |
| random_forest_hybrid | 0.6314 | 0.6407 | 0.6282 | 0.6372 | 0.2500 | 0.6590 | 0.6437 |
| gradient_boosting_engineered_features | 0.5681 | 0.5713 | 0.5535 | 0.5570 | 0.2500 | 0.6050 | 0.5631 |
| mlp_neural_network | 0.6866 | 0.6866 | 0.6840 | 0.6840 | 0.5000 | 0.6813 | 0.6641 |
| ensemble_voting_hybrid | 0.7249 | 0.7266 | 0.7216 | 0.7232 | 0.5000 | 0.7187 | 0.7155 |

Best new labeled model by macro F1: `logistic_regression_hybrid` with macro F1 `0.7324`.

## Generated Files

- `datasets/final_labeled_dataset.csv`
- `datasets/features/labeled_features.csv`
- `datasets/splits/train_labeled.csv`
- `datasets/splits/validation_labeled.csv`
- `datasets/splits/test_labeled.csv`
- `datasets/metadata/labeled_dataset_counts.json`
- `datasets/metadata/labeled_model_metrics.json`
- `models/labeled/*.joblib`

## Note

The previous training scripts already filtered for labeled sentiment rows internally. This workflow makes that quality rule explicit by writing separate clean labeled artifacts and training separate labeled models for easier inspection and reproducibility.
