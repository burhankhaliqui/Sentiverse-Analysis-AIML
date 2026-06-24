# SOTA Clean Training Report

This pass creates a stricter high-quality sentiment dataset, removes label conflicts and duplicate normalized text, then trains stronger word+character TF-IDF models for Roman Urdu and multilingual sentiment classification.

## Hardware

PyTorch in this environment is CPU-only, so full XLM-R fine-tuning was not run here. The recommended transformer fine-tuning command is included at the end of this report.

## Cleaning Summary

| Metric | Count |
|---|---:|
| input_rows | 112742 |
| after_sentiment_filter | 112742 |
| removed_invalid_sentiment | 0 |
| after_text_quality_filter | 111988 |
| removed_text_quality | 754 |
| conflicting_texts | 3922 |
| conflicting_rows_removed | 7888 |
| duplicate_same_label_rows_removed | 0 |
| final_rows | 104100 |

## Final SOTA Clean Sentiment Distribution

| Sentiment | Rows |
|---|---:|
| negative | 42363 |
| neutral | 34155 |
| positive | 27582 |

## Best New Model

`sota_voting_word_char` reached accuracy `0.7883` and macro F1 `0.7851`.

## SOTA Clean Model Metrics

| Model | Accuracy | Macro F1 | Urdu-only Acc | Roman Urdu Acc | Code-switched Acc |
|---|---:|---:|---:|---:|---:|
| sota_voting_word_char | 0.7883 | 0.7851 | 0.3333 | 0.7770 | 0.7930 |
| sota_logistic_word_char | 0.7869 | 0.7838 | 0.3333 | 0.7764 | 0.7964 |
| sota_linear_svm_word_char | 0.7829 | 0.7794 | 0.3333 | 0.7712 | 0.7839 |
| sota_sgd_modified_huber | 0.7748 | 0.7694 | 0.0000 | 0.7603 | 0.7624 |
| sota_extra_trees_word_char | 0.7456 | 0.7442 | 0.3333 | 0.7261 | 0.7353 |
| sota_complement_nb_word_char | 0.7443 | 0.7402 | 0.3333 | 0.7273 | 0.7217 |
| sota_mlp_word_char | 0.7297 | 0.7276 | 0.3333 | 0.7265 | 0.7353 |
| sota_gradient_boosting_features | 0.5828 | 0.5679 | 0.3333 | 0.6072 | 0.6131 |

## Previous Best Comparison

| Run | Best Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Original hybrid run | logistic_regression_hybrid | 0.7330 | 0.7308 |
| Clean labeled run | logistic_regression_hybrid | 0.7346 | 0.7324 |
| SOTA clean run | sota_voting_word_char | 0.7883 | 0.7851 |

## Generated Files

- `datasets/final_sota_clean_dataset.csv`
- `datasets/features/sota_clean_features.csv`
- `datasets/splits/train_sota_clean.csv`
- `datasets/splits/validation_sota_clean.csv`
- `datasets/splits/test_sota_clean.csv`
- `datasets/metadata/sota_clean_stats.json`
- `datasets/metadata/sota_clean_model_metrics.json`
- `models/sota_clean/*.joblib`

## 90 Percent Accuracy Reality Check

The classical word+character models are stronger and more efficient for this CPU environment, but 90% accuracy normally requires fine-tuning a transformer on clean labels. Use GPU for this command:

```powershell
.venv\Scripts\python.exe -m src.models.transformer_model --dataset datasets/final_sota_clean_dataset.csv --output-dir models/transformer_sota --label-col sentiment --model-name xlm-roberta-base --sample-size 0 --epochs 4
```
