# Model Training Report

Hybrid models combine TF-IDF text features with selected engineered linguistic, Urdu, Roman Urdu, code-switching, emotion, and confidence features.

## Compared Models

| Model | Accuracy | Precision Macro | Recall Macro | Macro F1 | Urdu-only Acc | Roman-only Acc | Code-switched Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression_hybrid | 0.7330 | 0.7306 | 0.7321 | 0.7308 | 0.75 | 0.7241623825562844 | 0.7208171206225681 |
| linear_svm_hybrid | 0.7235 | 0.7204 | 0.7202 | 0.7202 | 0.75 | 0.7122850558411629 | 0.7071984435797666 |
| naive_bayes_hybrid | 0.7134 | 0.7138 | 0.7060 | 0.7090 | 0.75 | 0.701294096791349 | 0.7149805447470817 |
| random_forest_hybrid | 0.6314 | 0.6624 | 0.6304 | 0.6282 | 0.25 | 0.6497074986704485 | 0.6284046692607004 |
| ensemble_voting_hybrid | 0.7249 | 0.7278 | 0.7191 | 0.7216 | 0.75 | 0.7197305442297465 | 0.7071984435797666 |
| gradient_boosting_engineered_features | 0.5681 | 0.5809 | 0.5537 | 0.5535 | 0.5 | 0.599184541747917 | 0.5651750972762646 |

Best model by macro F1: `logistic_regression_hybrid` with macro F1 `0.7308`.

## Selected Engineered Features

```text
word_count
avg_word_length
lexical_diversity
negation_count
intensifier_count
complaint_keyword_count
appreciation_keyword_count
uncertainty_indicator_count
sarcasm_indicator_count
punctuation_intensity
repeated_character_score
anger_intensity
sadness_intensity
joy_intensity
emotion_intensity
frustration_score
urdu_token_count
urdu_token_ratio
code_switch_ratio
matched_urdu_positive_count
matched_urdu_negative_count
urdu_sentiment_score
roman_positive_count
roman_negative_count
sentiment_polarity_score
confidence_signal_strength
uncertainty_score
```

## Full Classification Reports

### logistic_regression_hybrid

```text
              precision    recall  f1-score   support

    negative       0.80      0.75      0.77      6757
     neutral       0.68      0.72      0.70      5618
    positive       0.72      0.73      0.72      4537

    accuracy                           0.73     16912
   macro avg       0.73      0.73      0.73     16912
weighted avg       0.74      0.73      0.73     16912

```

### linear_svm_hybrid

```text
              precision    recall  f1-score   support

    negative       0.78      0.76      0.77      6757
     neutral       0.67      0.70      0.68      5618
    positive       0.71      0.71      0.71      4537

    accuracy                           0.72     16912
   macro avg       0.72      0.72      0.72     16912
weighted avg       0.72      0.72      0.72     16912

```

### naive_bayes_hybrid

```text
              precision    recall  f1-score   support

    negative       0.75      0.77      0.76      6757
     neutral       0.66      0.69      0.67      5618
    positive       0.74      0.66      0.70      4537

    accuracy                           0.71     16912
   macro avg       0.71      0.71      0.71     16912
weighted avg       0.71      0.71      0.71     16912

```

### random_forest_hybrid

```text
              precision    recall  f1-score   support

    negative       0.77      0.56      0.64      6757
     neutral       0.53      0.80      0.64      5618
    positive       0.69      0.54      0.60      4537

    accuracy                           0.63     16912
   macro avg       0.66      0.63      0.63     16912
weighted avg       0.67      0.63      0.63     16912

```

### ensemble_voting_hybrid

```text
              precision    recall  f1-score   support

    negative       0.77      0.75      0.76      6757
     neutral       0.66      0.74      0.70      5618
    positive       0.75      0.66      0.71      4537

    accuracy                           0.72     16912
   macro avg       0.73      0.72      0.72     16912
weighted avg       0.73      0.72      0.73     16912

```

### gradient_boosting_engineered_features

```text
              precision    recall  f1-score   support

    negative       0.60      0.60      0.60      6757
     neutral       0.52      0.68      0.59      5618
    positive       0.63      0.38      0.47      4537

    accuracy                           0.57     16912
   macro avg       0.58      0.55      0.55     16912
weighted avg       0.58      0.57      0.56     16912

```
