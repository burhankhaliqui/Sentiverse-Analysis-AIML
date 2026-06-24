# Neural Network Report

The MLP neural network uses the same hybrid feature space as the classical models: TF-IDF text vectors plus selected engineered Urdu, Roman Urdu, code-switching, emotion, and confidence features.

Architecture: Input hybrid vectors -> Dense(192) + ReLU -> Dense(64) + ReLU -> Softmax output. Scikit-learn's MLPClassifier provides the dense layers and softmax classification; early stopping controls overfitting.

- Accuracy: 0.6814
- Macro F1: 0.6782
- Urdu-only accuracy: 0.75
- Roman-only accuracy: 0.6739939726998759
- Code-switched accuracy: 0.6702334630350194

```text
              precision    recall  f1-score   support

    negative       0.75      0.71      0.73      6757
     neutral       0.65      0.63      0.64      5618
    positive       0.64      0.71      0.67      4537

    accuracy                           0.68     16912
   macro avg       0.68      0.68      0.68     16912
weighted avg       0.68      0.68      0.68     16912

```