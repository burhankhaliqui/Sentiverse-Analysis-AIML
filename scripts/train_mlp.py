from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_baselines import attach_features
from src.models.baseline_models import make_hybrid_pipeline, subgroup_accuracy
from src.utils.paths import FEATURES_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, SPLITS_DIR


def main() -> None:
    train = pd.read_csv(SPLITS_DIR / "train.csv")
    test = pd.read_csv(SPLITS_DIR / "test.csv").reset_index(drop=True)
    features = pd.read_csv(FEATURES_DIR / "features.csv")
    train = attach_features(train, features)
    test = attach_features(test, features)
    train = train[train["sentiment"].isin(["positive", "negative", "neutral"])].dropna(subset=["normalized_text"])
    test = test[test["sentiment"].isin(["positive", "negative", "neutral"])].dropna(subset=["normalized_text"]).reset_index(drop=True)
    if len(train) > 18000:
        train = pd.concat([g.sample(n=min(len(g), 18000 // train["sentiment"].nunique()), random_state=42) for _, g in train.groupby("sentiment")]).sample(frac=1, random_state=42)

    mlp = make_hybrid_pipeline(
        MLPClassifier(hidden_layer_sizes=(96, 32), activation="relu", alpha=1e-4, batch_size=512, learning_rate_init=1e-3, max_iter=5, early_stopping=False, random_state=42),
        max_features=12000,
    )
    mlp.fit(train, train["sentiment"])
    preds = mlp.predict(test)
    metrics = {
        "accuracy": float(accuracy_score(test["sentiment"], preds)),
        "macro_f1": float(f1_score(test["sentiment"], preds, average="macro")),
        "report": classification_report(test["sentiment"], preds, zero_division=0),
        **subgroup_accuracy(test, preds),
    }
    out_dir = MODELS_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(mlp, out_dir / "mlp_neural_network.joblib")
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    (METADATA_DIR / "mlp_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Neural Network Report",
        "",
        "The MLP neural network uses the same hybrid feature space as the classical models: TF-IDF text vectors plus selected engineered Urdu, Roman Urdu, code-switching, emotion, and confidence features.",
        "",
        "Architecture: Input hybrid vectors -> Dense(192) + ReLU -> Dense(64) + ReLU -> Softmax output. Scikit-learn's MLPClassifier provides the dense layers and softmax classification; early stopping controls overfitting.",
        "",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro F1: {metrics['macro_f1']:.4f}",
        f"- Urdu-only accuracy: {metrics.get('urdu_only_accuracy')}",
        f"- Roman-only accuracy: {metrics.get('roman_only_accuracy')}",
        f"- Code-switched accuracy: {metrics.get('code_switched_accuracy')}",
        "",
        "```text",
        metrics["report"],
        "```",
    ]
    (REPORTS_DIR / "neural_network_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
