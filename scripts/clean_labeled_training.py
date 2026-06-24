from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engineering.feature_pipeline import build_feature_frame
from src.models.baseline_models import make_hybrid_pipeline, subgroup_accuracy, train_hybrid_models
from src.utils.paths import DATASETS_DIR, FEATURES_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, SPLITS_DIR


ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}
EMOTION_TAXONOMY = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "frustration", "neutral", "unknown"]
EMOTION_ALIASES = {
    "happy": "joy",
    "happiness": "joy",
    "joy": "joy",
    "love": "joy",
    "sad": "sadness",
    "sadness": "sadness",
    "angry": "anger",
    "anger": "anger",
    "fear": "fear",
    "surprice": "surprise",
    "surprised": "surprise",
    "surprise": "surprise",
    "disgust": "disgust",
    "frustrated": "frustration",
    "frustration": "frustration",
    "neutral": "neutral",
    "unknown": "unknown",
}


def normalize_sentiment(value) -> str:
    text = str(value or "").strip().lower()
    return text if text in ALLOWED_SENTIMENTS else "invalid"


def normalize_emotion(value) -> str:
    text = str(value or "").strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return "unknown"

    # Source files contain values like "joy , joy", "joy', 'joy", and
    # list-looking strings. Extract words and keep the first known taxonomy hit.
    tokens = re.findall(r"[a-z]+", text)
    for token in tokens:
        normalized = EMOTION_ALIASES.get(token)
        if normalized in EMOTION_TAXONOMY:
            return normalized

    for key, normalized in EMOTION_ALIASES.items():
        if key in text and normalized in EMOTION_TAXONOMY:
            return normalized
    return "unknown"


def attach_features(split: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [col for col in ["sentiment", "emotion", "source_dataset"] if col in features.columns]
    return split.merge(features.drop(columns=drop_cols), on="id", how="left")


def load_old_metrics() -> dict:
    baseline_path = METADATA_DIR / "baseline_metrics.json"
    if baseline_path.exists():
        return json.loads(baseline_path.read_text(encoding="utf-8"))
    return {}


def train_labeled_mlp(train: pd.DataFrame, test: pd.DataFrame, model_dir: Path) -> dict:
    train = train[train["sentiment"].isin(ALLOWED_SENTIMENTS)].dropna(subset=["normalized_text"])
    test = test[test["sentiment"].isin(ALLOWED_SENTIMENTS)].dropna(subset=["normalized_text"]).reset_index(drop=True)
    if len(train) > 18000:
        per_class = max(1, 18000 // train["sentiment"].nunique())
        train = pd.concat(
            [group.sample(n=min(len(group), per_class), random_state=42) for _, group in train.groupby("sentiment")]
        ).sample(frac=1, random_state=42)

    model = make_hybrid_pipeline(
        MLPClassifier(
            hidden_layer_sizes=(96, 32),
            activation="relu",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=5,
            early_stopping=False,
            random_state=42,
        ),
        max_features=12000,
    )
    model.fit(train, train["sentiment"])
    preds = model.predict(test)
    metrics = {
        "accuracy": float(accuracy_score(test["sentiment"], preds)),
        "macro_f1": float(f1_score(test["sentiment"], preds, average="macro")),
        "report": classification_report(test["sentiment"], preds, zero_division=0),
        **subgroup_accuracy(test, preds),
    }
    joblib.dump(model, model_dir / "mlp_neural_network_labeled.joblib")
    return metrics


def metric_value(metrics: dict, name: str, key: str):
    value = metrics.get(name, {}).get(key)
    return "" if value is None else value


def fmt(value) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_report(counts: dict, old_metrics: dict, new_metrics: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_order = [
        "logistic_regression_hybrid",
        "linear_svm_hybrid",
        "naive_bayes_hybrid",
        "random_forest_hybrid",
        "gradient_boosting_engineered_features",
        "mlp_neural_network",
        "ensemble_voting_hybrid",
    ]

    lines = [
        "# Clean Labeled Training Report",
        "",
        "This report rebuilds sentiment training artifacts from `datasets/final_dataset.csv` after removing unlabeled or invalid sentiment rows. The original `final_dataset.csv` was not deleted or overwritten.",
        "",
        "## Dataset Before and After",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Original rows | {counts['original_rows']} |",
        f"| Removed unknown/empty/null/invalid sentiment rows | {counts['removed_unknown_rows']} |",
        f"| Remaining labeled rows | {counts['remaining_labeled_rows']} |",
        f"| Positive rows | {counts['positive_count']} |",
        f"| Negative rows | {counts['negative_count']} |",
        f"| Neutral rows | {counts['neutral_count']} |",
        "",
        "## Final Sentiment Distribution",
        "",
        "| Sentiment | Rows |",
        "|---|---:|",
        f"| negative | {counts['negative_count']} |",
        f"| neutral | {counts['neutral_count']} |",
        f"| positive | {counts['positive_count']} |",
        "",
        "## Clean Emotion Taxonomy",
        "",
        ", ".join(f"`{label}`" for label in EMOTION_TAXONOMY),
        "",
        "Messy labels such as `joy , joy`, `joy', 'joy`, and `happy` are normalized into `joy`. Unrecognized emotion labels are mapped to `unknown`.",
        "",
        "## Old vs New Model Metrics",
        "",
        "| Model | Accuracy Before | Accuracy After | Macro F1 Before | Macro F1 After | Urdu-only Acc | Roman Urdu Acc | Code-switched Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in model_order:
        if name not in old_metrics and name not in new_metrics:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    fmt(metric_value(old_metrics, name, "accuracy")),
                    fmt(metric_value(new_metrics, name, "accuracy")),
                    fmt(metric_value(old_metrics, name, "macro_f1")),
                    fmt(metric_value(new_metrics, name, "macro_f1")),
                    fmt(metric_value(new_metrics, name, "urdu_only_accuracy")),
                    fmt(metric_value(new_metrics, name, "roman_only_accuracy")),
                    fmt(metric_value(new_metrics, name, "code_switched_accuracy")),
                ]
            )
            + " |"
        )

    best = max(new_metrics.items(), key=lambda item: item[1].get("macro_f1", 0))
    lines.extend(
        [
            "",
            f"Best new labeled model by macro F1: `{best[0]}` with macro F1 `{best[1].get('macro_f1', 0):.4f}`.",
            "",
            "## Generated Files",
            "",
            "- `datasets/final_labeled_dataset.csv`",
            "- `datasets/features/labeled_features.csv`",
            "- `datasets/splits/train_labeled.csv`",
            "- `datasets/splits/validation_labeled.csv`",
            "- `datasets/splits/test_labeled.csv`",
            "- `datasets/metadata/labeled_dataset_counts.json`",
            "- `datasets/metadata/labeled_model_metrics.json`",
            "- `models/labeled/*.joblib`",
            "",
            "## Note",
            "",
            "The previous training scripts already filtered for labeled sentiment rows internally. This workflow makes that quality rule explicit by writing separate clean labeled artifacts and training separate labeled models for easier inspection and reproducibility.",
        ]
    )
    (REPORTS_DIR / "clean_labeled_training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for directory in [FEATURES_DIR, SPLITS_DIR, METADATA_DIR, MODELS_DIR / "labeled", REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    final_path = DATASETS_DIR / "final_dataset.csv"
    df = pd.read_csv(final_path)
    original_rows = len(df)

    df["sentiment"] = df["sentiment"].apply(normalize_sentiment)
    labeled = df[df["sentiment"].isin(ALLOWED_SENTIMENTS)].copy().reset_index(drop=True)
    labeled["emotion"] = labeled["emotion"].apply(normalize_emotion)

    counts = {
        "original_rows": int(original_rows),
        "removed_unknown_rows": int(original_rows - len(labeled)),
        "remaining_labeled_rows": int(len(labeled)),
        "positive_count": int((labeled["sentiment"] == "positive").sum()),
        "negative_count": int((labeled["sentiment"] == "negative").sum()),
        "neutral_count": int((labeled["sentiment"] == "neutral").sum()),
    }

    labeled_path = DATASETS_DIR / "final_labeled_dataset.csv"
    labeled.to_csv(labeled_path, index=False, encoding="utf-8-sig")

    features = build_feature_frame(labeled)
    labeled_features = pd.concat([labeled[["id", "sentiment", "emotion", "source_dataset"]], features], axis=1)
    labeled_features.to_csv(FEATURES_DIR / "labeled_features.csv", index=False, encoding="utf-8-sig")

    train, temp = train_test_split(labeled, test_size=0.30, random_state=42, stratify=labeled["sentiment"])
    valid, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp["sentiment"])
    train.to_csv(SPLITS_DIR / "train_labeled.csv", index=False, encoding="utf-8-sig")
    valid.to_csv(SPLITS_DIR / "validation_labeled.csv", index=False, encoding="utf-8-sig")
    test.to_csv(SPLITS_DIR / "test_labeled.csv", index=False, encoding="utf-8-sig")

    train_with_features = attach_features(train, labeled_features)
    test_with_features = attach_features(test.reset_index(drop=True), labeled_features)

    model_dir = MODELS_DIR / "labeled"
    new_metrics = train_hybrid_models(train_with_features, test_with_features.reset_index(drop=True), model_dir)
    new_metrics["mlp_neural_network"] = train_labeled_mlp(train_with_features, test_with_features.reset_index(drop=True), model_dir)

    old_metrics = load_old_metrics()
    (METADATA_DIR / "labeled_dataset_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    (METADATA_DIR / "labeled_model_metrics.json").write_text(json.dumps(new_metrics, indent=2), encoding="utf-8")
    write_report(counts, old_metrics, new_metrics)

    print(json.dumps({"counts": counts, "metrics": {k: {"accuracy": v.get("accuracy"), "macro_f1": v.get("macro_f1")} for k, v in new_metrics.items()}}, indent=2))


if __name__ == "__main__":
    main()
