from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engineering.feature_pipeline import build_feature_frame
from src.models.baseline_models import NUMERIC_FEATURES, subgroup_accuracy
from src.models.sota_text_models import make_sota_pipeline, make_sota_text_pipeline
from src.utils.paths import DATASETS_DIR, FEATURES_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, SPLITS_DIR


ALLOWED_SENTIMENTS = {"negative", "neutral", "positive"}
LABEL_ORDER = ["negative", "neutral", "positive"]


def clean_text_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    original = len(df)
    df = df.copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["sentiment"].isin(ALLOWED_SENTIMENTS)].copy()
    after_sentiment = len(df)

    df["normalized_text"] = df["normalized_text"].fillna("").astype(str).str.strip()
    df["text_length"] = pd.to_numeric(df.get("text_length", df["normalized_text"].str.len()), errors="coerce").fillna(df["normalized_text"].str.len())
    df["word_count_quality"] = df["normalized_text"].str.split().str.len()
    df["alpha_count_quality"] = df["normalized_text"].str.count(r"[A-Za-z\u0600-\u06FF]")
    df = df[
        (df["text_length"].between(3, 500))
        & (df["word_count_quality"].between(1, 90))
        & (df["alpha_count_quality"] >= 2)
        & ~df["normalized_text"].str.fullmatch(r"(url_token|user_token|\d+|\W+)", case=False, na=False)
    ].copy()
    after_quality = len(df)

    label_counts = df.groupby("normalized_text")["sentiment"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    conflict_rows = int(df["normalized_text"].isin(conflicting_texts).sum())
    df = df[~df["normalized_text"].isin(conflicting_texts)].copy()
    before_dedup = len(df)
    df = df.sort_values(["source_dataset", "sentiment", "normalized_text"]).drop_duplicates("normalized_text", keep="first").reset_index(drop=True)

    stats = {
        "input_rows": int(original),
        "after_sentiment_filter": int(after_sentiment),
        "removed_invalid_sentiment": int(original - after_sentiment),
        "after_text_quality_filter": int(after_quality),
        "removed_text_quality": int(after_sentiment - after_quality),
        "conflicting_texts": int(len(conflicting_texts)),
        "conflicting_rows_removed": conflict_rows,
        "duplicate_same_label_rows_removed": int(before_dedup - len(df)),
        "final_rows": int(len(df)),
    }
    return df, stats


def attach_features(split: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [col for col in ["sentiment", "emotion", "source_dataset"] if col in features.columns]
    return split.merge(features.drop(columns=drop_cols), on="id", how="left")


def evaluate(test_df: pd.DataFrame, preds: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(test_df["sentiment"], preds, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(test_df["sentiment"], preds)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "macro_f1": float(f1),
        "report": classification_report(test_df["sentiment"], preds, labels=LABEL_ORDER, zero_division=0),
        **subgroup_accuracy(test_df.reset_index(drop=True), preds),
    }


def balanced_slice(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if not max_rows or len(df) <= max_rows:
        return df
    per_class = max(1, max_rows // df["sentiment"].nunique())
    return pd.concat([g.sample(n=min(len(g), per_class), random_state=42) for _, g in df.groupby("sentiment")]).sample(frac=1, random_state=42)


def train_models(train: pd.DataFrame, test: pd.DataFrame, model_dir: Path) -> dict:
    model_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "sota_logistic_word_char": make_sota_pipeline(LogisticRegression(max_iter=1800, class_weight="balanced", C=3.0, solver="saga", n_jobs=-1), 110000, 150000),
        "sota_linear_svm_word_char": make_sota_pipeline(LinearSVC(class_weight="balanced", C=0.9), 110000, 150000),
        "sota_sgd_modified_huber": make_sota_pipeline(SGDClassifier(loss="modified_huber", alpha=1e-5, class_weight="balanced", max_iter=20, random_state=42, n_jobs=-1), 100000, 130000),
        "sota_complement_nb_word_char": make_sota_text_pipeline(ComplementNB(alpha=0.25), 90000, 120000),
    }

    metrics: dict[str, dict] = {}
    fitted_for_vote = []
    for name, pipe in specs.items():
        pipe.fit(train, train["sentiment"])
        preds = pipe.predict(test)
        metrics[name] = evaluate(test, preds)
        joblib.dump(pipe, model_dir / f"{name}.joblib")
        if name in {"sota_logistic_word_char", "sota_linear_svm_word_char", "sota_complement_nb_word_char"}:
            fitted_for_vote.append((name, pipe))

    voting = VotingClassifier(
        estimators=[
            ("lr", make_sota_pipeline(LogisticRegression(max_iter=1600, class_weight="balanced", C=3.0, solver="saga", n_jobs=-1), 90000, 120000)),
            ("svm", make_sota_pipeline(LinearSVC(class_weight="balanced", C=0.9), 90000, 120000)),
            ("nb", make_sota_text_pipeline(ComplementNB(alpha=0.25), 80000, 100000)),
        ],
        voting="hard",
    )
    voting.fit(train, train["sentiment"])
    preds = voting.predict(test)
    metrics["sota_voting_word_char"] = evaluate(test, preds)
    joblib.dump(voting, model_dir / "sota_voting_word_char.joblib")

    tree_train = balanced_slice(train, 45000)
    extra = make_sota_pipeline(ExtraTreesClassifier(n_estimators=220, max_depth=None, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1), 12000, 20000)
    extra.fit(tree_train, tree_train["sentiment"])
    preds = extra.predict(test)
    metrics["sota_extra_trees_word_char"] = evaluate(test, preds)
    joblib.dump(extra, model_dir / "sota_extra_trees_word_char.joblib")

    gradient_train = balanced_slice(train, 50000)
    gradient = HistGradientBoostingClassifier(max_iter=260, learning_rate=0.06, l2_regularization=0.02, random_state=42)
    gradient.fit(gradient_train[NUMERIC_FEATURES].fillna(0), gradient_train["sentiment"])
    preds = gradient.predict(test[NUMERIC_FEATURES].fillna(0))
    metrics["sota_gradient_boosting_features"] = evaluate(test, preds)
    joblib.dump(gradient, model_dir / "sota_gradient_boosting_features.joblib")

    mlp_train = balanced_slice(train, 24000)
    mlp = make_sota_pipeline(
        MLPClassifier(hidden_layer_sizes=(128, 48), activation="relu", alpha=1e-4, batch_size=512, learning_rate_init=8e-4, max_iter=8, random_state=42),
        18000,
        30000,
    )
    mlp.fit(mlp_train, mlp_train["sentiment"])
    preds = mlp.predict(test)
    metrics["sota_mlp_word_char"] = evaluate(test, preds)
    joblib.dump(mlp, model_dir / "sota_mlp_word_char.joblib")

    return metrics


def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_report(stats: dict, counts: dict, old_metrics: dict, labeled_metrics: dict, sota_metrics: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    best = max(sota_metrics.items(), key=lambda item: item[1].get("macro_f1", 0))
    lines = [
        "# SOTA Clean Training Report",
        "",
        "This pass creates a stricter high-quality sentiment dataset, removes label conflicts and duplicate normalized text, then trains stronger word+character TF-IDF models for Roman Urdu and multilingual sentiment classification.",
        "",
        "## Hardware",
        "",
        "PyTorch in this environment is CPU-only, so full XLM-R fine-tuning was not run here. The recommended transformer fine-tuning command is included at the end of this report.",
        "",
        "## Cleaning Summary",
        "",
        "| Metric | Count |",
        "|---|---:|",
    ]
    for key, value in stats.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Final SOTA Clean Sentiment Distribution",
            "",
            "| Sentiment | Rows |",
            "|---|---:|",
        ]
    )
    for label in LABEL_ORDER:
        lines.append(f"| {label} | {counts.get(label, 0)} |")
    lines.extend(
        [
            "",
            "## Best New Model",
            "",
            f"`{best[0]}` reached accuracy `{best[1]['accuracy']:.4f}` and macro F1 `{best[1]['macro_f1']:.4f}`.",
            "",
            "## SOTA Clean Model Metrics",
            "",
            "| Model | Accuracy | Macro F1 | Urdu-only Acc | Roman Urdu Acc | Code-switched Acc |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, metric in sorted(sota_metrics.items(), key=lambda item: item[1].get("macro_f1", 0), reverse=True):
        lines.append(
            f"| {name} | {fmt(metric.get('accuracy'))} | {fmt(metric.get('macro_f1'))} | "
            f"{fmt(metric.get('urdu_only_accuracy'))} | {fmt(metric.get('roman_only_accuracy'))} | {fmt(metric.get('code_switched_accuracy'))} |"
        )

    lines.extend(
        [
            "",
            "## Previous Best Comparison",
            "",
            "| Run | Best Model | Accuracy | Macro F1 |",
            "|---|---|---:|---:|",
        ]
    )
    if old_metrics:
        old_best = max(old_metrics.items(), key=lambda item: item[1].get("macro_f1", 0))
        lines.append(f"| Original hybrid run | {old_best[0]} | {fmt(old_best[1].get('accuracy'))} | {fmt(old_best[1].get('macro_f1'))} |")
    if labeled_metrics:
        labeled_best = max(labeled_metrics.items(), key=lambda item: item[1].get("macro_f1", 0))
        lines.append(f"| Clean labeled run | {labeled_best[0]} | {fmt(labeled_best[1].get('accuracy'))} | {fmt(labeled_best[1].get('macro_f1'))} |")
    lines.append(f"| SOTA clean run | {best[0]} | {fmt(best[1].get('accuracy'))} | {fmt(best[1].get('macro_f1'))} |")

    lines.extend(
        [
            "",
            "## Generated Files",
            "",
            "- `datasets/final_sota_clean_dataset.csv`",
            "- `datasets/features/sota_clean_features.csv`",
            "- `datasets/splits/train_sota_clean.csv`",
            "- `datasets/splits/validation_sota_clean.csv`",
            "- `datasets/splits/test_sota_clean.csv`",
            "- `datasets/metadata/sota_clean_stats.json`",
            "- `datasets/metadata/sota_clean_model_metrics.json`",
            "- `models/sota_clean/*.joblib`",
            "",
            "## 90 Percent Accuracy Reality Check",
            "",
            "The classical word+character models are stronger and more efficient for this CPU environment, but 90% accuracy normally requires fine-tuning a transformer on clean labels. Use GPU for this command:",
            "",
            "```powershell",
            ".venv\\Scripts\\python.exe -m src.models.transformer_model --dataset datasets/final_sota_clean_dataset.csv --output-dir models/transformer_sota --label-col sentiment --model-name xlm-roberta-base --sample-size 0 --epochs 4",
            "```",
        ]
    )
    (REPORTS_DIR / "sota_clean_training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for directory in [FEATURES_DIR, SPLITS_DIR, METADATA_DIR, MODELS_DIR / "sota_clean", REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    source_path = DATASETS_DIR / "final_labeled_dataset.csv"
    if not source_path.exists():
        source_path = DATASETS_DIR / "final_dataset.csv"
    df = pd.read_csv(source_path)
    clean_df, stats = clean_text_quality(df)
    clean_df.to_csv(DATASETS_DIR / "final_sota_clean_dataset.csv", index=False, encoding="utf-8-sig")

    features = build_feature_frame(clean_df)
    feature_df = pd.concat([clean_df[["id", "sentiment", "emotion", "source_dataset"]], features], axis=1)
    feature_df.to_csv(FEATURES_DIR / "sota_clean_features.csv", index=False, encoding="utf-8-sig")

    train, temp = train_test_split(clean_df, test_size=0.30, random_state=42, stratify=clean_df["sentiment"])
    valid, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp["sentiment"])
    train.to_csv(SPLITS_DIR / "train_sota_clean.csv", index=False, encoding="utf-8-sig")
    valid.to_csv(SPLITS_DIR / "validation_sota_clean.csv", index=False, encoding="utf-8-sig")
    test.to_csv(SPLITS_DIR / "test_sota_clean.csv", index=False, encoding="utf-8-sig")

    train_f = attach_features(train, feature_df)
    test_f = attach_features(test.reset_index(drop=True), feature_df).reset_index(drop=True)
    metrics = train_models(train_f, test_f, MODELS_DIR / "sota_clean")

    counts = clean_df["sentiment"].value_counts().reindex(LABEL_ORDER, fill_value=0).astype(int).to_dict()
    old_metrics = load_json(METADATA_DIR / "baseline_metrics.json")
    labeled_metrics = load_json(METADATA_DIR / "labeled_model_metrics.json")
    (METADATA_DIR / "sota_clean_stats.json").write_text(json.dumps({"cleaning": stats, "sentiment_distribution": counts}, indent=2), encoding="utf-8")
    (METADATA_DIR / "sota_clean_model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(stats, counts, old_metrics, labeled_metrics, metrics)

    best = max(metrics.items(), key=lambda item: item[1].get("macro_f1", 0))
    print(json.dumps({"cleaning": stats, "sentiment_distribution": counts, "best_model": best[0], "best_metrics": {"accuracy": best[1]["accuracy"], "macro_f1": best[1]["macro_f1"]}}, indent=2))


if __name__ == "__main__":
    main()
