from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.baseline_models import NUMERIC_FEATURES, train_hybrid_models
from src.utils.paths import FEATURES_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, SPLITS_DIR, VISUALS_DIR


def attach_features(split: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [col for col in ["sentiment", "emotion", "source_dataset"] if col in features.columns]
    return split.merge(features.drop(columns=drop_cols), on="id", how="left")


def write_report(metrics: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Training Report",
        "",
        "Hybrid models combine TF-IDF text features with selected engineered linguistic, Urdu, Roman Urdu, code-switching, emotion, and confidence features.",
        "",
        "## Compared Models",
        "",
        "| Model | Accuracy | Precision Macro | Recall Macro | Macro F1 | Urdu-only Acc | Roman-only Acc | Code-switched Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in metrics.items():
        lines.append(
            f"| {name} | {item['accuracy']:.4f} | {item['precision_macro']:.4f} | {item['recall_macro']:.4f} | "
            f"{item['macro_f1']:.4f} | {item.get('urdu_only_accuracy')} | {item.get('roman_only_accuracy')} | {item.get('code_switched_accuracy')} |"
        )
    best = max(metrics.items(), key=lambda pair: pair[1]["macro_f1"])
    lines.extend(
        [
            "",
            f"Best model by macro F1: `{best[0]}` with macro F1 `{best[1]['macro_f1']:.4f}`.",
            "",
            "## Selected Engineered Features",
            "",
            "```text",
            "\n".join(NUMERIC_FEATURES),
            "```",
            "",
            "## Full Classification Reports",
            "",
        ]
    )
    for name, item in metrics.items():
        lines.extend(["### " + name, "", "```text", item["report"], "```", ""])
    (REPORTS_DIR / "model_training_report.md").write_text("\n".join(lines), encoding="utf-8")


def save_confusion_matrices(metrics: dict) -> None:
    out_dir = VISUALS_DIR / "model_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, item in metrics.items():
        labels = item["labels"]
        matrix = item["confusion_matrix"]
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(METADATA_DIR / f"{name}_confusion_matrix.csv", encoding="utf-8-sig")
        plt.figure(figsize=(5, 4))
        plt.imshow(matrix, cmap="Blues")
        plt.title(name.replace("_", " ").title())
        plt.xticks(range(len(labels)), labels, rotation=35, ha="right")
        plt.yticks(range(len(labels)), labels)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                plt.text(j, i, str(value), ha="center", va="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=160)
        plt.close()


def main() -> None:
    train = pd.read_csv(SPLITS_DIR / "train.csv")
    test = pd.read_csv(SPLITS_DIR / "test.csv")
    features = pd.read_csv(FEATURES_DIR / "features.csv")
    train = attach_features(train, features)
    test = attach_features(test, features)
    metrics = train_hybrid_models(train, test, MODELS_DIR / "baseline")
    (METADATA_DIR / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(metrics)
    save_confusion_matrices(metrics)
    print(json.dumps({k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
