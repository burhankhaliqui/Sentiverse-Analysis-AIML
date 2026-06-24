from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import DATASETS_DIR, FEATURES_DIR, VISUALS_DIR


def save_bar(series, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    series.value_counts().head(20).plot(kind="bar")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main() -> None:
    df = pd.read_csv(DATASETS_DIR / "final_dataset.csv")
    features = pd.read_csv(FEATURES_DIR / "features.csv")
    save_bar(df["source_dataset"], "Dataset Distribution", VISUALS_DIR / "dataset_analysis" / "dataset_distribution.png")
    save_bar(df["language"], "Language Distribution", VISUALS_DIR / "dataset_analysis" / "language_distribution.png")
    save_bar(df["sentiment"], "Sentiment Distribution", VISUALS_DIR / "dataset_analysis" / "sentiment_distribution.png")
    save_bar(df["emotion"], "Emotion Distribution", VISUALS_DIR / "dataset_analysis" / "emotion_distribution.png")
    save_bar(df["code_switch_flag"].astype(str), "Code Switching Analysis", VISUALS_DIR / "dataset_analysis" / "code_switching_analysis.png")
    plt.figure(figsize=(9, 5))
    features["confidence_signal_strength"].plot(kind="hist", bins=30)
    plt.title("Confidence Signal Distribution")
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / "model_analysis" / "confidence_distribution.png", dpi=160)
    plt.close()
    print("Visuals generated.")


if __name__ == "__main__":
    main()
