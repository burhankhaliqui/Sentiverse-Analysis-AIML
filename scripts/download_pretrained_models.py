from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.transformer_model import download_pretrained_models
from src.utils.paths import METADATA_DIR, REPORTS_DIR


def main() -> None:
    results = download_pretrained_models()
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (METADATA_DIR / "pretrained_downloads.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Transformer Training Report",
        "",
        "Pretrained model integration uses local Hugging Face caches under `models/pretrained` after first download. Runtime inference falls back to classical models when a transformer cannot be loaded.",
        "",
        "| Model | Status | Local Path |",
        "|---|---|---|",
    ]
    for model, item in results.items():
        lines.append(f"| {model} | {item.get('status')} | {item.get('local_path', '')} |")
    lines.extend(
        [
            "",
            "Fine-tuning pipeline: `python -m src.models.transformer_model --dataset datasets/final_dataset.csv --output-dir models/transformer --label-col sentiment --sample-size 1200 --epochs 1`.",
            "The command is CPU-safe for semester verification; increase sample size and epochs on GPU for stronger final checkpoints.",
        ]
    )
    (REPORTS_DIR / "transformer_training_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
