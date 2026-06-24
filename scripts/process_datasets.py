from __future__ import annotations

import json
import shutil
import sys
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_ingestion.dataset_detector import detect_schema
from src.data_ingestion.format_converter import read_dataset
from src.data_ingestion.metadata_builder import infer_reference_name, source_type, summarize_dataset
from src.feature_engineering.feature_pipeline import build_feature_frame
from src.preprocessing.cleaner import clean_text, is_corrupted
from src.preprocessing.language_detector import detect_language, detect_script, is_code_switched
from src.preprocessing.normalizer import normalize_text
from src.utils.config import MASTER_COLUMNS
from src.utils.helpers import safe_str, stable_id
from src.utils.summary_cache import regenerate_summary_cache
from src.utils.paths import (
    CLEANED_DIR,
    DATASETS_DIR,
    DATA_SOURCES_DIR,
    DATA_EXTENSIONS,
    FEATURES_DIR,
    MERGED_DIR,
    METADATA_DIR,
    NORMALIZED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REFERENCES_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
)


CONVERTED_DIR = RAW_DIR / "converted_csv"
GENERATED_PARTS = {"datasets", ".venv", "node_modules", "__pycache__", "visuals", "reports", "models"}
NON_DATA_JSON = {"package.json", "package-lock.json", "dataset_references.json", "baseline_metrics.json"}
CACHE_MANIFEST = METADATA_DIR / "processing_manifest.json"


def candidate_files() -> list[Path]:
    if DATA_SOURCES_DIR.exists():
        search_roots = [DATA_SOURCES_DIR]
    else:
        search_roots = [PROJECT_ROOT.parent, PROJECT_ROOT]
    seen: set[Path] = set()
    files: list[Path] = []
    for root in search_roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in DATA_EXTENSIONS:
                continue
            rel_parts = set(path.relative_to(PROJECT_ROOT).parts) if PROJECT_ROOT in path.parents else set()
            if rel_parts & GENERATED_PARTS:
                continue
            if path.name.lower() in NON_DATA_JSON:
                continue
            if path.name.lower() in {"requirements.txt", "readme.md", "run_project.md"}:
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(path)
    return sorted(files)


def normalize_sentiment(value) -> str:
    text = safe_str(value).strip().lower()
    if text in {"5", "4"}:
        return "positive"
    if text == "3":
        return "neutral"
    if text in {"2", "1"}:
        return "negative"
    if text in {"1", "pos", "positive", "p", "good", "happy"}:
        return "positive"
    if text in {"0", "neu", "neutral", "n"}:
        return "neutral"
    if text in {"-1", "neg", "negative", "bad", "sad"}:
        return "negative"
    if "pos" in text:
        return "positive"
    if "neg" in text:
        return "negative"
    if "neu" in text:
        return "neutral"
    return text if text else "unknown"


def normalize_emotion(value) -> str:
    text = safe_str(value).strip().lower()
    text = text.strip(" []'\"")
    aliases = {
        "happy": "joy",
        "happiness": "joy",
        "joy": "joy",
        "sad": "sadness",
        "angry": "anger",
        "frustrated": "frustration",
        "surprised": "surprise",
        "love": "joy",
    }
    return aliases.get(text, text or "unknown")


def source_key(path: Path) -> str:
    stem = path.stem.lower().replace("_", " ").replace("-", " ").strip()
    return " ".join(stem.split())


def file_fingerprint(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime": stat.st_mtime, "sha1": digest.hexdigest()}


def unchanged_manifest(files: list[Path]) -> bool:
    required = [DATASETS_DIR / "final_dataset.csv", FEATURES_DIR / "features.csv", CACHE_MANIFEST]
    if not all(path.exists() for path in required):
        return False
    try:
        previous = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
        current = {str(path.resolve()): file_fingerprint(path) for path in files}
        return previous.get("files") == current
    except Exception:
        return False


def write_manifest(files: list[Path]) -> None:
    CACHE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    CACHE_MANIFEST.write_text(json.dumps({"files": {str(path.resolve()): file_fingerprint(path) for path in files}}, indent=2), encoding="utf-8")


def write_markdown_report(metadata: list[dict], duplicates_by_row: int, skipped_files: list[dict], final_rows: int) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset Rescan Report",
        "",
        "SentiVerse AI recursively rescanned the workspace for CSV, XLSX, XLS, JSON, TXT, and Parquet datasets.",
        "",
        f"- Detected candidate files: {len(metadata) + len(skipped_files)}",
        f"- Processed source files: {sum(1 for item in metadata if item.get('processing_status') == 'processed')}",
        f"- Duplicate source files skipped: {len(skipped_files)}",
        f"- Duplicate rows skipped after normalization: {duplicates_by_row}",
        f"- Final unified rows: {final_rows}",
        "",
        "## Processed Files",
        "",
        "| File | Type | Rows | Text Column | Sentiment Column | Emotion Column | Source Dataset | Status |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for item in metadata:
        lines.append(
            f"| {item.get('file_name','')} | {item.get('source_type','')} | {item.get('rows','')} | "
            f"{item.get('detected_text_column','')} | {item.get('detected_sentiment_column','')} | "
            f"{item.get('detected_emotion_column','')} | {item.get('reference_name','')} | {item.get('processing_status','')} |"
        )
    if skipped_files:
        lines.extend(["", "## Skipped Duplicate Source Files", ""])
        for item in skipped_files:
            lines.append(f"- `{item['file_name']}` skipped because `{item['kept_file']}` already represented the same source.")
    lines.extend(
        [
            "",
            "## Traceability",
            "",
            "Every row in `datasets/final_dataset.csv` preserves `source_dataset`, `original_file`, `dataset_reference`, and `source_type`.",
        ]
    )
    (REPORTS_DIR / "dataset_rescan_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_split_report(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    def summary(df: pd.DataFrame) -> dict:
        return {
            "rows": int(len(df)),
            "sentiment": df["sentiment"].value_counts().to_dict(),
            "language": df["language"].value_counts().head(12).to_dict(),
            "script": df["script"].value_counts().to_dict(),
        }

    lines = [
        "# Split Report",
        "",
        "The final labeled sentiment data was split into 70/15/15 train, validation, and test files.",
        "",
        f"- Train rows: {len(train)}",
        f"- Validation rows: {len(valid)}",
        f"- Test rows: {len(test)}",
        "",
        "```json",
        json.dumps({"train": summary(train), "validation": summary(valid), "test": summary(test)}, indent=2, ensure_ascii=False),
        "```",
    ]
    (REPORTS_DIR / "split_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def process(force: bool = False) -> None:
    for directory in [RAW_DIR, CONVERTED_DIR, CLEANED_DIR, NORMALIZED_DIR, MERGED_DIR, FEATURES_DIR, METADATA_DIR, REFERENCES_DIR, SPLITS_DIR, REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    files = candidate_files()
    selected: dict[str, Path] = {}
    skipped_files: list[dict] = []
    for path in files:
        key = source_key(path)
        existing = selected.get(key)
        if existing is None:
            selected[key] = path
            continue
        prefer_new = path.suffix.lower() == ".csv" and existing.suffix.lower() in {".xlsx", ".xls"}
        prefer_project = PROJECT_ROOT in path.parents and PROJECT_ROOT not in existing.parents
        if prefer_new or prefer_project:
            skipped_files.append({"file_name": existing.name, "kept_file": path.name, "reason": "duplicate_source"})
            selected[key] = path
        else:
            skipped_files.append({"file_name": path.name, "kept_file": existing.name, "reason": "duplicate_source"})

    selected_files = list(selected.values())
    if not force and unchanged_manifest(selected_files):
        print(json.dumps({"status": "cached", "message": "Raw dataset fingerprints unchanged; reused existing processed outputs.", "processed_files": 0}, indent=2))
        regenerate_summary_cache()
        return

    metadata: list[dict] = []
    frames: list[pd.DataFrame] = []
    for file_no, path in enumerate(selected_files, start=1):
        try:
            print(f"[{file_no}/{len(selected_files)}] Processing {path.name}", flush=True)
            raw_copy = RAW_DIR / path.name
            if not raw_copy.exists():
                shutil.copy2(path, raw_copy)
            if path.suffix.lower() in {".xlsx", ".xls"}:
                converted_path = CONVERTED_DIR / f"{path.stem}.csv"
                if not converted_path.exists():
                    read_dataset(path).to_csv(converted_path, index=False, encoding="utf-8-sig")
            df = read_dataset(path)
            schema = detect_schema(df)
            item = summarize_dataset(path, df, schema)
            item["processing_status"] = "processed" if schema.text_col else "skipped_no_text_column"
            metadata.append(item)
            if not schema.text_col:
                continue
            reference = infer_reference_name(path)
            source = source_type(path)
            rows = []
            for idx, row in df.iterrows():
                text = safe_str(row.get(schema.text_col))
                cleaned = clean_text(text)
                if is_corrupted(cleaned):
                    continue
                normalized = normalize_text(cleaned)
                sentiment = normalize_sentiment(row.get(schema.sentiment_col)) if schema.sentiment_col else "unknown"
                emotion = normalize_emotion(row.get(schema.emotion_col)) if schema.emotion_col else "unknown"
                language = safe_str(row.get(schema.language_col)) if schema.language_col else detect_language(normalized)
                language = language or detect_language(normalized)
                domain = safe_str(row.get(schema.domain_col)) if schema.domain_col and schema.domain_col != schema.emotion_col else "general"
                rows.append(
                    {
                        "id": stable_id(path.name, idx, normalized[:100]),
                        "text": text,
                        "cleaned_text": cleaned,
                        "normalized_text": normalized,
                        "language": language,
                        "script": detect_script(normalized),
                        "domain": domain or "general",
                        "sentiment": sentiment,
                        "emotion": emotion,
                        "source_dataset": reference,
                        "original_file": path.name,
                        "dataset_reference": reference,
                        "source_type": source,
                        "confidence_label": "gold" if sentiment != "unknown" or emotion != "unknown" else "unlabeled",
                        "text_length": len(normalized),
                        "code_switch_flag": bool(is_code_switched(normalized)),
                    }
                )
            normalized_df = pd.DataFrame(rows)
            if len(normalized_df):
                normalized_df[["id", "text", "cleaned_text", "source_dataset", "original_file"]].to_csv(
                    CLEANED_DIR / f"{path.stem}_cleaned.csv", index=False, encoding="utf-8-sig"
                )
                normalized_df.to_csv(NORMALIZED_DIR / f"{path.stem}_normalized.csv", index=False, encoding="utf-8-sig")
                frames.append(normalized_df)
        except Exception as exc:
            metadata.append({"file_name": path.name, "absolute_path": str(path), "error": str(exc), "processing_status": "error"})

    meta_df = pd.DataFrame(metadata)
    meta_df.to_csv(METADATA_DIR / "dataset_inventory.csv", index=False, encoding="utf-8-sig")
    (REFERENCES_DIR / "dataset_references.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if not frames:
        raise SystemExit("No usable dataset rows detected.")

    merged_raw = pd.concat(frames, ignore_index=True)
    before = len(merged_raw)
    merged = merged_raw.drop_duplicates(subset=["normalized_text", "sentiment", "emotion"]).reset_index(drop=True)
    duplicates_by_row = before - len(merged)
    for col in MASTER_COLUMNS:
        if col not in merged.columns:
            merged[col] = ""
    merged = merged[MASTER_COLUMNS]
    merged[["id", "text", "cleaned_text", "source_dataset", "original_file", "dataset_reference", "source_type"]].to_csv(
        CLEANED_DIR / "cleaned_data.csv", index=False, encoding="utf-8-sig"
    )
    merged.to_csv(NORMALIZED_DIR / "normalized_data.csv", index=False, encoding="utf-8-sig")
    merged.to_csv(MERGED_DIR / "merged_dataset.csv", index=False, encoding="utf-8-sig")
    merged.to_csv(DATASETS_DIR / "final_dataset.csv", index=False, encoding="utf-8-sig")

    features = build_feature_frame(merged)
    feature_output = pd.concat([merged[["id", "sentiment", "emotion", "source_dataset"]], features], axis=1)
    feature_output.to_csv(FEATURES_DIR / "features.csv", index=False, encoding="utf-8-sig")

    labeled = merged[merged["sentiment"].isin(["positive", "negative", "neutral"])].copy()
    strat = labeled["sentiment"] if labeled["sentiment"].nunique() > 1 else None
    train, temp = train_test_split(labeled, test_size=0.30, random_state=42, stratify=strat)
    temp_strat = temp["sentiment"] if temp["sentiment"].nunique() > 1 else None
    valid, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp_strat)
    train.to_csv(SPLITS_DIR / "train.csv", index=False, encoding="utf-8-sig")
    valid.to_csv(SPLITS_DIR / "validation.csv", index=False, encoding="utf-8-sig")
    test.to_csv(SPLITS_DIR / "test.csv", index=False, encoding="utf-8-sig")

    write_markdown_report(metadata, duplicates_by_row, skipped_files, len(merged))
    write_split_report(train, valid, test)
    write_manifest(selected_files)
    regenerate_summary_cache()
    print(
        json.dumps(
            {
                "candidate_files": len(files),
                "processed_files": len(selected),
                "duplicate_source_files_skipped": len(skipped_files),
                "duplicate_rows_skipped": duplicates_by_row,
                "final_rows": len(merged),
                "feature_columns": len(feature_output.columns),
                "sources": sorted(merged["source_dataset"].unique().tolist()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Reprocess all datasets even if source fingerprints are unchanged.")
    args = parser.parse_args()
    process(force=args.force)
