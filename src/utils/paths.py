from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARENT_ROOT = PROJECT_ROOT.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
DATA_SOURCES_DIR = PROJECT_ROOT / "data_sources"
RAW_DIR = DATASETS_DIR / "raw"
CLEANED_DIR = DATASETS_DIR / "cleaned"
NORMALIZED_DIR = DATASETS_DIR / "normalized"
MERGED_DIR = DATASETS_DIR / "merged"
FEATURES_DIR = DATASETS_DIR / "features"
METADATA_DIR = DATASETS_DIR / "metadata"
REFERENCES_DIR = DATASETS_DIR / "references"
SPLITS_DIR = DATASETS_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".txt", ".parquet"}
