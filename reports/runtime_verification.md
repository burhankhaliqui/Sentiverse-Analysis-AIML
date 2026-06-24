# Runtime Verification

Verification date: 2026-05-18

## Commands Executed

| Area | Command | Result |
|---|---|---|
| Dataset rebuild | `.venv\Scripts\python.exe scripts\process_datasets.py` | Completed; report regenerated after long 1M-row pass. |
| Feature rebuild | `.venv\Scripts\python.exe -c "..."` | Completed; `datasets/features/features.csv` has 1,006,774 rows and 55 columns. |
| Baseline training | `.venv\Scripts\python.exe scripts\train_baselines.py` | Completed; all classical models saved. |
| MLP training | `.venv\Scripts\python.exe scripts\train_mlp.py` | Completed after reducing CPU sample/vector size; model saved. |
| Transformer download | `.venv\Scripts\python.exe scripts\download_pretrained_models.py` | Downloaded Cardiff XLM-R sentiment locally; full multi-model pass timed out on network/disk after 15 minutes. Fallback logic verified. |
| Backend import/API | FastAPI via `uvicorn app.backend.api:app --host 127.0.0.1 --port 8000` | `/health`, `/dataset-summary`, `/feature-summary`, `/model-metrics`, `/privacy-info`, `/analyze-text` returned valid JSON. |
| Electron dependency | `npm --prefix app\electron exec electron -- --version` | Returned `v20.18.3`; Electron package is callable. |
| Voice module | `from src.voice.whisper_engine import WhisperEngine` | Import succeeded; default model size is `base`. |

## Generated Artifacts

- `datasets/final_dataset.csv`: 1,006,774 rows.
- `datasets/features/features.csv`: 1,006,774 rows, 55 total columns.
- `datasets/splits/train.csv`: 78,919 rows.
- `datasets/splits/validation.csv`: 16,911 rows.
- `datasets/splits/test.csv`: 16,912 rows.
- `models/baseline/*.joblib`: retrained classical models plus MLP.
- `models/pretrained/cardiffnlp__twitter-xlm-roberta-base-sentiment`: local transformer config, tokenizer, and weights.
- `reports/dataset_rescan_report.md`, `reports/model_training_report.md`, `reports/neural_network_report.md`.

## Important Runtime Notes

- The base Windows `python` command points to Python 3.14 without project packages. Use `.venv\Scripts\python.exe`.
- A long Hugging Face download can outlive shell timeouts on Windows; stray Python download processes were stopped after verification.
- The backend is resilient when transformer or Whisper loading fails; it falls back to classical/lexicon prediction instead of crashing.
