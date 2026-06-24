# Performance Optimization Report

Verification date: 2026-05-19

## What Was Slow Before

- `/dashboard-data`, `/dataset-summary`, and `/feature-summary` read large CSV files on request.
- Normal dataset processing always walked and processed large sources unless manually avoided.
- Baseline models were loaded during backend agent construction.
- Similar-example lookup read from `datasets/final_dataset.csv` on every analysis.
- Electron dashboard required manual loading and felt static.
- CSV bulk analysis returned a large result list directly to the UI.

## Backend Optimizations

- Added JSON summary cache generation in `src/utils/summary_cache.py`.
- Added `scripts/generate_summary_cache.py`.
- Added these precomputed files:
  - `datasets/metadata/dataset_summary.json`
  - `datasets/metadata/feature_summary.json`
  - `datasets/metadata/dashboard_data.json`
  - `datasets/metadata/model_metrics.json`
  - `datasets/metadata/dataset_references.json`
- Summary endpoints now use cached JSON plus `functools.lru_cache`.
- Added API timing middleware with `X-Processing-Time-ms`.
- Response payloads include `processing_time_ms` for important endpoints.
- Baseline models are lazy-loaded on first use and kept in memory.
- Transformer is lazy-created and only loaded when selected or routed.
- Whisper pipeline is created only when `/analyze-voice` is used.
- Reference sources and first 5000 similar-example candidates are cached in `ReferenceMapper`.

## Dataset Processing Optimizations

- Added `--force` flag to `scripts/process_datasets.py`.
- Default run checks source file fingerprints and skips processing when unchanged.
- Added `datasets/metadata/processing_manifest.json`.
- Normal unchanged run now returns:

```json
{
  "status": "cached",
  "message": "Raw dataset fingerprints unchanged; reused existing processed outputs.",
  "processed_files": 0
}
```

- Dataset processing regenerates summary JSON files after a full rebuild.

## Endpoint Speed Verification

After backend restart and cache generation:

| Endpoint | Backend `processing_time_ms` |
|---|---:|
| `/dashboard-data` | 0.88 ms |
| `/dataset-summary` | 0.67 ms |
| `/feature-summary` | 0.51 ms |
| `/model-metrics` | 0.68 ms |

Text analysis:

- First classical request included lazy model load: about 16.4 seconds.
- Warm classical request after model load: 78.27 ms.
- CSV preview route tested with two rows: 156.19 ms total.

## Electron Improvements

- Home page loads first and fetches only health/dashboard row count.
- Dashboard data loads only when Dashboard page opens.
- Model metrics load only when Our Training Models page opens.
- Dataset and feature summary load only when Dataset & Privacy opens.
- Loading skeletons added.
- Dashboard refresh button and last-updated badge added.
- Results now use expandable sections for reasoning, matched words, references, and similar examples.

## Live Dashboard Charts Added

- Sentiment distribution donut chart.
- Emotion distribution bar chart.
- Language/script grouped chart.
- Dataset source distribution chart.
- Model comparison chart.
- Confidence distribution chart.
- Recent analysis live trend chart from localStorage.
- Urdu vs Roman model performance chart when metrics are available.

## Live Recent Analysis

The frontend now stores recent predictions in localStorage with:

- timestamp
- input type
- sentiment
- emotion
- confidence
- model used
- language
- script

Dashboard shows:

- number of analyses today
- average confidence
- latest sentiment
- recent confidence trend
- latest prediction cards

## CSV Bulk Analysis

- Backend supports `limit` and `preview` query parameters.
- UI requests `limit=1000&preview=20`.
- Only the first preview results render immediately.
- Preview JSON can be downloaded from the CSV page.

## Remaining Limitations

- The first request to a lazy-loaded baseline model still pays one-time joblib load cost.
- Transformer first use can be slower because large weights load lazily.
- Full async/background CSV jobs are not implemented; current route is optimized preview batching, not a persistent job queue.
- Summary JSON files must be regenerated after manual dataset edits by running `scripts/generate_summary_cache.py` or `scripts/process_datasets.py --force`.
