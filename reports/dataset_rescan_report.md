# Dataset Rescan Report

SentiVerse AI recursively rescanned the workspace for CSV, XLSX, XLS, JSON, TXT, and Parquet datasets.

- Detected candidate files: 7
- Processed source files: 5
- Duplicate source files skipped: 2
- Duplicate rows skipped after normalization: 201253
- Final unified rows: 1006774

## Processed Files

| File | Type | Rows | Text Column | Sentiment Column | Emotion Column | Source Dataset | Status |
|---|---:|---:|---|---|---|---|---|
| Daraz Labelled Review Dataset with Sentiments and Features.csv | CSV | 3923 | Reviews | Sentiment | None | Daraz Labelled Review Dataset With Sentiments And Features | processed |
| RomanUrdu_NLP_Sentiment-Corpus.csv | CSV | 134053 | message | label | None | RomanUrdu NLP Sentiment Corpus | processed |
| RU-EN-Emotion Dataset.csv | CSV | 20000 | Tweets | None | Level 2 | RU EN Emotion Dataset | processed |
| Urdu Tweets Dataset.csv | CSV | 1048000 | Text | None | Category | Urdu Tweets Dataset | processed |
| train.csv | CSV | 2730 | text | None | emotion | Train | processed |

## Skipped Duplicate Source Files

- `Daraz Labelled Review Dataset with Sentiments and Features.xlsx` skipped because `Daraz Labelled Review Dataset with Sentiments and Features.csv` already represented the same source.
- `RU-EN-Emotion Dataset.xlsx` skipped because `RU-EN-Emotion Dataset.csv` already represented the same source.

## Traceability

Every row in `datasets/final_dataset.csv` preserves `source_dataset`, `original_file`, `dataset_reference`, and `source_type`.
