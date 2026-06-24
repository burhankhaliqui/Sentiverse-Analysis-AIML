# Transformer Training Report

## Integrated Models

| Role | Model | Status |
|---|---|---|
| Main multilingual sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Downloaded and cached locally under `models/pretrained/cardiffnlp__twitter-xlm-roberta-base-sentiment`. Runtime inference verified. |
| Main fine-tuning base | `xlm-roberta-base` | Download attempted; Hugging Face cache folder was created, but the long download exceeded the 15-minute verification window. Fine-tuning code supports resume/local reuse. |
| Backup multilingual transformer | `google-bert/bert-base-multilingual-cased` | Integrated in downloader/fine-tuning fallback plan; full download not completed inside the verified runtime window. |
| Voice transcription | `openai/whisper-base` | Integrated in downloader plan; runtime voice path uses `faster-whisper` with model size `base` and safe fallback. Existing Hugging Face cache also contains `Systran/faster-whisper-base`. |

## Runtime Behavior

- `TransformerSentimentPipeline` first tries local cached files in `models/pretrained`.
- If local files are missing, it can load from Hugging Face when internet is available.
- If transformer loading fails, the agent routes to trained classical models or lexicon fallback.
- Urdu negation correction is applied after transformer prediction to prevent phrases such as `یہ فلم بری نہیں تھی` from being labeled negative.

## Fine-Tuning Command

```powershell
.venv\Scripts\python.exe -m src.models.transformer_model --dataset datasets/final_dataset.csv --output-dir models/transformer --label-col sentiment --sample-size 1200 --epochs 1
```

The command is intentionally CPU-safe for semester verification. Increase sample size, epochs, and batch size on a GPU runtime for a stronger fine-tuned XLM-R checkpoint.

## Download Command

```powershell
.venv\Scripts\python.exe scripts\download_pretrained_models.py
```

Observed result: Cardiff XLM-R sentiment downloaded successfully; the complete multi-model download pass timed out after 15 minutes in this Windows environment. The project remains operational because routing and fallback logic were verified.
