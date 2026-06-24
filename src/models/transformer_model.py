from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.paths import MODELS_DIR


PRETRAINED_MODELS = {
    "sentiment": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "finetune": "xlm-roberta-base",
    "backup": "google-bert/bert-base-multilingual-cased",
    "whisper": "openai/whisper-base",
}


def local_model_path(model_name: str) -> Path:
    return MODELS_DIR / "pretrained" / model_name.replace("/", "__")


def download_pretrained_models() -> dict:
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer

    results = {}
    for role, model_name in PRETRAINED_MODELS.items():
        target = local_model_path(model_name)
        target.mkdir(parents=True, exist_ok=True)
        try:
            if role == "sentiment":
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSequenceClassification.from_pretrained(model_name)
                tokenizer.save_pretrained(target)
                model.save_pretrained(target)
            elif role == "whisper":
                processor = AutoProcessor.from_pretrained(model_name)
                config = AutoConfig.from_pretrained(model_name)
                processor.save_pretrained(target)
                config.save_pretrained(target)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModel.from_pretrained(model_name)
                tokenizer.save_pretrained(target)
                model.save_pretrained(target)
            results[model_name] = {"status": "downloaded", "local_path": str(target)}
        except Exception as exc:
            results[model_name] = {"status": "failed", "error": str(exc), "local_path": str(target)}
    return results


class TransformerSentimentPipeline:
    LABEL_MAP = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive", "negative": "negative", "neutral": "neutral", "positive": "positive"}

    def __init__(self, model_name: str = PRETRAINED_MODELS["sentiment"]):
        self.model_name = model_name
        self.pipe = None
        self.error = None

    def _load(self):
        if self.pipe is not None or self.error:
            return
        try:
            from transformers import pipeline

            local = local_model_path(self.model_name)
            source = str(local) if (local / "config.json").exists() else self.model_name
            self.pipe = pipeline("sentiment-analysis", model=source, tokenizer=source, device=-1)
        except Exception as exc:
            self.error = str(exc)

    def predict(self, text: str) -> dict:
        self._load()
        if self.pipe is None:
            return {"ok": False, "error": self.error or "transformer_unavailable"}
        try:
            pred = self.pipe(text[:512], truncation=True)[0]
            raw_label = str(pred["label"])
            return {
                "ok": True,
                "sentiment": self.LABEL_MAP.get(raw_label, raw_label.lower()),
                "confidence": float(pred.get("score", 0.0)),
                "model": self.model_name,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def train_transformer(
    dataset_path: str | Path,
    output_dir: str | Path,
    label_col: str = "sentiment",
    model_name: str = PRETRAINED_MODELS["finetune"],
    sample_size: int = 1200,
    epochs: int = 1,
    max_length: int = 128,
    resume_from_checkpoint: str | None = None,
) -> dict:
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_path)
    allowed = ["positive", "negative", "neutral"] if label_col == "sentiment" else ["anger", "joy", "sadness", "fear", "surprise", "disgust", "frustration", "neutral"]
    df = df[df[label_col].isin(allowed)].dropna(subset=["normalized_text", label_col])
    if sample_size and len(df) > sample_size:
        per_label = max(1, sample_size // df[label_col].nunique())
        df = pd.concat([g.sample(n=min(len(g), per_label), random_state=42) for _, g in df.groupby(label_col)]).sample(frac=1, random_state=42)
    labels = sorted(df[label_col].unique())
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    df["label"] = df[label_col].map(label2id)
    strat = df["label"] if df["label"].nunique() > 1 else None
    train_df, eval_df = train_test_split(df[["normalized_text", "label"]], test_size=0.2, random_state=42, stratify=strat)
    source = str(local_model_path(model_name)) if (local_model_path(model_name) / "config.json").exists() else model_name
    tokenizer = AutoTokenizer.from_pretrained(source)

    def tokenize(batch):
        return tokenizer(batch["normalized_text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    eval_ds = Dataset.from_pandas(eval_df.reset_index(drop=True)).map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=len(labels), label2id=label2id, id2label=id2label)

    def compute_metrics(pred):
        predictions = pred.predictions.argmax(axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(pred.label_ids, predictions, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(pred.label_ids, predictions), "precision_macro": precision, "recall_macro": recall, "macro_f1": f1}

    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        report_to=[],
        fp16=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    metrics = trainer.evaluate()
    trainer.save_model(output_dir / f"{label_col}_model")
    tokenizer.save_pretrained(output_dir / f"{label_col}_model")
    (output_dir / f"{label_col}_labels.json").write_text(json.dumps({"label2id": label2id, "id2label": id2label}, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--dataset", default="datasets/final_dataset.csv")
    parser.add_argument("--output-dir", default="models/transformer")
    parser.add_argument("--label-col", default="sentiment", choices=["sentiment", "emotion"])
    parser.add_argument("--model-name", default=PRETRAINED_MODELS["finetune"])
    parser.add_argument("--sample-size", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.download_only:
        print(json.dumps(download_pretrained_models(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(train_transformer(args.dataset, args.output_dir, args.label_col, args.model_name, args.sample_size, args.epochs), indent=2))


if __name__ == "__main__":
    main()
