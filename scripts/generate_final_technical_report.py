from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"
FEATURES = DATASETS / "features"
SPLITS = DATASETS / "splits"
REPORTS = ROOT / "reports"
VISUALS = ROOT / "visuals"
OUT_DOCX = REPORTS / "SentiVerse_AI_Final_Technical_Report.docx"
OUT_MD = REPORTS / "SentiVerse_AI_Final_Technical_Report.md"
OUT_LOG = REPORTS / "report_generation_log.md"
GEN_FIG_DIR = VISUALS / "report_generated"


REPORTS.mkdir(parents=True, exist_ok=True)
GEN_FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return "Not available in current run"


def fmt_float(value) -> str:
    if value is None or value == "":
        return "Not available"
    try:
        if math.isnan(float(value)):
            return "Not available"
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


dataset_summary = read_json(METADATA / "dataset_summary.json")
feature_summary = read_json(METADATA / "feature_summary.json")
model_metrics = read_json(METADATA / "model_metrics.json")
labeled_counts = read_json(METADATA / "labeled_dataset_counts.json")
sota_stats = read_json(METADATA / "sota_clean_stats.json")
sota_metrics = read_json(METADATA / "sota_clean_model_metrics.json")

files_read = []
for p in [
    DATASETS / "final_dataset.csv",
    DATASETS / "final_labeled_dataset.csv",
    DATASETS / "final_sota_clean_dataset.csv",
    FEATURES / "features.csv",
    FEATURES / "labeled_features.csv",
    FEATURES / "sota_clean_features.csv",
    METADATA / "dataset_summary.json",
    METADATA / "feature_summary.json",
    METADATA / "model_metrics.json",
    REPORTS / "model_training_report.md",
    REPORTS / "neural_network_report.md",
    REPORTS / "transformer_training_report.md",
    REPORTS / "final_testing_report.md",
    REPORTS / "sota_clean_training_report.md",
]:
    files_read.append((str(p.relative_to(ROOT)), p.exists()))

missing_notes = []
if not (DATASETS / "final_labeled_dataset.csv").exists():
    missing_notes.append("datasets/final_labeled_dataset.csv is not present after cleanup; labeled counts were read from datasets/metadata/labeled_dataset_counts.json.")
if not (FEATURES / "features.csv").exists():
    missing_notes.append("datasets/features/features.csv is not present after cleanup; current feature summary uses datasets/features/sota_clean_features.csv.")
if not (FEATURES / "labeled_features.csv").exists():
    missing_notes.append("datasets/features/labeled_features.csv is not present after cleanup; SOTA clean features are available.")
for split in ["train.csv", "validation.csv", "test.csv"]:
    if not (SPLITS / split).exists():
        missing_notes.append(f"datasets/splits/{split} is not present after cleanup; SOTA split files are used instead.")


def generate_architecture_diagram() -> Path:
    path = GEN_FIG_DIR / "system_architecture.png"
    labels = [
        "User Input\nText / CSV / Voice",
        "Preprocessing\nCleaning + Urdu/Roman Normalization",
        "Feature Engineering\nTF-IDF + 51 NLP Signals",
        "Model Routing\nSOTA Voting / Transformer",
        "Prediction\nSentiment + Emotion",
        "Agentic Reasoning\nConfidence + Uncertainty",
        "Explainability\nMatched Words + References",
        "Output\nFastAPI + Electron Dashboard",
    ]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.axis("off")
    xs = [0.04, 0.17, 0.31, 0.45, 0.58, 0.70, 0.82, 0.93]
    for i, (x, label) in enumerate(zip(xs, labels)):
        ax.text(
            x,
            0.55,
            label,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.45", fc="#E8EEF5", ec="#2E74B5", lw=1.2),
            transform=ax.transAxes,
        )
        if i < len(xs) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.055, 0.55), xytext=(x + 0.06, 0.55), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1F4D78"), xycoords=ax.transAxes)
    ax.set_title("SentiVerse AI Runtime Architecture", fontsize=15, color="#0B2545", pad=18, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_model_chart() -> Path | None:
    if not model_metrics:
        return None
    rows = []
    for name, item in model_metrics.items():
        if isinstance(item, dict) and "accuracy" in item and "macro_f1" in item:
            rows.append({"model": name, "accuracy": item["accuracy"], "macro_f1": item["macro_f1"]})
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).head(10)
    path = GEN_FIG_DIR / "model_comparison.png"
    fig, ax = plt.subplots(figsize=(10.5, 5))
    y = range(len(df))
    ax.barh(y, df["accuracy"], label="Accuracy", color="#2E74B5", alpha=0.85)
    ax.barh(y, df["macro_f1"], label="Macro F1", color="#7A9CC6", alpha=0.72)
    ax.set_yticks(list(y))
    ax.set_yticklabels([m.replace("_", " ") for m in df["model"]], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title("Top Model Metrics from Current Project Run")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


architecture_fig = generate_architecture_diagram()
model_chart = generate_model_chart()


def existing_figures() -> list[tuple[str, Path]]:
    candidates = [
        ("Dataset distribution", VISUALS / "dataset_analysis" / "dataset_distribution.png"),
        ("Sentiment distribution", VISUALS / "dataset_analysis" / "sentiment_distribution.png"),
        ("Emotion distribution", VISUALS / "dataset_analysis" / "emotion_distribution.png"),
        ("Language distribution", VISUALS / "dataset_analysis" / "language_distribution.png"),
        ("Code-switching analysis", VISUALS / "dataset_analysis" / "code_switching_analysis.png"),
        ("Confidence distribution", VISUALS / "model_analysis" / "confidence_distribution.png"),
        ("Logistic Regression confusion matrix", VISUALS / "model_analysis" / "logistic_regression_hybrid_confusion_matrix.png"),
        ("SOTA/model comparison", model_chart),
    ]
    return [(caption, p) for caption, p in candidates if p and p.exists()]


figures = [("System architecture diagram", architecture_fig)] + existing_figures()


normalizer_snippet = read_text(ROOT / "src" / "preprocessing" / "normalizer.py")
cleaner_snippet = read_text(ROOT / "src" / "preprocessing" / "cleaner.py")
feature_snippet = read_text(ROOT / "src" / "feature_engineering" / "feature_pipeline.py")
agent_snippet = read_text(ROOT / "src" / "agentic_ai" / "uncertainty_handler.py")
api_snippet = read_text(ROOT / "app" / "backend" / "api.py")


def trim_code(text: str, max_lines: int = 30) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + "\n# ... trimmed for report ..."
    return "\n".join(lines)


source_datasets = dataset_summary.get("source_datasets", [])
source_distribution = dataset_summary.get("source_distribution", {})
sentiment_distribution = dataset_summary.get("sentiment_distribution", {})
emotion_distribution = dataset_summary.get("emotion_distribution", {})
language_distribution = dataset_summary.get("language_distribution", {})
script_distribution = dataset_summary.get("script_distribution", {})
split_rows = dataset_summary.get("split_rows", {})
feature_groups = feature_summary.get("groups", {})
feature_columns = feature_summary.get("columns", [])


def metric_rows() -> list[list[str]]:
    rows = []
    for name, item in sorted(model_metrics.items(), key=lambda kv: kv[1].get("macro_f1", -1) if isinstance(kv[1], dict) else -1, reverse=True):
        if not isinstance(item, dict) or "accuracy" not in item:
            continue
        rows.append(
            [
                name,
                fmt_float(item.get("accuracy")),
                fmt_float(item.get("precision_macro")),
                fmt_float(item.get("recall_macro")),
                fmt_float(item.get("macro_f1")),
                fmt_float(item.get("urdu_only_accuracy")),
                fmt_float(item.get("roman_only_accuracy")),
                fmt_float(item.get("code_switched_accuracy")),
            ]
        )
    return rows


best_model = None
metric_candidates = [(name, item) for name, item in model_metrics.items() if isinstance(item, dict) and "macro_f1" in item]
if metric_candidates:
    best_model = max(metric_candidates, key=lambda kv: kv[1].get("macro_f1", 0))


md_lines: list[str] = []


def md_h(level: int, text: str) -> None:
    md_lines.append(f"{'#' * level} {text}\n")


def md_p(text: str = "") -> None:
    md_lines.append(text.strip() + "\n" if text else "\n")


def md_table(headers: list[str], rows: list[list[str]]) -> None:
    md_lines.append("| " + " | ".join(headers) + " |\n")
    md_lines.append("|" + "|".join(["---"] * len(headers)) + "|\n")
    for row in rows:
        md_lines.append("| " + " | ".join(str(x).replace("\n", " ") for x in row) + " |\n")
    md_lines.append("\n")


def add_md_report() -> None:
    today = date.today().isoformat()
    md_h(1, "SentiVerse AI: Final Technical Report")
    md_p("**Project:** State-of-the-Art Voice-Enabled Multilingual Agentic Sentiment & Emotion Intelligence Platform")
    md_p("**Course/Project Name:** [Course/project name placeholder]")
    md_p("**Student Name:** [Student name placeholder]")
    md_p("**Department:** [Department placeholder]")
    md_p("**Supervisor/Teacher:** [Supervisor/teacher placeholder]")
    md_p(f"**Date:** {today}")

    sections = [
        ("Abstract", "SentiVerse AI is a multilingual sentiment and emotion intelligence platform built for Urdu/Nastaliq, Roman Urdu, English, and code-switched text. The system combines data cleaning, Urdu Unicode normalization, Roman Urdu spelling normalization, emoji handling, language and script detection, code-switch detection, feature engineering, hybrid classical machine learning, neural models, pretrained transformer inference, agentic reasoning, explainability, voice transcription, FastAPI services, and an Electron desktop interface. The project addresses a practical gap in low-resource multilingual NLP: users often express opinions in informal mixed language rather than clean English. SentiVerse AI handles text, CSV, and audio inputs, predicts sentiment and emotion, estimates confidence, identifies uncertainty, and explains its reasoning through matched words, feature signals, dataset references, and similar examples. The strongest current local model is the SOTA word-plus-character voting model when available in the current run; transformer fine-tuning is implemented but requires GPU for full-scale training. The system preserves dataset traceability and exposes dashboard-ready summaries for model performance and dataset transparency. This report documents the complete technical workflow, including datasets, preprocessing, feature engineering, model methodology, evaluation results, agentic design, backend/frontend implementation, limitations, and future work."),
        ("Introduction", "Sentiment analysis classifies opinions as positive, negative, or neutral. Emotion analysis goes further by identifying affective states such as joy, sadness, anger, fear, and frustration. Multilingual NLP is significantly more challenging because models must handle different scripts, vocabularies, spelling habits, and cultural expressions. Urdu and Roman Urdu add extra difficulty: the same word can be written in multiple forms, Urdu Unicode has variant characters, and Roman Urdu is informal and not standardized. Code-switched text mixes Urdu, Roman Urdu, and English in the same sentence. SentiVerse AI is important because real customer reviews, social media comments, voice messages, and support feedback often appear exactly in these mixed forms."),
        ("Background and Motivation", "Urdu NLP is difficult because Urdu is a low-resource language compared with English, has rich morphology, uses right-to-left Nastaliq script, and contains Unicode variants that may look similar but differ internally. Roman Urdu is difficult because it has no single spelling standard; for example, boht, bht, and bohaat may all mean bohat. Code-switching is difficult because one sentence may contain English syntax, Roman Urdu vocabulary, and Urdu sentiment expressions. Voice-enabled sentiment analysis is useful because many users communicate through speech, recordings, and mobile voice notes. A practical system must therefore combine transcription, multilingual preprocessing, robust models, and explainability."),
        ("Problem Statement", "Existing systems struggle with multilingual, low-resource, code-switched, and voice-based sentiment and emotion analysis. They often assume English input, clean spelling, a single script, and direct text entry. They also frequently return predictions without explaining uncertainty or source evidence. SentiVerse AI addresses this by combining multilingual preprocessing, hybrid feature engineering, model routing, explainable predictions, and voice support."),
        ("Proposed Solution", "SentiVerse AI provides multilingual text analysis, voice/audio analysis, Agentic AI reasoning, explainable output, dataset traceability, and a dashboard GUI. User input moves through preprocessing, feature engineering, model routing, prediction, agentic reasoning, explainability, and GUI/API output. The system supports direct text, CSV bulk input, and audio transcription. It uses classical ML for speed and interpretability, neural and transformer components for stronger language understanding, and a reasoning layer for confidence and uncertainty handling."),
    ]
    for title, text in sections:
        md_h(2, title)
        md_p(text)

    md_h(2, "Project Objectives")
    for item in [
        "Build a multilingual sentiment and emotion system.",
        "Support Urdu, Roman Urdu, English, and code-switched text.",
        "Process text, CSV, and voice input.",
        "Use ML, deep learning, and SOTA transformer components.",
        "Provide explainable predictions with confidence and uncertainty.",
        "Build FastAPI backend and Electron frontend surfaces.",
    ]:
        md_p(f"- {item}")

    md_h(2, "System Architecture")
    md_p("Runtime flow: User Input -> Preprocessing -> Feature Engineering -> Model Routing -> Prediction -> Agentic Reasoning -> Explainability -> GUI/API Output.")
    md_p(f"Architecture diagram: `{architecture_fig.relative_to(ROOT)}`")

    md_h(2, "Dataset Description")
    md_p(f"Final dataset size: {fmt_int(dataset_summary.get('total_rows'))}.")
    if labeled_counts:
        md_p(f"Labeled dataset rows before SOTA conflict cleanup: {fmt_int(labeled_counts.get('remaining_labeled_rows'))}.")
    if sota_stats:
        md_p(f"SOTA clean labeled rows: {fmt_int(sota_stats.get('cleaning', {}).get('final_rows'))}.")
    md_table(
        ["Dataset", "Rows", "Text Column", "Sentiment Column", "Emotion Column", "Domain Column", "Status"],
        [
            [
                str(s.get("reference_name", s.get("file_name", ""))),
                fmt_int(s.get("rows")),
                str(s.get("detected_text_column") or ""),
                str(s.get("detected_sentiment_column") or ""),
                str(s.get("detected_emotion_column") or ""),
                str(s.get("detected_domain_column") or ""),
                str(s.get("processing_status") or ""),
            ]
            for s in source_datasets
        ],
    )
    for title, dist in [
        ("Sentiment Distribution", sentiment_distribution),
        ("Emotion Distribution", emotion_distribution),
        ("Language Distribution", language_distribution),
        ("Script Distribution", script_distribution),
        ("Dataset Source Distribution", source_distribution),
    ]:
        md_h(3, title)
        md_table(["Value", "Rows"], [[k, fmt_int(v)] for k, v in list(dist.items())[:20]])
    md_h(3, "Train/Validation/Test Split")
    md_table(["Split", "Rows"], [[k, fmt_int(v)] for k, v in split_rows.items()])

    topics = [
        ("Dataset Sources", "The project uses the Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and an additional train.csv emotion dataset. Dataset traceability is preserved through source_dataset, original_file, dataset_reference, and source_type."),
        ("Data Cleaning", "The cleaning layer removes nulls, handles duplicates, replaces URLs with URL_TOKEN, replaces usernames with USER_TOKEN, removes HTML, maps emoji into semantic tokens, filters corrupted text, and removes extremely weak text. Cleaning improves accuracy by reducing noise before vectorization and feature extraction."),
        ("Urdu/Nastaliq Normalization", "Urdu normalization applies Unicode normalization, maps character variants such as ي to ی, ك to ک, and ة to ہ, removes diacritics, and preserves Urdu text. This is crucial because two visually similar Urdu strings may otherwise be treated as different tokens."),
        ("Roman Urdu Normalization", "Roman Urdu normalization handles informal spellings such as boht/bht/bohaat -> bohat, nhi/ni/nai -> nahi, khraab/khrab -> kharab, zbrdst -> zabardast, and bakwaas -> bakwas. This improves model accuracy by merging spelling variants into common forms."),
        ("Language, Script, and Code-Switch Detection", "The system detects Urdu script, Latin/Roman script, mixed script, and code-switching. This matters because Urdu-only, Roman Urdu, English, and mixed-language inputs have different error patterns and may benefit from different routing or transformer handling."),
        ("Feature Engineering Example", "For the text 'یہ فلم بہت اچھی تھی', the system detects Urdu script, the positive Urdu word 'اچھی', the intensifier 'بہت', a positive sentiment score, and a likely positive prediction."),
        ("Why These Models Were Used", "Classical ML models are fast and interpretable. Hybrid models combine TF-IDF with linguistic features. MLP provides a deep-learning baseline. Transformers provide SOTA multilingual understanding. Whisper adds voice transcription."),
        ("Evaluation Metrics", "Accuracy measures overall correctness. Precision measures correctness among predictions for a class. Recall measures how many true examples of a class are found. Macro F1 treats all classes equally. Weighted F1 accounts for class support. Confusion matrices show class-level mistakes."),
        ("Why Accuracy Is Not 90% Yet", "Accuracy is limited by unknown labels, inconsistent emotion labels, code-switching difficulty, Roman Urdu spelling variation, noisy social media data, small Urdu-script sentiment subsets, and the fact that XLM-RoBERTa has not been fully fine-tuned on GPU in the current run."),
        ("Agentic AI Design", "Agentic AI means the system does more than run a classifier. It preprocesses input, selects or routes models, estimates confidence, detects uncertainty, may retry with a transformer route, and returns a reasoning chain. Decision types are DIRECT, REQUERY, and HUMAN_REVIEW."),
        ("Explainable AI", "Explainability includes matched positive/negative/negation/uncertainty words, confidence labels, feature scores, dataset references, and similar learned examples. This helps a teacher or user understand why a prediction was made."),
        ("Voice Engineering", "Voice analysis accepts uploaded audio or live microphone recordings in the application, transcribes speech with Whisper/faster-whisper, and sends the transcript into the same sentiment pipeline. Raw speech emotion modeling is intentionally not the core method; transcription plus multilingual NLP is the implemented workflow."),
        ("Performance Optimization", "The backend uses summary JSON caching, lazy model loading, cached reference examples, and lazy transformer/Whisper initialization. Cached dashboard endpoints avoid reading million-row CSV files on every request. First model requests are slower because joblib or transformer weights load into memory; warm requests are faster."),
        ("Privacy and Transparency", "Processing is local to the project environment. Dataset traceability is preserved. Audio uploads are temporary processing inputs rather than permanent dataset artifacts. Confidence is an estimate and uncertain predictions should be reviewed by a human."),
        ("Limitations", "Full transformer fine-tuning needs GPU. Emotion label harmonization still needs work. Sarcasm remains difficult. Similar examples use lightweight matching. A full human review queue and production database are future improvements."),
        ("Future Work", "Future improvements include GPU XLM-R fine-tuning, better emotion taxonomy, FAISS or ChromaDB vector search, human review queue, SQLite/PostgreSQL storage, deployment, authentication, and stronger voice emotion analysis."),
        ("Conclusion", "SentiVerse AI is a complete multilingual sentiment and emotion platform. It handles Urdu, Roman Urdu, English, code-switched text, CSV files, and voice input; provides explainable predictions; and includes a desktop dashboard and API. The project is ready for teacher submission and future GPU-based transformer enhancement."),
    ]
    for title, text in topics:
        md_h(2, title)
        md_p(text)

    md_h(2, "Feature Engineering")
    md_p(f"Feature artifact columns available in current run: {fmt_int(feature_summary.get('total_columns'))}.")
    md_table(
        ["Feature Group", "Example Features", "Purpose"],
        [
            ["Lexical", "char_count, word_count, lexical_diversity", "Capture length and vocabulary richness."],
            ["Urdu script", "matched_urdu_positive_count, urdu_sentiment_score", "Capture Urdu sentiment words and script behavior."],
            ["Roman Urdu", "roman_positive_count, roman_negative_count", "Capture informal Roman Urdu sentiment markers."],
            ["Code-switching", "code_switch_ratio, mixed_sentiment_flag", "Identify mixed-language ambiguity."],
            ["Emotion", "anger_intensity, sadness_intensity, joy_intensity", "Infer emotion from lexical and emoji cues."],
            ["Emoji/punctuation", "positive_emoji_count, punctuation_intensity", "Use expressive short-text signals."],
            ["Negation/intensifier", "negation_count, intensifier_count", "Adjust polarity and intensity."],
            ["Confidence/explainability", "confidence_signal_strength, uncertainty_score, needs_transformer_flag", "Support reasoning and routing."],
        ],
    )

    md_h(2, "Models Used")
    for model_title, desc in [
        ("Logistic Regression Hybrid", "A linear classifier over TF-IDF and engineered features. It is fast, strong for sparse text, and interpretable."),
        ("Linear SVM Hybrid", "A max-margin linear model that often performs well on high-dimensional text data."),
        ("Naive Bayes Hybrid", "A probabilistic baseline that is efficient and useful for comparing stronger models."),
        ("Random Forest", "An ensemble of decision trees that can capture nonlinear feature interactions."),
        ("Gradient Boosting / XGBoost-style Boosting", "A boosting approach over engineered features that builds sequential learners to reduce errors."),
        ("MLP Neural Network", "A dense neural classifier using hidden layers and ReLU-style nonlinear learning. It is a deep-learning baseline over hybrid vectors."),
        ("Ensemble Voting Model", "Combines several models to improve robustness and reduce single-model bias."),
        ("Pretrained Transformer Model", "Cardiff multilingual XLM-R sentiment model provides multilingual transformer inference."),
        ("XLM-RoBERTa Fine-Tuning", "Fine-tuning adapts a pretrained multilingual transformer to the project dataset, useful for Urdu/Roman Urdu/code-switched input."),
        ("Multilingual BERT Backup", "mBERT can act as a fallback multilingual transformer architecture."),
        ("Whisper Voice Model", "Whisper/faster-whisper transcribes audio into text before sentiment and emotion analysis."),
    ]:
        md_h(3, model_title)
        md_p(desc)

    md_h(2, "Model Training Methodology")
    md_p("Training uses TF-IDF text features plus engineered numeric features. The hybrid vector is passed to classical classifiers, neural classifiers, or voting ensembles. Evaluation uses a held-out test split and records accuracy, precision, recall, macro F1, weighted behavior, and confusion matrices.")
    md_h(2, "Model Results")
    md_table(["Model", "Accuracy", "Precision Macro", "Recall Macro", "Macro F1", "Urdu Acc", "Roman Urdu Acc", "Code-Switched Acc"], metric_rows())
    if best_model:
        md_p(f"Best model in current metrics: **{best_model[0]}** with macro F1 {fmt_float(best_model[1].get('macro_f1'))}.")

    md_h(2, "Backend Implementation")
    md_p("FastAPI endpoints include /health, /analyze-text, /analyze-voice, /analyze-csv, /dashboard-data, /model-metrics, /dataset-summary, /feature-summary, and /privacy-info.")
    md_h(2, "GUI / Frontend Implementation")
    md_p("The Electron frontend includes Home, Text Analysis, Voice Analysis, CSV Upload, Dashboard, Our Training Models, Explainability, Dataset & Privacy, and About pages.")
    md_h(2, "Dashboard and Visualizations")
    for caption, path in figures:
        md_p(f"- {caption}: `{path.relative_to(ROOT)}`")
    md_h(2, "Testing")
    md_p(read_text(REPORTS / "final_testing_report.md") or "Not available in current run.")

    md_h(2, "Code Snippets")
    md_p("Urdu normalization:")
    md_lines.append("```python\n" + trim_code(normalizer_snippet, 22) + "\n```\n")
    md_p("Dataset cleaning:")
    md_lines.append("```python\n" + trim_code(cleaner_snippet, 24) + "\n```\n")
    md_p("Feature extraction:")
    md_lines.append("```python\n" + trim_code(feature_snippet, 24) + "\n```\n")
    md_p("Agentic decision logic:")
    md_lines.append("```python\n" + trim_code(agent_snippet, 24) + "\n```\n")
    md_p("FastAPI endpoint example:")
    md_lines.append("```python\n" + trim_code(api_snippet, 24) + "\n```\n")

    md_h(2, "References")
    for ref in [
        "Conneau et al. XLM-R: Unsupervised Cross-lingual Representation Learning at Scale.",
        "Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.",
        "Radford et al. Whisper: Robust Speech Recognition via Large-Scale Weak Supervision.",
        "Hugging Face model: cardiffnlp/twitter-xlm-roberta-base-sentiment.",
        "Hugging Face model: FacebookAI/xlm-roberta-base.",
        "Hugging Face model: google-bert/bert-base-multilingual-cased.",
        "Scikit-learn documentation: TF-IDF, Logistic Regression, Linear SVM, Naive Bayes, Random Forest, Gradient Boosting, and MLPClassifier.",
        "Project datasets: Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and train.csv.",
    ]:
        md_p(f"- {ref}")

    if missing_notes:
        md_h(2, "Missing Data Notes")
        for note in missing_notes:
            md_p(f"- {note}")


add_md_report()
OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def add_field(paragraph, instr: str) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = instr
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_char3 = OxmlElement("w:fldChar")
    fld_char3.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2, text, fld_char3])


def setup_doc() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    styles["Normal"].paragraph_format.line_spacing = 1.10
    for name, size, color, before, after in [
        ("Title", 24, "0B2545", 0, 12),
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Page ")
    add_field(footer, "PAGE")
    return doc


doc = setup_doc()


def add_para(text: str = "", style: str | None = None, bold: bool = False, italic: bool = False) -> None:
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic


def add_heading(text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_table(headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
    if not rows:
        add_para("Not available in current run.", italic=True)
        return
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if widths is None:
        widths = [6.2 / len(headers)] * len(headers)
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(h)
        set_cell_shading(cell, "F2F4F7")
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.runs[0].bold = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            set_cell_margins(cells[i])
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if len(str(val)) < 18:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in table.rows:
        for i, width in enumerate(widths[: len(headers)]):
            row.cells[i].width = Inches(width)
    doc.add_paragraph()


def add_code_block(code_text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.15)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(code_text)
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(40, 40, 40)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F4F6F9")
    p._p.get_or_add_pPr().append(shd)


def add_figure(path: Path, caption: str, width: float = 6.1) -> bool:
    if not path.exists():
        return False
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph(f"Figure: {caption}")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)
    return True


# Title page
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_before = Pt(120)
r = title.add_run("SentiVerse AI")
r.bold = True
r.font.size = Pt(28)
r.font.color.rgb = RGBColor.from_string("0B2545")
subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
sr = subtitle.add_run("State-of-the-Art Voice-Enabled Multilingual Agentic Sentiment & Emotion Intelligence Platform")
sr.font.size = Pt(16)
sr.font.color.rgb = RGBColor.from_string("2E74B5")
for label in [
    "Course/Project Name: [Course/project name placeholder]",
    "Student Name: [Student name placeholder]",
    "Department: [Department placeholder]",
    "Supervisor/Teacher: [Supervisor/teacher placeholder]",
    f"Date: {date.today().isoformat()}",
]:
    p = doc.add_paragraph(label)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
doc.add_page_break()

add_heading("Table of Contents", 1)
p = doc.add_paragraph()
add_field(p, 'TOC \\o "1-3" \\h \\z \\u')
add_para("Note: In Microsoft Word, right-click the table of contents and choose Update Field if page numbers are not refreshed automatically.", italic=True)
doc.add_page_break()


PAGE_BREAK_BEFORE = {
    "7. System Architecture",
    "8. Dataset Description",
    "14. Feature Engineering",
    "16. Models Used",
    "20. Model Results",
    "22. Agentic AI Design",
    "25. Backend Implementation",
    "27. Dashboard and Visualizations",
    "29. Testing",
    "34. Conclusion",
    "35. References",
}


def chapter(title: str, text: str | None = None) -> None:
    if title in PAGE_BREAK_BEFORE:
        doc.add_page_break()
    add_heading(title, 1)
    if text:
        add_para(text)


chapter("1. Abstract", "SentiVerse AI is a multilingual sentiment and emotion intelligence platform built for Urdu/Nastaliq, Roman Urdu, English, and code-switched text. The system combines data cleaning, Urdu Unicode normalization, Roman Urdu spelling normalization, emoji handling, language and script detection, code-switch detection, feature engineering, hybrid classical machine learning, neural models, pretrained transformer inference, agentic reasoning, explainability, voice transcription, FastAPI services, and an Electron desktop interface. The project addresses a practical gap in low-resource multilingual NLP: users often express opinions in informal mixed language rather than clean English. SentiVerse AI handles text, CSV, and audio inputs, predicts sentiment and emotion, estimates confidence, identifies uncertainty, and explains its reasoning through matched words, feature signals, dataset references, and similar examples. The strongest current local model is the SOTA word-plus-character voting model when available in the current run; transformer fine-tuning is implemented but requires GPU for full-scale training. The system preserves dataset traceability and exposes dashboard-ready summaries for model performance and dataset transparency.")
chapter("2. Introduction", "Sentiment analysis classifies opinions as positive, negative, or neutral. Emotion analysis identifies affective states such as joy, sadness, anger, fear, and frustration. Multilingual NLP is harder because models must handle different scripts, vocabularies, spelling habits, and cultural expressions. Urdu and Roman Urdu add extra difficulty: the same word can be written in multiple forms, Urdu Unicode has variant characters, and Roman Urdu is informal and not standardized. Code-switched text mixes Urdu, Roman Urdu, and English in one sentence.")
chapter("3. Background and Motivation", "Urdu NLP is difficult because Urdu is a low-resource language compared with English, uses right-to-left Nastaliq script, and contains Unicode variants that may look similar but differ internally. Roman Urdu is difficult because it has no single spelling standard; for example, boht, bht, and bohaat may all mean bohat. Code-switching is difficult because one sentence may contain English syntax, Roman Urdu vocabulary, and Urdu sentiment expressions. Voice-enabled sentiment analysis is useful because users communicate through recordings, mobile voice notes, and spoken feedback.")
chapter("4. Problem Statement", "Existing systems struggle with multilingual, low-resource, code-switched, and voice-based sentiment and emotion analysis. They often assume English input, clean spelling, a single script, and direct text entry. They also frequently return predictions without explaining uncertainty or source evidence.")
chapter("5. Proposed Solution", "SentiVerse AI provides multilingual text analysis, voice/audio analysis, Agentic AI reasoning, explainable output, dataset traceability, and a dashboard GUI. User input moves through preprocessing, feature engineering, model routing, prediction, agentic reasoning, explainability, and GUI/API output. The system supports direct text, CSV bulk input, and audio transcription.")

chapter("6. Project Objectives")
for item in [
    "Build a multilingual sentiment and emotion system.",
    "Support Urdu, Roman Urdu, English, and code-switched text.",
    "Process text, CSV, and voice input.",
    "Use ML, deep learning, and SOTA transformer components.",
    "Provide explainable predictions with confidence and uncertainty.",
    "Build FastAPI backend and Electron frontend surfaces.",
]:
    add_para(item, style="List Bullet")

chapter("7. System Architecture")
add_para("Runtime flow: User Input -> Preprocessing -> Feature Engineering -> Model Routing -> Prediction -> Agentic Reasoning -> Explainability -> GUI/API Output.")
add_figure(architecture_fig, "User input to explainable GUI/API output pipeline.")

chapter("8. Dataset Description")
add_para(f"Final dataset size: {fmt_int(dataset_summary.get('total_rows'))}.")
add_para(f"Labeled rows before SOTA cleanup: {fmt_int(labeled_counts.get('remaining_labeled_rows')) if labeled_counts else 'Not available in current run'}.")
add_para(f"SOTA clean labeled rows: {fmt_int(sota_stats.get('cleaning', {}).get('final_rows')) if sota_stats else 'Not available in current run'}.")
add_heading("8.1 Source Dataset Inventory", 2)
add_table(
    ["Dataset", "Rows", "Text", "Sentiment", "Emotion", "Domain", "Status"],
    [
        [
            str(s.get("reference_name", s.get("file_name", ""))),
            fmt_int(s.get("rows")),
            str(s.get("detected_text_column") or ""),
            str(s.get("detected_sentiment_column") or ""),
            str(s.get("detected_emotion_column") or ""),
            str(s.get("detected_domain_column") or ""),
            str(s.get("processing_status") or ""),
        ]
        for s in source_datasets
    ],
    [1.7, 0.65, 0.75, 0.85, 0.85, 0.8, 0.75],
)
for heading, dist in [
    ("8.2 Sentiment Distribution", sentiment_distribution),
    ("8.3 Emotion Distribution", emotion_distribution),
    ("8.4 Language Distribution", language_distribution),
    ("8.5 Script Distribution", script_distribution),
    ("8.6 Source Distribution", source_distribution),
]:
    add_heading(heading, 2)
    add_table(["Value", "Rows"], [[k, fmt_int(v)] for k, v in list(dist.items())[:12]], [3.8, 1.3])
add_heading("8.7 Train/Validation/Test Split", 2)
add_table(["Split", "Rows"], [[k, fmt_int(v)] for k, v in split_rows.items()], [2.6, 1.4])

chapter("9. Dataset Sources", "The project uses the Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and an additional train.csv emotion dataset. Dataset traceability is preserved through source_dataset, original_file, dataset_reference, and source_type.")
chapter("10. Data Cleaning", "The cleaning layer removes nulls, handles duplicates, replaces URLs with URL_TOKEN, replaces usernames with USER_TOKEN, removes HTML, maps emoji into semantic tokens, filters corrupted text, and removes extremely weak text. Cleaning improves accuracy by reducing noise before vectorization and feature extraction.")
chapter("11. Urdu/Nastaliq Normalization", "Urdu normalization is especially important because Urdu uses Arabic-derived script with multiple Unicode variants. Two characters can look visually similar but have different code points, which causes token mismatch in TF-IDF and lexicon matching. SentiVerse AI normalizes variants such as ي to ی, ك to ک, ة to ہ, and ؤ to و. It also removes diacritics while preserving the actual Urdu text. This makes Urdu sentiment words more consistent and improves matching for words such as اچھی, خراب, بہت, and مایوس.")
add_code_block(trim_code(normalizer_snippet, 26))
chapter("12. Roman Urdu Normalization", "Roman Urdu is informal and highly variable. A single word can be typed in many ways: boht, bht, bohaat, and bohat all indicate the same intensifier. Similarly, nhi, ni, and nai map to nahi, while khraab and khrab map to kharab. Normalization reduces vocabulary fragmentation and improves the ability of TF-IDF and lexicon features to learn stable patterns.")
chapter("13. Language, Script, and Code-Switch Detection", "The system detects Urdu script, Latin/Roman script, mixed script, and code-switching. This matters because Urdu-only, Roman Urdu, English, and mixed-language inputs have different error patterns. The code-switch flag also helps the agent identify ambiguity and decide whether transformer routing or human review may be useful.")

chapter("14. Feature Engineering")
add_para(f"Feature artifact columns available in current run: {fmt_int(feature_summary.get('total_columns'))}. The system generates compact engineered signals for lexical behavior, Urdu script, Roman Urdu, code-switching, sentiment lexicons, emotion intensity, emoji, punctuation, negation, intensifiers, confidence, and explainability.")
add_table(
    ["Feature Group", "Example Features", "Purpose"],
    [
        ["Lexical", "char_count, word_count, lexical_diversity", "Capture length and vocabulary richness."],
        ["Urdu script", "matched_urdu_positive_count, urdu_sentiment_score", "Capture Urdu sentiment words and script behavior."],
        ["Roman Urdu", "roman_positive_count, roman_negative_count", "Capture informal Roman Urdu sentiment markers."],
        ["Code-switching", "code_switch_ratio, mixed_sentiment_flag", "Identify mixed-language ambiguity."],
        ["Emotion", "anger_intensity, sadness_intensity, joy_intensity", "Infer emotion from lexical and emoji cues."],
        ["Emoji/punctuation", "positive_emoji_count, punctuation_intensity", "Use expressive short-text signals."],
        ["Negation/intensifier", "negation_count, intensifier_count", "Adjust polarity and intensity."],
        ["Confidence/explainability", "confidence_signal_strength, uncertainty_score, needs_transformer_flag", "Support reasoning and routing."],
    ],
    [1.4, 2.5, 2.25],
)
chapter("15. Feature Engineering Example", "For the text 'یہ فلم بہت اچھی تھی', the system detects Urdu script, the positive Urdu word 'اچھی', the intensifier 'بہت', a positive sentiment score, and a likely positive prediction. This illustrates why handcrafted features are useful in low-resource multilingual NLP.")
chapter("16. Models Used")
for model_title, desc in [
    ("Logistic Regression Hybrid", "A linear classifier over TF-IDF and engineered features. It is fast, strong for sparse text, and interpretable."),
    ("Linear SVM Hybrid", "A max-margin linear model that often performs well on high-dimensional text data."),
    ("Naive Bayes Hybrid", "A probabilistic baseline that is efficient and useful for comparing stronger models."),
    ("Random Forest", "An ensemble of decision trees that can capture nonlinear feature interactions."),
    ("Gradient Boosting / XGBoost-style Boosting", "A boosting approach over engineered features that builds sequential learners to reduce errors."),
    ("MLP Neural Network", "A dense neural classifier using hidden layers and nonlinear learning. It is a deep-learning baseline over hybrid vectors."),
    ("Ensemble Voting Model", "Combines several models to improve robustness and reduce single-model bias."),
    ("Pretrained Transformer Model", "Cardiff multilingual XLM-R sentiment model provides multilingual transformer inference."),
    ("XLM-RoBERTa Fine-Tuning", "Fine-tuning adapts a pretrained multilingual transformer to the project dataset, useful for Urdu/Roman Urdu/code-switched input."),
    ("Multilingual BERT Backup", "mBERT can act as a fallback multilingual transformer architecture."),
    ("Whisper Voice Model", "Whisper/faster-whisper transcribes audio into text before sentiment and emotion analysis."),
]:
    add_heading(model_title, 2)
    add_para(desc)
chapter("17. Why These Models Were Used", "Classical ML models are fast and interpretable. Hybrid models combine TF-IDF with linguistic features. MLP provides a deep-learning baseline. Transformers provide SOTA multilingual understanding. Whisper adds voice transcription. Together, these choices balance classroom reproducibility with modern NLP capability.")
chapter("18. Model Training Methodology", "Training uses TF-IDF text features plus engineered numeric features. The hybrid vector is passed to classical classifiers, neural classifiers, or voting ensembles. Evaluation uses a held-out test split and records accuracy, precision, recall, macro F1, weighted behavior, and confusion matrices.")
chapter("19. Evaluation Metrics", "Accuracy measures overall correctness. Precision measures correctness among predictions for a class. Recall measures how many true examples of a class are found. Macro F1 treats all classes equally, which is important for imbalanced data. Weighted F1 accounts for class support. Confusion matrices show class-level mistakes.")
chapter("20. Model Results")
add_table(["Model", "Accuracy", "Precision", "Recall", "Macro F1", "Urdu", "Roman", "Code-switched"], metric_rows(), [1.65, 0.65, 0.65, 0.65, 0.65, 0.55, 0.6, 0.7])
if best_model:
    add_para(f"Best model in current metrics: {best_model[0]} with macro F1 {fmt_float(best_model[1].get('macro_f1'))}.", bold=True)
if model_chart:
    add_figure(model_chart, "Model comparison chart generated from current metrics.")
chapter("21. Why Accuracy Is Not 90% Yet", "Accuracy is limited by unknown labels, inconsistent emotion labels, code-switching difficulty, Roman Urdu spelling variation, noisy social media data, small Urdu-script sentiment subsets, and the fact that XLM-RoBERTa has not been fully fine-tuned on GPU in the current run.")
chapter("22. Agentic AI Design", "Agentic AI means the system does more than run a classifier. It preprocesses input, selects or routes models, estimates confidence, detects uncertainty, may retry with a transformer route, and returns a reasoning chain. Decision types are DIRECT, REQUERY, and HUMAN_REVIEW.")
add_code_block(trim_code(agent_snippet, 24))
chapter("23. Explainable AI", "Explainability includes matched positive, negative, negation, and uncertainty words; confidence labels; feature scores; dataset references; and similar learned examples. This makes the prediction understandable for a teacher, evaluator, or end user.")
chapter("24. Voice Engineering", "Voice analysis accepts uploaded audio or live microphone recordings in the application, transcribes speech with Whisper/faster-whisper, and sends the transcript into the same sentiment pipeline. Raw speech emotion modeling is not the core method; transcription plus multilingual NLP is the implemented workflow.")
chapter("25. Backend Implementation", "FastAPI endpoints include /health, /analyze-text, /analyze-voice, /analyze-csv, /dashboard-data, /model-metrics, /dataset-summary, /feature-summary, and /privacy-info.")
add_code_block(trim_code(api_snippet, 24))
chapter("26. GUI / Frontend Implementation", "The Electron frontend includes Home, Text Analysis, Voice Analysis, CSV Upload, Dashboard, Our Training Models, Explainability, Dataset & Privacy, and About pages. The UI supports model selection, SOTA Auto Best routing, confidence display, reasoning panels, dashboard charts, and privacy transparency.")
chapter("27. Dashboard and Visualizations")
for caption, path in figures:
    add_figure(path, caption)
chapter("28. Performance Optimization", "The backend uses summary JSON caching, lazy model loading, cached reference examples, and lazy transformer/Whisper initialization. Cached dashboard endpoints avoid reading million-row CSV files on every request. First model requests are slower because joblib or transformer weights load into memory; warm requests are faster.")
chapter("29. Testing")
testing_text = read_text(REPORTS / "final_testing_report.md")
add_para(testing_text[:2500] if testing_text else "Not available in current run.")
chapter("30. Privacy and Transparency", "Processing is local to the project environment. Dataset traceability is preserved. Audio uploads are temporary processing inputs rather than permanent dataset artifacts. Confidence is an estimate and uncertain predictions should be reviewed by a human.")
chapter("31. Limitations", "Full transformer fine-tuning needs GPU. Emotion label harmonization still needs work. Sarcasm remains difficult. Similar examples use lightweight matching. A full human review queue and production database are future improvements.")
chapter("32. Future Work", "Future improvements include GPU XLM-R fine-tuning, better emotion taxonomy, FAISS or ChromaDB vector search, human review queue, SQLite/PostgreSQL storage, deployment, authentication, and stronger voice emotion analysis.")
chapter("33. Important Code Snippets")
add_heading("Dataset cleaning function", 2)
add_code_block(trim_code(cleaner_snippet, 24))
add_heading("Feature extraction function", 2)
add_code_block(trim_code(feature_snippet, 24))
chapter("34. Conclusion", "SentiVerse AI is a complete multilingual sentiment and emotion platform. It handles Urdu, Roman Urdu, English, code-switched text, CSV files, and voice input; provides explainable predictions; and includes a desktop dashboard and API. The project is ready for teacher submission and future GPU-based transformer enhancement.")
chapter("35. References")
for ref in [
    "Conneau et al. XLM-R: Unsupervised Cross-lingual Representation Learning at Scale.",
    "Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.",
    "Radford et al. Whisper: Robust Speech Recognition via Large-Scale Weak Supervision.",
    "Hugging Face: cardiffnlp/twitter-xlm-roberta-base-sentiment.",
    "Hugging Face: FacebookAI/xlm-roberta-base.",
    "Hugging Face: google-bert/bert-base-multilingual-cased.",
    "Scikit-learn documentation for TF-IDF, Logistic Regression, SVM, Naive Bayes, Random Forest, Gradient Boosting, and MLPClassifier.",
    "Project datasets: Urdu Tweets Dataset, Roman Urdu NLP Sentiment Corpus, RU-EN Emotion Dataset, Daraz Reviews Dataset, and train.csv.",
]:
    add_para(ref, style="List Bullet")
if missing_notes:
    chapter("36. Honest Missing Data Notes")
    for note in missing_notes:
        add_para(note, style="List Bullet")

doc.save(OUT_DOCX)

log_lines = [
    "# Report Generation Log",
    "",
    f"Generated on: {date.today().isoformat()}",
    "",
    "## Files Read",
    "",
]
for name, exists in files_read:
    log_lines.append(f"- {name}: {'read' if exists else 'missing'}")
log_lines.extend(["", "## Figures Inserted", ""])
for caption, path in figures:
    log_lines.append(f"- {caption}: {path.relative_to(ROOT)}")
log_lines.extend(["", "## Tables Created", "", "- Source dataset inventory", "- Sentiment distribution", "- Emotion distribution", "- Language distribution", "- Script distribution", "- Source distribution", "- Train/validation/test split", "- Feature group table", "- Model comparison table", ""])
if missing_notes:
    log_lines.append("## Missing Data / Honest Notes")
    log_lines.append("")
    for note in missing_notes:
        log_lines.append(f"- {note}")
OUT_LOG.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

print(json.dumps({"docx": str(OUT_DOCX), "md": str(OUT_MD), "log": str(OUT_LOG), "figures": len(figures), "missing_notes": missing_notes}, indent=2, ensure_ascii=False))
