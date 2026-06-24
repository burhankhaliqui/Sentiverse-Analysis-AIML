from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from ..feature_engineering.feature_pipeline import build_features_for_text
from ..preprocessing.cleaner import clean_text
from ..preprocessing.language_detector import detect_language, detect_script, is_code_switched
from ..preprocessing.normalizer import normalize_text
from ..utils.paths import MODELS_DIR
from .confidence_engine import confidence_label, heuristic_confidence
from .transformer_model import TransformerSentimentPipeline


MODEL_ALIASES = {
    "sota": "sota_clean/sota_voting_word_char.joblib",
    "sota_voting": "sota_clean/sota_voting_word_char.joblib",
    "sota_logistic": "sota_clean/sota_logistic_word_char.joblib",
    "sota_svm": "sota_clean/sota_linear_svm_word_char.joblib",
    "logistic_regression": "logistic_regression_hybrid.joblib",
    "svm": "linear_svm_hybrid.joblib",
    "random_forest": "random_forest_hybrid.joblib",
    "naive_bayes": "naive_bayes_hybrid.joblib",
    "neural_network": "mlp_neural_network.joblib",
}


class InferenceEngine:
    def __init__(self, model_path: str | Path | None = None):
        self.models: dict[str, object] = {}
        self._transformer: TransformerSentimentPipeline | None = None
        baseline_dir = MODELS_DIR / "baseline"
        self.model_paths = {
            key: Path(model_path) if model_path and key in {"logistic_regression", "sota"} else (MODELS_DIR / file_name if "/" in file_name else baseline_dir / file_name)
            for key, file_name in MODEL_ALIASES.items()
        }

    @property
    def transformer(self) -> TransformerSentimentPipeline:
        if self._transformer is None:
            self._transformer = TransformerSentimentPipeline()
        return self._transformer

    def _get_model(self, model_key: str):
        if model_key in self.models:
            return self.models[model_key]
        path = self.model_paths.get(model_key)
        if path and path.exists():
            self.models[model_key] = joblib.load(path)
            return self.models[model_key]
        return None

    def predict(self, text: str, model_choice: str = "auto") -> dict:
        cleaned = clean_text(text)
        normalized = normalize_text(cleaned)
        features = build_features_for_text(normalized)
        language = detect_language(normalized)
        script = detect_script(normalized)
        code_switch = is_code_switched(normalized)
        choice = (model_choice or "auto").lower().replace(" ", "_").replace("-", "_")
        use_transformer = choice in {"xlm_roberta", "transformer"}

        sentiment, model_conf, model_used, decision_reason = self._predict_with_route(normalized, features, choice, use_transformer)
        lexicon_score = features.get("sentiment_polarity_score", 0)
        if features.get("negation_count", 0) and lexicon_score != 0:
            sentiment = "positive" if lexicon_score > 0 else "negative"
            decision_reason = f"{decision_reason}+negation_scope_override"
        if sentiment == "neutral" and abs(lexicon_score) >= 1:
            sentiment = "positive" if lexicon_score > 0 else "negative"
            features["neutral_reconsidered_by_lexicon"] = 1
        else:
            features["neutral_reconsidered_by_lexicon"] = 0
        emotion = self._infer_emotion(features)
        confidence = heuristic_confidence(features, model_conf)
        return {
            "text": text,
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "language": language,
            "script": script,
            "code_switch_flag": code_switch,
            "sentiment": sentiment,
            "emotion": emotion,
            "confidence": round(confidence, 3),
            "confidence_label": confidence_label(confidence),
            "model_used": model_used,
            "routing_reason": decision_reason,
            "features": features,
        }

    def _predict_with_route(self, normalized: str, features: dict, choice: str, use_transformer: bool) -> tuple[str, float | None, str, str]:
        if use_transformer:
            transformed = self.transformer.predict(normalized)
            if transformed.get("ok"):
                return transformed["sentiment"], transformed.get("confidence"), transformed["model"], "transformer_selected_for_multilingual_or_uncertain_input"
        model_key = "sota" if choice == "auto" else choice if choice in MODEL_ALIASES else "sota"
        model = self._get_model(model_key) or self._get_model("logistic_regression")
        if model is not None:
            row = pd.DataFrame([{**features, "normalized_text": normalized}])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(row)[0]
                labels = list(model.classes_)
                best = int(probs.argmax())
                return str(labels[best]), float(probs[best]), model_key, "classical_model_route"
            return str(model.predict(row)[0]), 0.74, model_key, "classical_model_route"
        polarity = features["sentiment_polarity_score"]
        sentiment = "positive" if polarity > 0 else "negative" if polarity < 0 else "neutral"
        return sentiment, None, "lexicon_fallback", "no_trained_model_available"

    @staticmethod
    def _infer_emotion(features: dict) -> str:
        scores = {
            "anger": features.get("anger_intensity", 0),
            "sadness": features.get("sadness_intensity", 0),
            "joy": features.get("joy_intensity", 0),
            "fear": features.get("fear_intensity", 0),
            "frustration": features.get("frustration_score", 0),
        }
        emotion, score = max(scores.items(), key=lambda item: item[1])
        return emotion if score > 0 else "neutral"
