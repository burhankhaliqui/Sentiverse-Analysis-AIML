from __future__ import annotations

from ..explainability.reference_mapper import ReferenceMapper
from ..explainability.prediction_explainer import explain_prediction
from ..models.inference_engine import InferenceEngine
from .reasoning_engine import build_reasoning_chain
from .self_correction import self_correct
from .uncertainty_handler import decision_type, uncertainty_reasons


class SentiverseAgent:
    def __init__(self, model_path: str | None = None):
        self.engine = InferenceEngine(model_path)
        self.references = ReferenceMapper()

    def analyze(self, text: str, model_choice: str = "auto") -> dict:
        result = self.engine.predict(text, model_choice=model_choice)
        decision = decision_type(result)
        if decision == "REQUERY":
            retry = self.engine.predict(text, model_choice="xlm_roberta")
            result = self_correct(result, retry)
            decision = decision_type(result)
        result["decision_type"] = decision
        result["uncertainty_reasons"] = uncertainty_reasons(result)
        result["reasoning_chain"] = build_reasoning_chain(result)
        result["matched_words"] = explain_prediction(result)["matched_terms"]
        result["uncertainty"] = {"score": result.get("features", {}).get("uncertainty_score", 0), "reasons": result["uncertainty_reasons"]}
        result["reference_sources"] = self.references.reference_sources(result)
        result["similar_examples"] = self.references.similar_examples(result.get("normalized_text", ""))
        return result
