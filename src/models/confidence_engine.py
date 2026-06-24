def confidence_label(score: float) -> str:
    if score >= 0.80:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def heuristic_confidence(features: dict, model_margin: float | None = None) -> float:
    signal = features.get("confidence_signal_strength", 0)
    uncertainty = features.get("uncertainty_score", features.get("uncertainty_indicator_count", 0))
    base = 0.52 + min(signal, 5) * 0.07 - min(uncertainty, 4) * 0.06
    if model_margin is not None:
        base = (base + model_margin) / 2
    return max(0.05, min(0.98, base))
