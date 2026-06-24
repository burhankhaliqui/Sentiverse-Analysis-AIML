def uncertainty_reasons(result: dict) -> list[str]:
    reasons = []
    features = result.get("features", {})
    if result.get("confidence", 1) < 0.55:
        reasons.append("Low model/heuristic confidence")
    if features.get("uncertainty_indicator_count", 0) > 0:
        reasons.append("Uncertainty terms detected")
    if features.get("sentiment_polarity_score", 0) == 0:
        reasons.append("Weak or balanced sentiment evidence")
    if result.get("sentiment") == "neutral" and abs(features.get("urdu_sentiment_score", 0)) > 0:
        reasons.append("Neutral prediction conflicts with Urdu sentiment lexicon")
    if result.get("code_switch_flag"):
        reasons.append("Code-switched language increases ambiguity")
    return reasons


def decision_type(result: dict) -> str:
    reasons = uncertainty_reasons(result)
    if result.get("confidence", 0) >= 0.70 and not reasons:
        return "DIRECT"
    if result.get("confidence", 0) >= 0.50:
        return "REQUERY"
    return "HUMAN_REVIEW"
