from ..feature_engineering.explainability_features import matched_terms
from ..feature_engineering.lexical_features import ROMAN_NEGATIVE, ROMAN_POSITIVE, URDU_NEGATIVE, URDU_POSITIVE


def explain_prediction(result: dict) -> dict:
    text = result.get("normalized_text", "")
    terms = matched_terms(text)
    words = set(text.lower().split())
    urdu_words = set(text.split())
    terms["matched_urdu_positive_terms"] = sorted(urdu_words & URDU_POSITIVE)
    terms["matched_urdu_negative_terms"] = sorted(urdu_words & URDU_NEGATIVE)
    terms["matched_roman_positive_terms"] = sorted(words & ROMAN_POSITIVE)
    terms["matched_roman_negative_terms"] = sorted(words & ROMAN_NEGATIVE)
    reasoning = []
    negative_terms = terms["matched_negative_terms"] + terms["matched_urdu_negative_terms"] + terms["matched_roman_negative_terms"]
    positive_terms = terms["matched_positive_terms"] + terms["matched_urdu_positive_terms"] + terms["matched_roman_positive_terms"]
    if negative_terms:
        reasoning.append("Detected complaint/negative lexicon: " + ", ".join(sorted(set(negative_terms))))
    if positive_terms:
        reasoning.append("Detected appreciation/positive lexicon: " + ", ".join(sorted(set(positive_terms))))
    if terms["matched_negations"]:
        reasoning.append("Negation terms may invert or weaken sentiment: " + ", ".join(terms["matched_negations"]))
    if not reasoning:
        reasoning.append("Prediction used distributional text features and weak lexical evidence")
    return {"matched_terms": terms, "reasoning": reasoning}
