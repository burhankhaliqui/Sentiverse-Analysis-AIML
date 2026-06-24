from .lexical_features import APPRECIATION, COMPLAINT, NEGATIONS, UNCERTAINTY


def matched_terms(text: str) -> dict:
    words = set((text or "").lower().split())
    return {
        "matched_positive_terms": sorted(words & APPRECIATION),
        "matched_negative_terms": sorted(words & COMPLAINT),
        "matched_negations": sorted(words & NEGATIONS),
        "matched_uncertainty_terms": sorted(words & UNCERTAINTY),
    }


def explainability_feature_dict(text: str) -> dict:
    terms = matched_terms(text)
    return {
        "matched_positive_count": len(terms["matched_positive_terms"]),
        "matched_negative_count": len(terms["matched_negative_terms"]),
        "matched_negation_count": len(terms["matched_negations"]),
        "matched_uncertainty_count": len(terms["matched_uncertainty_terms"]),
        "has_reasonable_signal": int(any(terms.values())),
    }
