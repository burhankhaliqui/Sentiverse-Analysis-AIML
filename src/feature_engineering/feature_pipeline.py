from __future__ import annotations

import pandas as pd

from ..preprocessing.emoji_handler import count_emoji_tokens
from .code_switch_features import code_switch_feature_dict
from .emotion_features import emotion_feature_dict
from .explainability_features import explainability_feature_dict
from .lexical_features import lexical_feature_dict


def build_features_for_text(text: str) -> dict:
    features = {}
    for builder in [
        lexical_feature_dict,
        emotion_feature_dict,
        code_switch_feature_dict,
        explainability_feature_dict,
        count_emoji_tokens,
    ]:
        features.update(builder(text or ""))
    positive_signal = features.get("appreciation_keyword_count", 0) + features.get("positive_emoji_count", 0)
    negative_signal = features.get("complaint_keyword_count", 0) + features.get("anger_emoji_count", 0) + features.get("sadness_emoji_count", 0)
    base_score = positive_signal - negative_signal
    adjusted = features.get("negation_adjusted_sentiment_score", base_score)
    features["sentiment_polarity_score"] = adjusted if adjusted != 0 else base_score
    features["confidence_signal_strength"] = abs(features["sentiment_polarity_score"]) + features.get("emotion_intensity", 0) + features.get("matched_urdu_positive_count", 0) + features.get("matched_urdu_negative_count", 0)
    features["reference_signal_score"] = positive_signal + negative_signal + features.get("matched_uncertainty_count", 0)
    features["lexicon_margin"] = abs(features.get("appreciation_keyword_count", 0) - features.get("complaint_keyword_count", 0))
    features["needs_transformer_flag"] = int(features.get("code_switch_ratio", 0) > 0 or features.get("uncertainty_score", 0) > 0)
    return features


def build_feature_frame(df: pd.DataFrame, text_col: str = "normalized_text") -> pd.DataFrame:
    rows = [build_features_for_text(text) for text in df[text_col].fillna("")]
    return pd.DataFrame(rows)
