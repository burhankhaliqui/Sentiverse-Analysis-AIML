import re

from ..preprocessing.language_detector import is_code_switched


def code_switch_feature_dict(text: str) -> dict:
    text = text or ""
    latin = len(re.findall(r"[A-Za-z]+", text))
    urdu = len(re.findall(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+", text))
    total = max(latin + urdu, 1)
    return {
        "latin_token_count": latin,
        "urdu_token_count": urdu,
        "urdu_token_ratio": urdu / total,
        "code_switch_ratio": min(latin, urdu) / total if latin and urdu else 0.0,
        "has_urdu_script": int(urdu > 0),
        "has_latin_script": int(latin > 0),
        "code_switch_flag_feature": int(is_code_switched(text)),
        "mixed_sentiment_flag": int(latin > 0 and urdu > 0),
    }
