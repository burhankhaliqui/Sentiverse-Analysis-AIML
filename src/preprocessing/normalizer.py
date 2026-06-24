import re
import unicodedata

from .transliteration import normalize_roman_urdu
from ..utils.helpers import collapse_spaces


URDU_VARIANTS = {
    "ي": "ی",
    "ى": "ی",
    "ئ": "ی",
    "ك": "ک",
    "ة": "ہ",
    "ۀ": "ہ",
    "ۂ": "ہ",
    "ؤ": "و",
}


def normalize_urdu_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    for old, new in URDU_VARIANTS.items():
        text = text.replace(old, new)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    return text


def normalize_text(text: str) -> str:
    text = normalize_urdu_unicode(text)
    latinish = re.sub(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", " ", text)
    if re.search(r"[A-Za-z]", latinish):
        text = normalize_roman_urdu(text)
    return collapse_spaces(text)
