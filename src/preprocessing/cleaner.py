import html
import re

from .emoji_handler import replace_emojis
from .transliteration import normalize_repeated_chars
from ..utils.helpers import collapse_spaces


PRESERVED_PUNCTUATION = r"!?؟.,،؛:;'\-"
URDU_BLOCKS = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"


def clean_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL_TOKEN ", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", " USER_TOKEN ", text)
    text = replace_emojis(text)
    text = re.sub(fr"[^\w\s{URDU_BLOCKS}{PRESERVED_PUNCTUATION}]", " ", text)
    text = normalize_repeated_chars(text)
    return collapse_spaces(text)


def is_corrupted(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    visible = re.sub(r"\s+", "", text)
    if not visible:
        return True
    controls = sum(1 for ch in visible if ord(ch) < 32)
    replacement = visible.count("\ufffd")
    return (controls + replacement) / max(len(visible), 1) > 0.2
