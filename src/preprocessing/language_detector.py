import re

URDU_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
ROMAN_URDU_WORDS = {
    "acha", "bohat", "kharab", "zabardast", "bakwas", "bekar", "nahi", "hai", "tha",
    "thi", "hain", "mujhe", "mera", "apka", "kiya", "kya", "bhi", "aur", "lekin",
    "delivery", "service", "quality",
}
ENGLISH_MARKERS = {"the", "is", "are", "very", "good", "bad", "not", "and", "but", "with", "product", "service"}


def detect_script(text: str) -> str:
    has_urdu = bool(URDU_RE.search(text or ""))
    has_latin = bool(LATIN_RE.search(text or ""))
    if has_urdu and has_latin:
        return "mixed"
    if has_urdu:
        return "urdu"
    if has_latin:
        return "latin"
    return "unknown"


def detect_language(text: str) -> str:
    words = set(re.findall(r"[A-Za-z]+", (text or "").lower()))
    script = detect_script(text)
    if script == "urdu":
        return "urdu"
    roman_hits = len(words & ROMAN_URDU_WORDS)
    english_hits = len(words & ENGLISH_MARKERS)
    if script == "mixed":
        return "urdu_english_code_switched"
    if roman_hits and english_hits:
        return "roman_urdu_english_code_switched"
    if roman_hits:
        return "roman_urdu"
    if english_hits:
        return "english"
    return "unknown"


def is_code_switched(text: str) -> bool:
    lang = detect_language(text)
    return "code_switched" in lang or detect_script(text) == "mixed"
