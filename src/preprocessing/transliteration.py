import re

ROMAN_URDU_NORMALIZATION = {
    r"\bach+a+\b": "acha",
    r"\bach+i+\b": "acha",
    r"\bbo+h+a*t+\b": "bohat",
    r"\bbht+\b": "bohat",
    r"\bkh+r+a*b+\b": "kharab",
    r"\bn+h+i+\b": "nahi",
    r"\bni+\b": "nahi",
    r"\bnai+\b": "nahi",
    r"\bbo+h+t+\b": "bohat",
    r"\bz+a*b+a*r+d+a*s+t+\b": "zabardast",
    r"\bzbrdst\b": "zabardast",
    r"\bbakw+a+s+\b": "bakwas",
    r"\bbek+a+r+\b": "bekar",
    r"\bmeheng+a+\b": "mehnga",
    r"\bmahenga+\b": "mehnga",
    r"\bsahe+\b": "sahi",
    r"\bthe+k+\b": "theek",
}


def normalize_repeated_chars(text: str) -> str:
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)


def normalize_roman_urdu(text: str) -> str:
    output = text.lower()
    output = normalize_repeated_chars(output)
    for pattern, replacement in ROMAN_URDU_NORMALIZATION.items():
        output = re.sub(pattern, replacement, output)
    return output
