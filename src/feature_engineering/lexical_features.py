import re


NEGATIONS = {"not", "no", "never", "nahi", "na", "mat", "ni", "nahin", "نہیں", "نہ", "مت"}
INTENSIFIERS = {"very", "too", "so", "bohat", "bht", "bahut", "extremely", "انتہائی", "بہت", "زیادہ"}
COMPLAINT = {"slow", "late", "kharab", "bakwas", "bekar", "poor", "bad", "issue", "problem", "broken", "fake"}
APPRECIATION = {"good", "great", "best", "acha", "zabardast", "excellent", "love", "amazing", "satisfied"}
URDU_POSITIVE = {
    "اچھا", "اچھی", "بہترین", "شاندار", "زبردست", "عمدہ", "خوش", "پسند", "مزیدار",
    "لاجواب", "محبت", "کامیاب", "کمال", "خوبصورت", "بہتر", "اعلی",
}
URDU_NEGATIVE = {
    "خراب", "بیکار", "بدترین", "مایوس", "نفرت", "پریشان", "غصہ", "دھوکہ", "ناکام",
    "کمزور", "برا", "بری", "مسئلہ", "دیر", "جعلی", "فضول",
}
ROMAN_POSITIVE = APPRECIATION | {"ala", "umda", "behtareen", "shandar", "pasand", "khush", "lajawab", "mazedar"}
ROMAN_NEGATIVE = COMPLAINT | {"ghatia", "dhoka", "fraud", "mayoos", "nafrat", "pareshan", "fazool"}
UNCERTAINTY = {"maybe", "perhaps", "shayad", "lagta", "unsure", "confused", "possibly", "شاید", "لگتا"}
SARCASM = {"lol", "haha", "yeah right", "wah", "واہ", "sarcasm_emoji"}


def _negation_adjusted(raw_score: int, words: list[str]) -> int:
    if raw_score == 0:
        return 0
    for idx, word in enumerate(words):
        if word not in NEGATIONS:
            continue
        window = words[max(0, idx - 3):idx + 4]
        has_sentiment = any(token in ROMAN_POSITIVE or token in ROMAN_NEGATIVE or token in URDU_POSITIVE or token in URDU_NEGATIVE for token in window)
        if has_sentiment:
            return -raw_score
    return raw_score


def lexical_feature_dict(text: str) -> dict:
    text = text or ""
    lowered = text.lower()
    words = re.findall(r"[\w\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+", lowered)
    urdu_words = re.findall(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+", text)
    chars = len(text)
    word_count = len(words)
    unique_words = len(set(words))
    avg_word_length = sum(map(len, words)) / max(word_count, 1)
    roman_positive = sum(w in ROMAN_POSITIVE for w in words)
    roman_negative = sum(w in ROMAN_NEGATIVE for w in words)
    urdu_positive = sum(w in URDU_POSITIVE for w in urdu_words)
    urdu_negative = sum(w in URDU_NEGATIVE for w in urdu_words)
    negation_count = sum(w in NEGATIONS for w in words)
    raw_sentiment_score = roman_positive + urdu_positive - roman_negative - urdu_negative
    negated_score = _negation_adjusted(raw_sentiment_score, words)
    uncertainty_hits = sum(w in UNCERTAINTY for w in words)
    sarcasm_hits = sum(token in lowered for token in SARCASM)
    question_count = text.count("?") + text.count("؟")
    return {
        "char_count": chars,
        "word_count": word_count,
        "unique_word_count": unique_words,
        "avg_word_length": avg_word_length,
        "lexical_diversity": unique_words / max(word_count, 1),
        "negation_count": negation_count,
        "intensifier_count": sum(w in INTENSIFIERS for w in words),
        "complaint_keyword_count": roman_negative + urdu_negative,
        "appreciation_keyword_count": roman_positive + urdu_positive,
        "uncertainty_indicator_count": uncertainty_hits,
        "sarcasm_indicator_count": sarcasm_hits,
        "exclamation_count": text.count("!"),
        "question_count": question_count,
        "punctuation_intensity": sum(text.count(p) for p in "!?؟.,،؛:;") / max(chars, 1),
        "question_density": question_count / max(word_count, 1),
        "repeated_character_score": len(re.findall(r"([A-Za-z])\1{2,}", text)) / max(word_count, 1),
        "matched_urdu_positive_count": urdu_positive,
        "matched_urdu_negative_count": urdu_negative,
        "urdu_sentiment_score": urdu_positive - urdu_negative,
        "roman_positive_count": roman_positive,
        "roman_negative_count": roman_negative,
        "negation_adjusted_sentiment_score": negated_score,
        "uncertainty_score": uncertainty_hits + sarcasm_hits,
    }
