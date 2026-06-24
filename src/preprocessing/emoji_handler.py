EMOJI_MAP = {
    "😊": " positive_emoji ", "😍": " positive_emoji ", "❤": " positive_emoji ", "❤️": " positive_emoji ",
    "👍": " positive_emoji ", "😡": " anger_emoji ", "😠": " anger_emoji ", "🤬": " anger_emoji ",
    "😭": " sadness_emoji ", "😢": " sadness_emoji ", "😞": " sadness_emoji ",
    "😂": " sarcasm_emoji ", "🤣": " sarcasm_emoji ", "🙄": " sarcasm_emoji ",
    "😮": " surprise_emoji ", "😱": " fear_emoji ",
}


def replace_emojis(text: str) -> str:
    for emoji, token in EMOJI_MAP.items():
        text = text.replace(emoji, token)
    return text


def count_emoji_tokens(text: str) -> dict:
    return {
        "positive_emoji_count": text.count("positive_emoji"),
        "anger_emoji_count": text.count("anger_emoji"),
        "sadness_emoji_count": text.count("sadness_emoji"),
        "sarcasm_emoji_count": text.count("sarcasm_emoji"),
    }
