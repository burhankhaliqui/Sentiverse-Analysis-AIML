def augment_context(text: str, result: dict) -> str:
    language = result.get("language", "unknown")
    return f"{text} [context: language={language}; task=sentiment_emotion; preserve code-switch meaning]"
