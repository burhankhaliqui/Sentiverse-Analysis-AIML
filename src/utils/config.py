MASTER_COLUMNS = [
    "id", "text", "cleaned_text", "normalized_text", "language", "script", "domain",
    "sentiment", "emotion", "source_dataset", "original_file", "dataset_reference",
    "source_type", "confidence_label", "text_length", "code_switch_flag",
]

SENTIMENT_LABELS = {"positive", "negative", "neutral", "mixed"}
EMOTION_LABELS = {
    "joy", "sadness", "anger", "fear", "surprise", "disgust", "frustration",
    "trust", "love", "neutral", "sarcasm", "anticipation",
}

TEXT_HINTS = ["text", "review", "sentence", "comment", "tweet", "feedback", "utterance", "message", "content", "body"]
SENTIMENT_HINTS = ["sentiment", "polarity", "label", "class", "target", "rating"]
EMOTION_HINTS = ["emotion", "emotions", "feeling", "mood", "affect"]
DOMAIN_HINTS = ["domain", "category", "source", "platform", "topic", "product", "type"]
