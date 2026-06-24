from .lexical_features import APPRECIATION, COMPLAINT


ANGER = {"angry", "ghussa", "gussa", "hate", "fraud", "scam", "غصہ", "نفرت", "دھوکہ", "anger_emoji"}
SADNESS = {"sad", "hurt", "cry", "afsoos", "مایوس", "پریشان", "اداس", "sadness_emoji"}
JOY = {"happy", "love", "acha", "zabardast", "excellent", "خوش", "محبت", "بہترین", "لاجواب", "positive_emoji"}
FEAR = {"fear", "worried", "dar", "scared", "risk", "خوف", "ڈر", "پریشان"}


def emotion_feature_dict(text: str) -> dict:
    lowered = (text or "").lower()
    words = set(lowered.split())
    anger = len(words & ANGER) + lowered.count("anger_emoji")
    sadness = len(words & SADNESS) + lowered.count("sadness_emoji")
    joy = len(words & JOY) + lowered.count("positive_emoji")
    fear = len(words & FEAR)
    complaint = len(words & COMPLAINT)
    appreciation = len(words & APPRECIATION)
    return {
        "anger_intensity": anger,
        "sadness_intensity": sadness,
        "joy_intensity": joy + appreciation,
        "fear_intensity": fear,
        "emotion_intensity": anger + sadness + joy + fear + appreciation,
        "frustration_score": anger + complaint,
    }
