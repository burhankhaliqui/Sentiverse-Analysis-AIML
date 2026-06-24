from ..explainability.prediction_explainer import explain_prediction


def build_reasoning_chain(result: dict) -> list[str]:
    explanation = explain_prediction(result)
    chain = [
        f"Detected language/script: {result.get('language')} / {result.get('script')}",
        f"Sentiment evidence score: {result.get('features', {}).get('sentiment_polarity_score', 0)}",
        f"Emotion selected from intensity features: {result.get('emotion')}",
        f"Confidence label: {result.get('confidence_label')} ({result.get('confidence')})",
    ]
    chain.extend(explanation["reasoning"])
    return chain
