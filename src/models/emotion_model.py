from .inference_engine import InferenceEngine


class EmotionModel:
    def __init__(self):
        self.engine = InferenceEngine()

    def predict(self, text: str) -> str:
        return self.engine.predict(text)["emotion"]
