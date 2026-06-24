class WhisperEngine:
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.model = None

    def transcribe(self, audio_path: str) -> dict:
        try:
            from faster_whisper import WhisperModel
            if self.model is None:
                self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            segments, info = self.model.transcribe(audio_path)
            text = " ".join(segment.text.strip() for segment in segments)
            return {"text": text, "language": info.language, "duration": info.duration}
        except Exception as exc:
            return {"text": "", "language": "unknown", "duration": 0, "error": str(exc)}
