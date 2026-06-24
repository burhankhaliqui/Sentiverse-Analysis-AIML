from .audio_handler import validate_audio
from .whisper_engine import WhisperEngine
from ..agentic_ai.agent_core import SentiverseAgent


class SpeechPipeline:
    def __init__(self):
        self.whisper = WhisperEngine()
        self.agent = SentiverseAgent()

    def analyze_audio(self, audio_path: str) -> dict:
        validate_audio(audio_path)
        transcript = self.whisper.transcribe(audio_path)
        if transcript.get("error"):
            return {
                "transcription": transcript,
                "sentiment": "unknown",
                "emotion": "unknown",
                "confidence": 0.0,
                "confidence_label": "low",
                "language": transcript.get("language", "unknown"),
                "script": "unknown",
                "reasoning_chain": ["Voice transcription failed before NLP analysis."],
                "reference_sources": [],
                "similar_examples": [],
                "decision_type": "HUMAN_REVIEW",
                "error": transcript["error"],
            }
        result = self.agent.analyze(transcript.get("text", ""))
        result["transcription"] = transcript
        return result
