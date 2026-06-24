from pathlib import Path

SUPPORTED_AUDIO = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}


def validate_audio(path: str) -> Path:
    audio = Path(path)
    if not audio.exists():
        raise FileNotFoundError(path)
    if audio.suffix.lower() not in SUPPORTED_AUDIO:
        raise ValueError(f"Unsupported audio format: {audio.suffix}")
    return audio
