from __future__ import annotations

from datetime import datetime
from pathlib import Path

from turtle_transcription.config import CAPTURE_DIR, TRANSCRIPT_DIR


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def default_live_transcript_path() -> Path:
    return TRANSCRIPT_DIR / f"live-transcript-{timestamp()}.txt"


def default_final_transcript_path() -> Path:
    return TRANSCRIPT_DIR / f"final-transcript-{timestamp()}.txt"


def default_session_audio_path() -> Path:
    return CAPTURE_DIR / f"live-session-{timestamp()}.wav"


def default_capture_test_path(source: str) -> Path:
    return CAPTURE_DIR / f"{source}-test-{timestamp()}.wav"
