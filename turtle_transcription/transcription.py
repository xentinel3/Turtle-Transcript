from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from turtle_transcription.gpu import configure_nvidia_dll_paths
from turtle_transcription.transcripts import FileTranscriptSegment


@dataclass(frozen=True)
class TranscriptionConfig:
    model_name: str
    device: str
    compute_type: str
    language: str
    beam_size: int


@dataclass(frozen=True)
class TranscriptionResult:
    segments: list[FileTranscriptSegment]
    detected_language: str
    language_probability: float
    duration: float


def load_model(config: TranscriptionConfig):
    configure_nvidia_dll_paths()
    from faster_whisper import WhisperModel

    return WhisperModel(
        config.model_name,
        device=config.device,
        compute_type=config.compute_type,
    )


def transcribe_audio(model: object, audio: str | Path | np.ndarray, config: TranscriptionConfig) -> TranscriptionResult:
    whisper_language = None if config.language == "auto" else config.language
    segments, info = model.transcribe(
        str(audio) if isinstance(audio, Path) else audio,
        language=whisper_language,
        beam_size=config.beam_size,
        vad_filter=True,
        condition_on_previous_text=True,
    )

    file_segments = [
        FileTranscriptSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text.strip(),
        )
        for segment in segments
        if segment.text.strip()
    ]
    return TranscriptionResult(
        segments=file_segments,
        detected_language=info.language,
        language_probability=info.language_probability,
        duration=info.duration,
    )


def transcribe_live_chunk(
    model: object,
    audio: np.ndarray,
    config: TranscriptionConfig,
) -> list[str]:
    whisper_language = None if config.language == "auto" else config.language
    segments, _info = model.transcribe(
        audio,
        language=whisper_language,
        beam_size=config.beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return [segment.text.strip() for segment in segments if segment.text.strip()]
