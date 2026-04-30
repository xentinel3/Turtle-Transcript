from __future__ import annotations

import queue
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from turtle_transcription.audio import peak, prepare_for_transcription, source_capture_worker
from turtle_transcription.config import TARGET_SAMPLE_RATE
from turtle_transcription.paths import (
    default_final_transcript_path,
    default_live_transcript_path,
    default_session_audio_path,
)
from turtle_transcription.services import polish_transcript
from turtle_transcription.transcription import (
    TranscriptionConfig,
    load_model,
    transcribe_live_chunk,
)
from turtle_transcription.transcripts import (
    TranscriptSegment,
    normalize_transcript_text,
    write_live_transcript,
)


@dataclass(frozen=True)
class LiveSessionConfig:
    source: str
    system_device_name: str | None
    microphone_device_name: str | None
    chunk_seconds: float
    min_peak: float
    queue_size: int
    output_path: Path | None
    audio_output_path: Path | None
    polish_on_stop: bool
    final_output_path: Path | None
    transcription: TranscriptionConfig


@dataclass(frozen=True)
class LiveSessionResult:
    transcript_path: Path
    audio_path: Path | None
    final_transcript_path: Path | None


LiveTextCallback = Callable[[str, str], None]
StatusCallback = Callable[[str], None]
RICH_MARKUP_PATTERN = re.compile(r"\[/?[a-zA-Z][^\]]*\]")


def clean_status_text(text: str) -> str:
    return RICH_MARKUP_PATTERN.sub("", text).strip()


class LiveTranscriptionEngine:
    def __init__(
        self,
        config: LiveSessionConfig,
        on_text: LiveTextCallback,
        on_status: StatusCallback,
    ) -> None:
        self.config = config
        self.on_text = on_text
        self.on_status = lambda status: on_status(clean_status_text(status))
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> LiveSessionResult:
        self.on_status("Loading transcription model")
        model = load_model(self.config.transcription)

        transcript_path = self.config.output_path or default_live_transcript_path()
        session_audio_path = self.config.audio_output_path or default_session_audio_path()
        final_transcript_path = (
            self.config.final_output_path or default_final_transcript_path()
        )
        transcript_segments: list[TranscriptSegment] = []
        session_audio_chunks: list[np.ndarray] = []

        audio_queue: queue.Queue = queue.Queue(maxsize=self.config.queue_size)
        error_queue: queue.Queue = queue.Queue()
        capture_thread = threading.Thread(
            target=source_capture_worker,
            args=(
                self.config.source,
                self.config.system_device_name,
                self.config.microphone_device_name,
                self.config.chunk_seconds,
                audio_queue,
                error_queue,
                self._stop_event,
            ),
            daemon=True,
        )
        capture_thread.start()
        self.on_status("Listening")

        try:
            while not self._stop_event.is_set():
                try:
                    error = error_queue.get_nowait()
                except queue.Empty:
                    error = None
                if error is not None:
                    raise RuntimeError("Audio capture failed.") from error

                try:
                    captured_at, raw_samples = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                audio = prepare_for_transcription(raw_samples)
                session_audio_chunks.append(audio)
                chunk_peak = peak(audio)
                if chunk_peak < self.config.min_peak:
                    continue

                texts = transcribe_live_chunk(model, audio, self.config.transcription)
                if not texts:
                    continue

                text = normalize_transcript_text(" ".join(texts))
                if not text:
                    continue

                transcript_segments.append(
                    TranscriptSegment(timestamp=captured_at, text=text)
                )
                self.on_text(captured_at.strftime("%H:%M:%S"), text)
        finally:
            self._stop_event.set()
            capture_thread.join(timeout=1.0)

        self.on_status("Saving transcript")
        write_live_transcript(transcript_path, transcript_segments)

        saved_audio_path: Path | None = None
        saved_final_path: Path | None = None
        if session_audio_chunks:
            self.on_status("Saving session audio")
            session_audio_path.parent.mkdir(parents=True, exist_ok=True)
            session_audio = np.concatenate(session_audio_chunks)
            sf.write(session_audio_path, session_audio, TARGET_SAMPLE_RATE)
            saved_audio_path = session_audio_path

        if self.config.polish_on_stop and saved_audio_path is not None:
            self.on_status("Computing final transcript")
            polish_transcript(
                audio_path=saved_audio_path,
                output_path=final_transcript_path,
                config=TranscriptionConfig(
                    model_name="large-v3",
                    device=self.config.transcription.device,
                    compute_type=self.config.transcription.compute_type,
                    language=self.config.transcription.language,
                    beam_size=5,
                ),
                console=_StatusConsole(self.on_status),
            )
            saved_final_path = final_transcript_path

        self.on_status("Stopped")
        return LiveSessionResult(
            transcript_path=transcript_path,
            audio_path=saved_audio_path,
            final_transcript_path=saved_final_path,
        )


class _StatusConsole:
    def __init__(self, on_status: StatusCallback) -> None:
        self.on_status = on_status

    def print(self, *objects: object, **_kwargs: object) -> None:
        text = clean_status_text(" ".join(str(item) for item in objects))
        if text:
            self.on_status(text)
