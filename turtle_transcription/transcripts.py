from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PARAGRAPH_SENTENCE_ENDINGS = (".", "?", "!")


@dataclass(frozen=True)
class TranscriptSegment:
    timestamp: datetime
    text: str


@dataclass(frozen=True)
class FileTranscriptSegment:
    start: float
    end: float
    text: str


def normalize_transcript_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def format_time(timestamp: datetime) -> str:
    return timestamp.strftime("%H:%M:%S")


def format_seconds(total_seconds: float) -> str:
    total_seconds = max(0, int(round(total_seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_live_transcript(
    segments: list[TranscriptSegment],
    max_segments_per_paragraph: int = 6,
    min_segments_before_sentence_break: int = 3,
) -> str:
    paragraphs: list[str] = []
    current_texts: list[str] = []
    paragraph_start: datetime | None = None
    paragraph_end: datetime | None = None

    def flush() -> None:
        nonlocal paragraph_start, paragraph_end, current_texts
        if not current_texts or paragraph_start is None or paragraph_end is None:
            return

        text = normalize_transcript_text(" ".join(current_texts))
        if text:
            paragraphs.append(
                f"[{format_time(paragraph_start)} - {format_time(paragraph_end)}] {text}"
            )

        current_texts = []
        paragraph_start = None
        paragraph_end = None

    for segment in segments:
        text = normalize_transcript_text(segment.text)
        if not text:
            continue

        if paragraph_start is None:
            paragraph_start = segment.timestamp

        paragraph_end = segment.timestamp
        current_texts.append(text)

        should_flush = (
            (
                text.endswith(PARAGRAPH_SENTENCE_ENDINGS)
                and len(current_texts) >= min_segments_before_sentence_break
            )
            or len(current_texts) >= max_segments_per_paragraph
        )
        if should_flush:
            flush()

    flush()
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def format_file_transcript(
    segments: list[FileTranscriptSegment],
    max_segments_per_paragraph: int = 4,
) -> str:
    paragraphs: list[str] = []
    current_segments: list[FileTranscriptSegment] = []

    def flush() -> None:
        nonlocal current_segments
        if not current_segments:
            return

        start = current_segments[0].start
        end = current_segments[-1].end
        text = normalize_transcript_text(
            " ".join(segment.text for segment in current_segments)
        )
        if text:
            paragraphs.append(f"[{format_seconds(start)} - {format_seconds(end)}] {text}")
        current_segments = []

    for segment in segments:
        text = normalize_transcript_text(segment.text)
        if not text:
            continue

        current_segments.append(
            FileTranscriptSegment(start=segment.start, end=segment.end, text=text)
        )
        should_flush = (
            text.endswith(PARAGRAPH_SENTENCE_ENDINGS)
            or len(current_segments) >= max_segments_per_paragraph
        )
        if should_flush:
            flush()

    flush()
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def write_live_transcript(
    transcript_path: Path,
    segments: list[TranscriptSegment],
) -> None:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(format_live_transcript(segments), encoding="utf-8")


def write_file_transcript(
    transcript_path: Path,
    segments: list[FileTranscriptSegment],
) -> None:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(format_file_transcript(segments), encoding="utf-8")
