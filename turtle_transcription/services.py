from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console

from turtle_transcription.audio import (
    capture_system_audio,
    default_system_loopback,
    peak,
    prepare_for_transcription,
    system_audio_capture_worker,
)
from turtle_transcription.config import CAPTURE_DIR, TARGET_SAMPLE_RATE
from turtle_transcription.paths import (
    default_capture_test_path,
    default_final_transcript_path,
    default_live_transcript_path,
    default_session_audio_path,
)
from turtle_transcription.transcription import (
    TranscriptionConfig,
    load_model,
    transcribe_audio,
    transcribe_live_chunk,
)
from turtle_transcription.transcripts import (
    TranscriptSegment,
    normalize_transcript_text,
    write_file_transcript,
    write_live_transcript,
)


def record_test(seconds: float, source: str, console: Console) -> None:
    if seconds <= 0:
        raise ValueError("--seconds must be greater than zero.")

    if source != "system":
        raise NotImplementedError(
            "Only --source system is implemented for this capture test."
        )

    console.print(
        f"[bold]Recording {seconds:.1f}s from default system audio...[/bold]"
    )
    raw_samples, device_name = capture_system_audio(seconds)
    output_samples = prepare_for_transcription(raw_samples)

    CAPTURE_DIR.mkdir(exist_ok=True)
    output_path = default_capture_test_path(source)
    sf.write(output_path, output_samples, TARGET_SAMPLE_RATE)

    console.print()
    console.print("[bold green]Capture saved[/bold green]")
    console.print(f"Source:      {source}")
    console.print(f"Device:      {device_name}")
    console.print(f"Duration:    {seconds:.1f}s")
    console.print(f"Sample rate: {TARGET_SAMPLE_RATE} Hz")
    console.print(f"Peak volume: {peak(output_samples):.4f}")
    console.print(f"Saved:       {output_path}")


def transcribe_file(
    audio_path: Path,
    config: TranscriptionConfig,
    console: Console,
) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    console.print("[bold]Loading transcription model...[/bold]")
    console.print(f"Model:        {config.model_name}")
    console.print(f"Device:       {config.device}")
    console.print(f"Compute type: {config.compute_type}")
    console.print(f"Language:     {config.language}")
    console.print()

    model = load_model(config)

    console.print(f"[bold]Transcribing[/bold] {audio_path}")
    result = transcribe_audio(model, audio_path, config)

    console.print()
    console.print("[bold green]Transcript[/bold green]")
    if result.segments:
        for segment in result.segments:
            console.print(
                f"[dim]{segment.start:6.2f}s -> {segment.end:6.2f}s[/dim] "
                f"{segment.text.strip()}"
            )
    else:
        console.print("[yellow]No speech segments detected.[/yellow]")

    console.print()
    console.print("[bold]Metadata[/bold]")
    console.print(f"Detected language: {result.detected_language}")
    console.print(f"Language probability: {result.language_probability:.3f}")
    console.print(f"Duration: {result.duration:.2f}s")


def polish_transcript(
    audio_path: Path,
    output_path: Path,
    config: TranscriptionConfig,
    console: Console,
) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    console.print("[bold]Loading final-pass transcription model...[/bold]")
    console.print(f"Audio:        {audio_path}")
    console.print(f"Output:       {output_path}")
    console.print(f"Model:        {config.model_name}")
    console.print(f"Device:       {config.device}")
    console.print(f"Compute type: {config.compute_type}")
    console.print(f"Language:     {config.language}")
    console.print(f"Beam size:    {config.beam_size}")
    console.print()

    model = load_model(config)

    console.print("[bold]Running final-pass transcription...[/bold]")
    result = transcribe_audio(model, audio_path, config)
    write_file_transcript(output_path, result.segments)

    console.print()
    console.print(f"[bold green]Final transcript saved:[/bold green] {output_path}")
    console.print(f"Segments: {len(result.segments)}")
    console.print(f"Detected language: {result.detected_language}")
    console.print(f"Language probability: {result.language_probability:.3f}")
    console.print(f"Duration: {result.duration:.2f}s")


def live_transcription(
    source: str,
    chunk_seconds: float,
    config: TranscriptionConfig,
    min_peak: float,
    max_chunks: int | None,
    queue_size: int,
    output_path: Path | None,
    audio_output_path: Path | None,
    polish_on_stop: bool,
    final_output_path: Path | None,
    console: Console,
) -> None:
    if source != "system":
        raise NotImplementedError("Only --source system is implemented for live mode.")

    if chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be greater than zero.")

    if queue_size <= 0:
        raise ValueError("--queue-size must be greater than zero.")

    console.print("[bold]Starting live transcription[/bold]")
    console.print(f"Source:        {source}")
    console.print(f"Chunk seconds: {chunk_seconds:.1f}")
    console.print(f"Model:         {config.model_name}")
    console.print(f"Device:        {config.device}")
    console.print(f"Compute type:  {config.compute_type}")
    console.print(f"Language:      {config.language}")
    if max_chunks is not None:
        console.print(f"Max chunks:    {max_chunks}")
    console.print(f"Queue size:    {queue_size}")
    if output_path is not None:
        console.print(f"Output file:   {output_path}")
    if audio_output_path is not None:
        console.print(f"Audio file:    {audio_output_path}")
    if polish_on_stop:
        console.print("Final pass:    enabled")
    console.print("[dim]Press Ctrl+C to stop.[/dim]")
    console.print()

    model = load_model(config)

    transcript_path = output_path or default_live_transcript_path()
    session_audio_path = audio_output_path or default_session_audio_path()
    polished_transcript_path = final_output_path or default_final_transcript_path()
    transcript_segments: list[TranscriptSegment] = []
    session_audio_chunks: list[np.ndarray] = []

    try:
        loopback_microphone, device_name = default_system_loopback()
        console.print(f"[dim]Capturing from: {device_name}[/dim]")
        console.print()

        audio_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        error_queue: queue.Queue = queue.Queue()
        stop_event = threading.Event()
        capture_thread = threading.Thread(
            target=system_audio_capture_worker,
            args=(
                loopback_microphone,
                chunk_seconds,
                audio_queue,
                error_queue,
                stop_event,
            ),
            daemon=True,
        )
        capture_thread.start()

        chunk_count = 0
        while True:
            if max_chunks is not None and chunk_count >= max_chunks:
                console.print("\n[bold]Reached max chunks. Stopping.[/bold]")
                break

            try:
                error = error_queue.get_nowait()
            except queue.Empty:
                error = None
            if error is not None:
                raise RuntimeError("Audio capture failed.") from error

            try:
                captured_at, raw_samples = audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            chunk_count += 1
            audio = prepare_for_transcription(raw_samples)
            session_audio_chunks.append(audio)
            chunk_peak = peak(audio)
            timestamp = captured_at.strftime("%H:%M:%S")

            if chunk_peak < min_peak:
                console.print(f"[dim][{timestamp}] silence peak={chunk_peak:.4f}[/dim]")
                continue

            texts = transcribe_live_chunk(model, audio, config)
            if texts:
                text = normalize_transcript_text(" ".join(texts))
                transcript_segments.append(
                    TranscriptSegment(timestamp=captured_at, text=text)
                )
                console.print(f"[cyan][{timestamp}][/cyan] {text}")
            else:
                console.print(f"[dim][{timestamp}] no speech peak={chunk_peak:.4f}[/dim]")
    except KeyboardInterrupt:
        console.print("\n[bold]Stopped live transcription.[/bold]")
    finally:
        if "stop_event" in locals():
            stop_event.set()
        if "capture_thread" in locals():
            capture_thread.join(timeout=1.0)

        write_live_transcript(transcript_path, transcript_segments)
        console.print(f"[bold green]Transcript saved:[/bold green] {transcript_path}")

        if session_audio_chunks:
            session_audio_path.parent.mkdir(parents=True, exist_ok=True)
            session_audio = np.concatenate(session_audio_chunks)
            sf.write(session_audio_path, session_audio, TARGET_SAMPLE_RATE)
            console.print(
                f"[bold green]Session audio saved:[/bold green] {session_audio_path}"
            )
            if polish_on_stop:
                console.print(
                    "[bold]Computing full-session final transcript. This may take a bit...[/bold]"
                )
                final_config = TranscriptionConfig(
                    model_name="large-v3",
                    device=config.device,
                    compute_type=config.compute_type,
                    language=config.language,
                    beam_size=5,
                )
                polish_transcript(
                    audio_path=session_audio_path,
                    output_path=polished_transcript_path,
                    config=final_config,
                    console=console,
                )
        elif polish_on_stop:
            console.print(
                "[yellow]Skipped final transcript because no session audio was captured.[/yellow]"
            )
