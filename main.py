import argparse
import os
import queue
import re
import site
import threading
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundcard as sc
from soundcard.mediafoundation import SoundcardRuntimeWarning
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import resample_poly


console = Console()
PROJECT_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = PROJECT_DIR / "captures"
TRANSCRIPT_DIR = PROJECT_DIR / "transcripts"
CAPTURE_SAMPLE_RATE = 48_000
TARGET_SAMPLE_RATE = 16_000
NVIDIA_DLL_HANDLES: list[object] = []
CAPTURE_READ_SECONDS = 0.25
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


def _device_name(device: object) -> str:
    return str(getattr(device, "name", device))


def _try_default_device(kind: str) -> object | None:
    try:
        if kind == "speaker":
            return sc.default_speaker()
        if kind == "microphone":
            return sc.default_microphone()
    except RuntimeError as error:
        console.print(f"[yellow]Could not read default {kind}: {error}[/yellow]")
        return None

    raise ValueError(f"Unknown device kind: {kind}")


def list_devices() -> None:
    default_speaker = _try_default_device("speaker")
    default_microphone = _try_default_device("microphone")
    speakers = sc.all_speakers()
    microphones = sc.all_microphones()

    console.print("[bold]Default devices[/bold]")
    console.print(
        f"Speaker:    {_device_name(default_speaker) if default_speaker else 'not found'}"
    )
    console.print(
        f"Microphone: {_device_name(default_microphone) if default_microphone else 'not found'}"
    )
    console.print()

    speaker_table = Table(title="Speakers / output devices")
    speaker_table.add_column("#", justify="right")
    speaker_table.add_column("Name")
    speaker_table.add_column("Default")

    for index, speaker in enumerate(speakers):
        name = _device_name(speaker)
        speaker_table.add_row(
            str(index),
            name,
            "yes" if default_speaker and name == _device_name(default_speaker) else "",
        )

    microphone_table = Table(title="Microphones / input devices")
    microphone_table.add_column("#", justify="right")
    microphone_table.add_column("Name")
    microphone_table.add_column("Default")

    for index, microphone in enumerate(microphones):
        name = _device_name(microphone)
        microphone_table.add_row(
            str(index),
            name,
            "yes"
            if default_microphone and name == _device_name(default_microphone)
            else "",
        )

    console.print(speaker_table)
    console.print(microphone_table)
    console.print(
        "\n[dim]Next step: use the default speaker as the loopback capture source "
        "and record a short test clip.[/dim]"
    )


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples.astype(np.float32)

    return samples.mean(axis=1).astype(np.float32)


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples.astype(np.float32)

    return resample_poly(samples, target_rate, source_rate).astype(np.float32)


def _peak(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0

    return float(np.max(np.abs(samples)))


def _iter_site_package_dirs() -> list[Path]:
    dirs = [Path(path) for path in site.getsitepackages()]
    user_site = site.getusersitepackages()
    if user_site:
        dirs.append(Path(user_site))
    return dirs


def configure_nvidia_dll_paths() -> list[Path]:
    """Make NVIDIA runtime DLLs from Python wheels visible on Windows."""
    if os.name != "nt":
        return []

    dll_dirs: list[Path] = []
    for site_packages in _iter_site_package_dirs():
        nvidia_dir = site_packages / "nvidia"
        for relative_path in (
            Path("cublas") / "bin",
            Path("cuda_nvrtc") / "bin",
            Path("cudnn") / "bin",
        ):
            dll_dir = nvidia_dir / relative_path
            if dll_dir.exists():
                dll_dirs.append(dll_dir)

    for dll_dir in dll_dirs:
        if hasattr(os, "add_dll_directory"):
            NVIDIA_DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))
        os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"

    return dll_dirs


def _capture_system_audio(seconds: float) -> tuple[np.ndarray, str]:
    speaker = _try_default_device("speaker")
    if speaker is None:
        raise RuntimeError("No default speaker found.")

    frame_count = int(seconds * CAPTURE_SAMPLE_RATE)
    with sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True,
    ).recorder(samplerate=CAPTURE_SAMPLE_RATE) as recorder:
        samples = recorder.record(numframes=frame_count)

    return samples, _device_name(speaker)


def _default_system_loopback() -> tuple[object, str]:
    speaker = _try_default_device("speaker")
    if speaker is None:
        raise RuntimeError("No default speaker found.")

    microphone = sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True,
    )
    return microphone, _device_name(speaker)


def _prepare_for_whisper(samples: np.ndarray) -> np.ndarray:
    mono_samples = _to_mono(samples)
    return _resample(
        mono_samples,
        source_rate=CAPTURE_SAMPLE_RATE,
        target_rate=TARGET_SAMPLE_RATE,
    )


def _put_latest_audio(
    audio_queue: queue.Queue[tuple[datetime, np.ndarray]],
    item: tuple[datetime, np.ndarray],
) -> None:
    try:
        audio_queue.put_nowait(item)
        return
    except queue.Full:
        pass

    try:
        audio_queue.get_nowait()
    except queue.Empty:
        pass

    audio_queue.put_nowait(item)


def _default_transcript_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return TRANSCRIPT_DIR / f"live-transcript-{timestamp}.txt"


def _default_final_transcript_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return TRANSCRIPT_DIR / f"final-transcript-{timestamp}.txt"


def _default_session_audio_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return CAPTURE_DIR / f"live-session-{timestamp}.wav"


def _normalize_transcript_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _format_time(timestamp: datetime) -> str:
    return timestamp.strftime("%H:%M:%S")


def _format_transcript_paragraphs(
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

        text = _normalize_transcript_text(" ".join(current_texts))
        if text:
            paragraphs.append(
                f"[{_format_time(paragraph_start)} - {_format_time(paragraph_end)}] {text}"
            )

        current_texts = []
        paragraph_start = None
        paragraph_end = None

    for segment in segments:
        text = _normalize_transcript_text(segment.text)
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


def _write_structured_transcript(
    transcript_path: Path,
    segments: list[TranscriptSegment],
) -> None:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    content = _format_transcript_paragraphs(segments)
    transcript_path.write_text(content, encoding="utf-8")


def _format_seconds(total_seconds: float) -> str:
    total_seconds = max(0, int(round(total_seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _format_file_transcript(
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
        text = _normalize_transcript_text(
            " ".join(segment.text for segment in current_segments)
        )
        if text:
            paragraphs.append(
                f"[{_format_seconds(start)} - {_format_seconds(end)}] {text}"
            )
        current_segments = []

    for segment in segments:
        text = _normalize_transcript_text(segment.text)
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


def _write_file_transcript(
    transcript_path: Path,
    segments: list[FileTranscriptSegment],
) -> None:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(_format_file_transcript(segments), encoding="utf-8")


def _system_audio_capture_worker(
    loopback_microphone: object,
    chunk_seconds: float,
    audio_queue: queue.Queue[tuple[datetime, np.ndarray]],
    error_queue: queue.Queue[BaseException],
    stop_event: threading.Event,
) -> None:
    read_frames = max(1, int(CAPTURE_READ_SECONDS * CAPTURE_SAMPLE_RATE))
    chunk_frames = max(1, int(chunk_seconds * CAPTURE_SAMPLE_RATE))
    pending = np.empty((0, 0), dtype=np.float32)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SoundcardRuntimeWarning)
            with loopback_microphone.recorder(
                samplerate=CAPTURE_SAMPLE_RATE
            ) as recorder:
                while not stop_event.is_set():
                    samples = recorder.record(numframes=read_frames)
                    if pending.size == 0:
                        pending = samples
                    else:
                        pending = np.concatenate((pending, samples), axis=0)

                    while len(pending) >= chunk_frames:
                        chunk = pending[:chunk_frames]
                        pending = pending[chunk_frames:]
                        _put_latest_audio(audio_queue, (datetime.now(), chunk))
    except BaseException as error:
        error_queue.put(error)


def record_test(seconds: float, source: str) -> None:
    if seconds <= 0:
        raise ValueError("--seconds must be greater than zero.")

    if source != "system":
        raise NotImplementedError(
            "Only --source system is implemented for this capture test."
        )

    console.print(
        f"[bold]Recording {seconds:.1f}s from default system audio...[/bold]"
    )
    raw_samples, device_name = _capture_system_audio(seconds)
    output_samples = _prepare_for_whisper(raw_samples)

    CAPTURE_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = CAPTURE_DIR / f"{source}-test-{timestamp}.wav"
    sf.write(output_path, output_samples, TARGET_SAMPLE_RATE)

    console.print()
    console.print("[bold green]Capture saved[/bold green]")
    console.print(f"Source:      {source}")
    console.print(f"Device:      {device_name}")
    console.print(f"Duration:    {seconds:.1f}s")
    console.print(f"Sample rate: {TARGET_SAMPLE_RATE} Hz")
    console.print(f"Peak volume: {_peak(output_samples):.4f}")
    console.print(f"Saved:       {output_path}")


def transcribe_file(
    audio_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    whisper_language = None if language == "auto" else language

    console.print("[bold]Loading transcription model...[/bold]")
    console.print(f"Model:        {model_name}")
    console.print(f"Device:       {device}")
    console.print(f"Compute type: {compute_type}")
    console.print(f"Language:     {language}")
    console.print()

    dll_dirs = configure_nvidia_dll_paths()
    if device == "cuda" and dll_dirs:
        console.print("[dim]Added NVIDIA DLL search paths:[/dim]")
        for dll_dir in dll_dirs:
            console.print(f"[dim]- {dll_dir}[/dim]")
        console.print()

    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    console.print(f"[bold]Transcribing[/bold] {audio_path}")
    segments, info = model.transcribe(
        str(audio_path),
        language=whisper_language,
        beam_size=beam_size,
        vad_filter=True,
    )

    console.print()
    console.print("[bold green]Transcript[/bold green]")
    rendered_any_segment = False
    for segment in segments:
        rendered_any_segment = True
        console.print(
            f"[dim]{segment.start:6.2f}s -> {segment.end:6.2f}s[/dim] "
            f"{segment.text.strip()}"
        )

    if not rendered_any_segment:
        console.print("[yellow]No speech segments detected.[/yellow]")

    console.print()
    console.print("[bold]Metadata[/bold]")
    console.print(f"Detected language: {info.language}")
    console.print(f"Language probability: {info.language_probability:.3f}")
    console.print(f"Duration: {info.duration:.2f}s")


def polish_transcript(
    audio_path: Path,
    output_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    whisper_language = None if language == "auto" else language

    console.print("[bold]Loading final-pass transcription model...[/bold]")
    console.print(f"Audio:        {audio_path}")
    console.print(f"Output:       {output_path}")
    console.print(f"Model:        {model_name}")
    console.print(f"Device:       {device}")
    console.print(f"Compute type: {compute_type}")
    console.print(f"Language:     {language}")
    console.print(f"Beam size:    {beam_size}")
    console.print()

    dll_dirs = configure_nvidia_dll_paths()
    if device == "cuda" and dll_dirs:
        console.print("[dim]Added NVIDIA DLL search paths.[/dim]")

    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    console.print("[bold]Running final-pass transcription...[/bold]")
    segments, info = model.transcribe(
        str(audio_path),
        language=whisper_language,
        beam_size=beam_size,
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
    _write_file_transcript(output_path, file_segments)

    console.print()
    console.print(f"[bold green]Final transcript saved:[/bold green] {output_path}")
    console.print(f"Segments: {len(file_segments)}")
    console.print(f"Detected language: {info.language}")
    console.print(f"Language probability: {info.language_probability:.3f}")
    console.print(f"Duration: {info.duration:.2f}s")


def live_transcription(
    source: str,
    chunk_seconds: float,
    model_name: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
    min_peak: float,
    max_chunks: int | None,
    queue_size: int,
    output_path: Path | None,
    audio_output_path: Path | None,
    polish_on_stop: bool,
    final_output_path: Path | None,
) -> None:
    if source != "system":
        raise NotImplementedError("Only --source system is implemented for live mode.")

    if chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be greater than zero.")

    if queue_size <= 0:
        raise ValueError("--queue-size must be greater than zero.")

    whisper_language = None if language == "auto" else language

    console.print("[bold]Starting live transcription[/bold]")
    console.print(f"Source:        {source}")
    console.print(f"Chunk seconds: {chunk_seconds:.1f}")
    console.print(f"Model:         {model_name}")
    console.print(f"Device:        {device}")
    console.print(f"Compute type:  {compute_type}")
    console.print(f"Language:      {language}")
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

    dll_dirs = configure_nvidia_dll_paths()
    if device == "cuda" and dll_dirs:
        console.print("[dim]Added NVIDIA DLL search paths.[/dim]")

    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    transcript_path = output_path or _default_transcript_path()
    session_audio_path = audio_output_path or _default_session_audio_path()
    polished_transcript_path = final_output_path or _default_final_transcript_path()
    transcript_segments: list[TranscriptSegment] = []
    session_audio_chunks: list[np.ndarray] = []

    try:
        loopback_microphone, device_name = _default_system_loopback()
        console.print(f"[dim]Capturing from: {device_name}[/dim]")
        console.print()

        audio_queue: queue.Queue[tuple[datetime, np.ndarray]] = queue.Queue(
            maxsize=queue_size
        )
        error_queue: queue.Queue[BaseException] = queue.Queue()
        stop_event = threading.Event()
        capture_thread = threading.Thread(
            target=_system_audio_capture_worker,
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
            audio = _prepare_for_whisper(raw_samples)
            session_audio_chunks.append(audio)
            peak = _peak(audio)
            timestamp = captured_at.strftime("%H:%M:%S")

            if peak < min_peak:
                console.print(f"[dim][{timestamp}] silence peak={peak:.4f}[/dim]")
                continue

            segments, _info = model.transcribe(
                audio,
                language=whisper_language,
                beam_size=beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
            )

            texts = [segment.text.strip() for segment in segments if segment.text.strip()]
            if texts:
                text = _normalize_transcript_text(" ".join(texts))
                transcript_segments.append(
                    TranscriptSegment(timestamp=captured_at, text=text)
                )
                console.print(f"[cyan][{timestamp}][/cyan] {text}")
            else:
                console.print(f"[dim][{timestamp}] no speech peak={peak:.4f}[/dim]")
    except KeyboardInterrupt:
        console.print("\n[bold]Stopped live transcription.[/bold]")
    finally:
        if "stop_event" in locals():
            stop_event.set()
        if "capture_thread" in locals():
            capture_thread.join(timeout=1.0)
        _write_structured_transcript(transcript_path, transcript_segments)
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
                polish_transcript(
                    audio_path=session_audio_path,
                    output_path=polished_transcript_path,
                    model_name="large-v3",
                    device=device,
                    compute_type=compute_type,
                    language=language,
                    beam_size=5,
                )
        elif polish_on_stop:
            console.print(
                "[yellow]Skipped final transcript because no session audio was captured.[/yellow]"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Terminal-first local transcription prototype."
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("devices", help="List audio input and output devices.")

    record_parser = subparsers.add_parser(
        "record-test",
        help="Record a short WAV file from an audio source.",
    )
    record_parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Number of seconds to capture.",
    )
    record_parser.add_argument(
        "--source",
        choices=["system"],
        default="system",
        help="Audio source to capture.",
    )

    transcribe_parser = subparsers.add_parser(
        "transcribe-file",
        help="Transcribe a saved audio file.",
    )
    transcribe_parser.add_argument("audio_path", type=Path)
    transcribe_parser.add_argument(
        "--model",
        default="large-v3-turbo",
        help="faster-whisper model name.",
    )
    transcribe_parser.add_argument(
        "--device",
        choices=["cuda", "cpu", "auto"],
        default="cuda",
        help="Execution device.",
    )
    transcribe_parser.add_argument(
        "--compute-type",
        default="float16",
        help="CTranslate2 compute type, for example float16, int8_float16, or int8.",
    )
    transcribe_parser.add_argument(
        "--language",
        default="en",
        help="Language code, or auto for language detection.",
    )
    transcribe_parser.add_argument(
        "--beam-size",
        type=int,
        default=3,
        help="Decoding beam size. Lower is faster, higher may be more accurate.",
    )

    polish_parser = subparsers.add_parser(
        "polish-transcript",
        help="Create a cleaner final TXT transcript from a saved session WAV.",
    )
    polish_parser.add_argument("audio_path", type=Path)
    polish_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Final TXT output path. Defaults next to transcripts/final-*.txt.",
    )
    polish_parser.add_argument(
        "--model",
        default="large-v3",
        help="faster-whisper model name for the final pass.",
    )
    polish_parser.add_argument(
        "--device",
        choices=["cuda", "cpu", "auto"],
        default="cuda",
        help="Execution device.",
    )
    polish_parser.add_argument(
        "--compute-type",
        default="float16",
        help="CTranslate2 compute type.",
    )
    polish_parser.add_argument(
        "--language",
        default="en",
        help="Language code, or auto for language detection.",
    )
    polish_parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Final-pass beam size. Higher can improve quality but is slower.",
    )

    live_parser = subparsers.add_parser(
        "live",
        help="Continuously capture system audio and print live-ish transcription.",
    )
    live_parser.add_argument(
        "--source",
        choices=["system"],
        default="system",
        help="Audio source to capture.",
    )
    live_parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=2.0,
        help="Seconds of audio per transcription chunk.",
    )
    live_parser.add_argument(
        "--model",
        default="large-v3-turbo",
        help="faster-whisper model name.",
    )
    live_parser.add_argument(
        "--device",
        choices=["cuda", "cpu", "auto"],
        default="cuda",
        help="Execution device.",
    )
    live_parser.add_argument(
        "--compute-type",
        default="float16",
        help="CTranslate2 compute type.",
    )
    live_parser.add_argument(
        "--language",
        default="en",
        help="Language code, or auto for language detection.",
    )
    live_parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Decoding beam size. Lower is faster, higher may be more accurate.",
    )
    live_parser.add_argument(
        "--min-peak",
        type=float,
        default=0.01,
        help="Skip transcription when chunk peak volume is below this value.",
    )
    live_parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Stop after this many chunks. Useful for testing.",
    )
    live_parser.add_argument(
        "--queue-size",
        type=int,
        default=8,
        help="Number of captured chunks to buffer before dropping old audio.",
    )
    live_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="TXT transcript output path. Defaults to transcripts/live-transcript-*.txt.",
    )
    live_parser.add_argument(
        "--audio-output",
        type=Path,
        default=None,
        help="WAV session audio output path. Defaults to captures/live-session-*.wav.",
    )
    live_parser.add_argument(
        "--polish-on-stop",
        action="store_true",
        help="After live mode stops, transcribe the full session WAV into a cleaner final TXT.",
    )
    live_parser.add_argument(
        "--final-output",
        type=Path,
        default=None,
        help="Final TXT output path used with --polish-on-stop.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "devices":
        list_devices()
        return

    if args.command == "record-test":
        record_test(seconds=args.seconds, source=args.source)
        return

    if args.command == "transcribe-file":
        transcribe_file(
            audio_path=args.audio_path,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
            beam_size=args.beam_size,
        )
        return

    if args.command == "polish-transcript":
        output_path = args.output
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            output_path = TRANSCRIPT_DIR / f"final-transcript-{timestamp}.txt"

        polish_transcript(
            audio_path=args.audio_path,
            output_path=output_path,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
            beam_size=args.beam_size,
        )
        return

    if args.command == "live":
        live_transcription(
            source=args.source,
            chunk_seconds=args.chunk_seconds,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=args.language,
            beam_size=args.beam_size,
            min_peak=args.min_peak,
            max_chunks=args.max_chunks,
            queue_size=args.queue_size,
            output_path=args.output,
            audio_output_path=args.audio_output,
            polish_on_stop=args.polish_on_stop,
            final_output_path=args.final_output,
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
