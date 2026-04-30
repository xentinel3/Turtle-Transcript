from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from turtle_transcription.config import TRANSCRIPT_DIR
from turtle_transcription.transcription import TranscriptionConfig


console = Console()


def list_devices() -> None:
    from turtle_transcription.audio import device_name, list_audio_devices

    default_speaker, default_microphone, speakers, microphones = list_audio_devices()

    console.print("[bold]Default devices[/bold]")
    console.print(
        f"Speaker:    {device_name(default_speaker) if default_speaker else 'not found'}"
    )
    console.print(
        f"Microphone: {device_name(default_microphone) if default_microphone else 'not found'}"
    )
    console.print()

    speaker_table = Table(title="Speakers / output devices")
    speaker_table.add_column("#", justify="right")
    speaker_table.add_column("Name")
    speaker_table.add_column("Default")

    for index, speaker in enumerate(speakers):
        name = device_name(speaker)
        speaker_table.add_row(
            str(index),
            name,
            "yes" if default_speaker and name == device_name(default_speaker) else "",
        )

    microphone_table = Table(title="Microphones / input devices")
    microphone_table.add_column("#", justify="right")
    microphone_table.add_column("Name")
    microphone_table.add_column("Default")

    for index, microphone in enumerate(microphones):
        name = device_name(microphone)
        microphone_table.add_row(
            str(index),
            name,
            "yes"
            if default_microphone and name == device_name(default_microphone)
            else "",
        )

    console.print(speaker_table)
    console.print(microphone_table)
    console.print(
        "\n[dim]Next step: use the default speaker as the loopback capture source "
        "and record a short test clip.[/dim]"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Terminal-first local transcription prototype."
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("devices", help="List audio input and output devices.")
    subparsers.add_parser("gui", help="Open the Turtle Transcript desktop UI.")

    record_parser = subparsers.add_parser(
        "record-test",
        help="Record a short WAV file from an audio source.",
    )
    record_parser.add_argument("--seconds", type=float, default=5.0)
    record_parser.add_argument("--source", choices=["system"], default="system")

    transcribe_parser = subparsers.add_parser(
        "transcribe-file",
        help="Transcribe a saved audio file.",
    )
    transcribe_parser.add_argument("audio_path", type=Path)
    transcribe_parser.add_argument("--model", default="large-v3-turbo")
    transcribe_parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    transcribe_parser.add_argument("--compute-type", default="float16")
    transcribe_parser.add_argument("--language", default="en")
    transcribe_parser.add_argument("--beam-size", type=int, default=3)

    polish_parser = subparsers.add_parser(
        "polish-transcript",
        help="Create a cleaner final TXT transcript from a saved session WAV.",
    )
    polish_parser.add_argument("audio_path", type=Path)
    polish_parser.add_argument("--output", type=Path, default=None)
    polish_parser.add_argument("--model", default="large-v3")
    polish_parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    polish_parser.add_argument("--compute-type", default="float16")
    polish_parser.add_argument("--language", default="en")
    polish_parser.add_argument("--beam-size", type=int, default=5)

    live_parser = subparsers.add_parser(
        "live",
        help="Continuously capture system audio and print live-ish transcription.",
    )
    live_parser.add_argument("--source", choices=["system"], default="system")
    live_parser.add_argument("--chunk-seconds", type=float, default=2.0)
    live_parser.add_argument("--model", default="large-v3-turbo")
    live_parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    live_parser.add_argument("--compute-type", default="float16")
    live_parser.add_argument("--language", default="en")
    live_parser.add_argument("--beam-size", type=int, default=1)
    live_parser.add_argument("--min-peak", type=float, default=0.01)
    live_parser.add_argument("--max-chunks", type=int, default=None)
    live_parser.add_argument("--queue-size", type=int, default=8)
    live_parser.add_argument("--output", type=Path, default=None)
    live_parser.add_argument("--audio-output", type=Path, default=None)
    live_parser.add_argument("--polish-on-stop", action="store_true")
    live_parser.add_argument("--final-output", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "devices":
        list_devices()
        return

    if args.command == "gui":
        from turtle_transcription.ui import run_ui

        raise SystemExit(run_ui())

    if args.command == "record-test":
        from turtle_transcription.services import record_test

        record_test(seconds=args.seconds, source=args.source, console=console)
        return

    if args.command == "transcribe-file":
        from turtle_transcription.services import transcribe_file

        transcribe_file(
            audio_path=args.audio_path,
            config=TranscriptionConfig(
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                beam_size=args.beam_size,
            ),
            console=console,
        )
        return

    if args.command == "polish-transcript":
        from turtle_transcription.services import polish_transcript

        output_path = args.output
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            output_path = TRANSCRIPT_DIR / f"final-transcript-{timestamp}.txt"

        polish_transcript(
            audio_path=args.audio_path,
            output_path=output_path,
            config=TranscriptionConfig(
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                beam_size=args.beam_size,
            ),
            console=console,
        )
        return

    if args.command == "live":
        from turtle_transcription.services import live_transcription

        live_transcription(
            source=args.source,
            chunk_seconds=args.chunk_seconds,
            config=TranscriptionConfig(
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                beam_size=args.beam_size,
            ),
            min_peak=args.min_peak,
            max_chunks=args.max_chunks,
            queue_size=args.queue_size,
            output_path=args.output,
            audio_output_path=args.audio_output,
            polish_on_stop=args.polish_on_stop,
            final_output_path=args.final_output,
            console=console,
        )
        return

    parser.print_help()
