from __future__ import annotations

import queue
import threading
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import soundcard as sc
from scipy.signal import resample_poly
from soundcard.mediafoundation import SoundcardRuntimeWarning

from turtle_transcription.config import CAPTURE_READ_SECONDS, CAPTURE_SAMPLE_RATE, TARGET_SAMPLE_RATE


@dataclass(frozen=True)
class CaptureDevice:
    name: str
    kind: str
    is_default: bool


def device_name(device: object) -> str:
    return str(getattr(device, "name", device))


def try_default_device(kind: str) -> object | None:
    try:
        if kind == "speaker":
            return sc.default_speaker()
        if kind == "microphone":
            return sc.default_microphone()
    except RuntimeError:
        return None

    raise ValueError(f"Unknown device kind: {kind}")


def list_audio_devices() -> tuple[object | None, object | None, list[object], list[object]]:
    return (
        try_default_device("speaker"),
        try_default_device("microphone"),
        sc.all_speakers(),
        sc.all_microphones(),
    )


def list_capture_devices() -> tuple[list[CaptureDevice], list[CaptureDevice]]:
    default_speaker, default_microphone, speakers, microphones = list_audio_devices()
    default_speaker_name = device_name(default_speaker) if default_speaker else None
    default_microphone_name = (
        device_name(default_microphone) if default_microphone else None
    )
    speaker_devices = [
        CaptureDevice(
            name=device_name(speaker),
            kind="system",
            is_default=device_name(speaker) == default_speaker_name,
        )
        for speaker in speakers
    ]
    microphone_devices = [
        CaptureDevice(
            name=device_name(microphone),
            kind="mic",
            is_default=device_name(microphone) == default_microphone_name,
        )
        for microphone in microphones
    ]
    return speaker_devices, microphone_devices


def _find_named_device(devices: list[object], name: str) -> object:
    for device in devices:
        if device_name(device) == name:
            return device
    raise RuntimeError(f"Audio device not found: {name}")


def get_system_loopback(device_name_or_none: str | None = None) -> tuple[object, str]:
    if device_name_or_none:
        speaker = _find_named_device(sc.all_speakers(), device_name_or_none)
    else:
        speaker = try_default_device("speaker")

    if speaker is None:
        raise RuntimeError("No speaker device found.")

    microphone = sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True,
    )
    return microphone, device_name(speaker)


def get_microphone(device_name_or_none: str | None = None) -> tuple[object, str]:
    if device_name_or_none:
        microphone = _find_named_device(sc.all_microphones(), device_name_or_none)
    else:
        microphone = try_default_device("microphone")

    if microphone is None:
        raise RuntimeError("No microphone device found.")

    return microphone, device_name(microphone)


def to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples.astype(np.float32)
    return samples.mean(axis=1).astype(np.float32)


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples.astype(np.float32)
    return resample_poly(samples, target_rate, source_rate).astype(np.float32)


def peak(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def prepare_for_transcription(samples: np.ndarray) -> np.ndarray:
    return resample(
        to_mono(samples),
        source_rate=CAPTURE_SAMPLE_RATE,
        target_rate=TARGET_SAMPLE_RATE,
    )


def capture_system_audio(seconds: float) -> tuple[np.ndarray, str]:
    frame_count = int(seconds * CAPTURE_SAMPLE_RATE)
    loopback_microphone, device_name_used = get_system_loopback()
    with loopback_microphone.recorder(samplerate=CAPTURE_SAMPLE_RATE) as recorder:
        samples = recorder.record(numframes=frame_count)

    return samples, device_name_used


def default_system_loopback() -> tuple[object, str]:
    return get_system_loopback()


def put_latest_audio(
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


def system_audio_capture_worker(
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
                        put_latest_audio(audio_queue, (datetime.now(), chunk))
    except BaseException as error:
        error_queue.put(error)


def source_capture_worker(
    source: str,
    system_device_name: str | None,
    microphone_device_name: str | None,
    chunk_seconds: float,
    audio_queue: queue.Queue[tuple[datetime, np.ndarray]],
    error_queue: queue.Queue[BaseException],
    stop_event: threading.Event,
) -> None:
    read_frames = max(1, int(CAPTURE_READ_SECONDS * CAPTURE_SAMPLE_RATE))
    chunk_frames = max(1, int(chunk_seconds * CAPTURE_SAMPLE_RATE))
    pending = np.empty((0, 0), dtype=np.float32)

    try:
        capture_devices: list[object] = []
        if source in {"system", "mixed"}:
            system_device, _system_name = get_system_loopback(system_device_name)
            capture_devices.append(system_device)
        if source in {"mic", "mixed"}:
            microphone, _microphone_name = get_microphone(microphone_device_name)
            capture_devices.append(microphone)
        if not capture_devices:
            raise RuntimeError(f"No capture devices configured for source: {source}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SoundcardRuntimeWarning)
            with ExitStack() as stack:
                recorders = [
                    stack.enter_context(device.recorder(samplerate=CAPTURE_SAMPLE_RATE))
                    for device in capture_devices
                ]
                while not stop_event.is_set():
                    chunks = [
                        recorder.record(numframes=read_frames) for recorder in recorders
                    ]
                    samples = _mix_raw_chunks(chunks)
                    if pending.size == 0:
                        pending = samples
                    else:
                        pending = np.concatenate((pending, samples), axis=0)

                    while len(pending) >= chunk_frames:
                        chunk = pending[:chunk_frames]
                        pending = pending[chunk_frames:]
                        put_latest_audio(audio_queue, (datetime.now(), chunk))
    except BaseException as error:
        error_queue.put(error)


def _mix_raw_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    if len(chunks) == 1:
        return chunks[0]

    min_frames = min(len(chunk) for chunk in chunks)
    normalized = [to_mono(chunk[:min_frames]) for chunk in chunks]
    mixed = np.mean(np.stack(normalized, axis=0), axis=0).astype(np.float32)
    return mixed.reshape(-1, 1)
