from __future__ import annotations

import queue
import threading
import warnings
from datetime import datetime

import numpy as np
import soundcard as sc
from scipy.signal import resample_poly
from soundcard.mediafoundation import SoundcardRuntimeWarning

from turtle_transcription.config import CAPTURE_READ_SECONDS, CAPTURE_SAMPLE_RATE, TARGET_SAMPLE_RATE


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
    speaker = try_default_device("speaker")
    if speaker is None:
        raise RuntimeError("No default speaker found.")

    frame_count = int(seconds * CAPTURE_SAMPLE_RATE)
    with sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True,
    ).recorder(samplerate=CAPTURE_SAMPLE_RATE) as recorder:
        samples = recorder.record(numframes=frame_count)

    return samples, device_name(speaker)


def default_system_loopback() -> tuple[object, str]:
    speaker = try_default_device("speaker")
    if speaker is None:
        raise RuntimeError("No default speaker found.")

    microphone = sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True,
    )
    return microphone, device_name(speaker)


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
