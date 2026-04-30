# Turtle Transcript

Local, terminal-first real-time transcription prototype for Windows.

The first goal is not a polished app. The first goal is to prove that this computer can listen to system audio, send short audio chunks to a local speech-to-text model, and print useful live text in the terminal.

## Target Use Case

During a call, Turtle Transcript listens to the audio coming from the computer speakers or headset and prints a live transcript. The app should not depend on Zoom, Teams, Meet, WhatsApp, or any specific calling app.

## Prototype Architecture

```mermaid
flowchart LR
    A["Windows system audio"] --> B["Python audio capture"]
    B --> C["Chunk buffer"]
    C --> D["Speech / silence detection"]
    D --> E["Local ASR model"]
    E --> F["Terminal transcript"]
    F --> G["Optional saved transcript"]
```

## Runtime Components

```mermaid
flowchart TD
    subgraph Windows["Windows desktop"]
        Audio["Speaker / headset output"]
        Capture["soundcard loopback capture"]
    end

    subgraph Python["Python process"]
        Buffer["Rolling audio buffer"]
        Preprocess["Mono + sample rate normalization"]
        Transcriber["faster-whisper"]
        Console["rich terminal output"]
    end

    subgraph GPU["NVIDIA RTX 3090 Ti"]
        CUDA["CUDA execution via CTranslate2"]
    end

    Audio --> Capture
    Capture --> Buffer
    Buffer --> Preprocess
    Preprocess --> Transcriber
    Transcriber --> CUDA
    CUDA --> Transcriber
    Transcriber --> Console
```

## Data Flow

```mermaid
sequenceDiagram
    participant Call as Call app audio
    participant Capture as Audio capture
    participant Buffer as Chunk buffer
    participant Whisper as faster-whisper
    participant Terminal as Terminal

    Call->>Capture: Plays audio through Windows output device
    Capture->>Buffer: Captures loopback samples
    Buffer->>Buffer: Accumulates short window
    Buffer->>Whisper: Sends chunk for transcription
    Whisper->>Terminal: Returns text segment
    Terminal->>Terminal: Prints transcript line
```

## Dependencies

This project uses `uv` as the Python package manager.

Installed packages:

- `soundcard`: captures Windows speaker/headset output through loopback-style recording.
- `faster-whisper`: local Whisper transcription using CTranslate2.
- `numpy`: audio buffers and sample manipulation.
- `nvidia-cublas-cu12`: CUDA 12 cuBLAS runtime DLLs for GPU transcription.
- `nvidia-cudnn-cu12`: CUDA 12 cuDNN 9 runtime DLLs for GPU transcription.
- `rich`: readable terminal output.
- `scipy`: resampling captured audio.
- `soundfile`: writing WAV test captures.

## Code Structure

The CLI is intentionally thin so a future GUI can reuse the same services.

```text
main.py                         CLI entry point
turtle_transcription/
  audio.py                      device discovery, capture, audio normalization
  cli.py                        argparse commands and terminal presentation
  config.py                     project paths and audio constants
  gpu.py                        Windows NVIDIA DLL setup
  live_engine.py                reusable live transcription engine for UI/frontends
  paths.py                      generated capture/transcript file paths
  services.py                   feature orchestration
  transcription.py              faster-whisper model loading and inference
  transcripts.py                transcript data models and TXT formatting
  ui.py                         PySide6 desktop setup window and floating bar
```

## GPU Plan

The transcription model should run on CUDA:

```python
from faster_whisper import WhisperModel

model = WhisperModel(
    "large-v3-turbo",
    device="cuda",
    compute_type="float16",
)
```

Audio capture and buffering are light CPU work. The expensive part is transcription, and that is where the RTX 3090 Ti should help.

For this project, CUDA is installed through Python wheels inside the UV virtual environment:

```powershell
uv add nvidia-cublas-cu12 nvidia-cudnn-cu12
```

This avoids installing the full CUDA Toolkit globally. On Windows, `main.py` adds the NVIDIA wheel `bin` folders to the DLL search path before loading `faster-whisper`.

## First Milestones

1. List available audio devices.
2. Capture a few seconds from the default system output device.
3. Save a test `.wav` file so we can verify the capture is correct.
4. Transcribe that test file with `faster-whisper` on CUDA.
5. Move from file-based transcription to repeated terminal updates.

## Commands

Install or sync dependencies:

```powershell
uv sync
```

Run the current placeholder app:

```powershell
uv run python main.py
```

List audio devices:

```powershell
uv run python main.py devices
```

Open the desktop UI:

```powershell
uv run python main.py gui
```

The app icon is loaded from `assets/turtle_transcript.png`. A Windows desktop shortcut can use `assets/turtle_transcript.ico`.

The UI currently provides:

- Source mode: system audio, microphone, or mixed.
- System audio device selection.
- Microphone device selection when Windows exposes one.
- Language, chunk size, caption size, bold text, and final-pass options.
- A floating always-on-top transcript bar with a Stop button.

Current discovery result on this machine:

- Default speaker: `LG ULTRAWIDE (NVIDIA High Definition Audio)`
- Other speaker: `Altavoces (Realtek(R) Audio)`
- Default microphone: not found by `soundcard`

That is fine for the first prototype because the goal is system-audio transcription. The next capture test should start with the default speaker loopback device.

Record a short system-audio WAV test:

```powershell
uv run python main.py record-test --seconds 5 --source system
```

The command writes a timestamped WAV file under `captures/` and prints the source, device, sample rate, peak volume, and saved path.

Transcribe a saved audio file:

```powershell
uv run python main.py transcribe-file captures\system-test-20260429-133936.wav
```

The default transcription settings are:

- Model: `large-v3-turbo`
- Device: `cuda`
- Compute type: `float16`
- Language: `en`
- Beam size: `3`

CPU fallback for testing:

```powershell
uv run python main.py transcribe-file captures\system-test-20260429-133936.wav --model small --device cpu --compute-type int8
```

Current transcription test result:

- System audio capture works.
- CPU transcription works with `small` + `int8`.
- CUDA transcription works with `large-v3-turbo` + `float16`.

Run live terminal transcription:

```powershell
uv run python main.py live
```

When live mode stops, it saves transcript lines to a timestamped TXT file under `transcripts/`.
The saved TXT groups short live chunks into readable timestamped paragraphs:

```text
[14:13:58 - 14:14:01] Hey Carrer, que se viene. who can And I will see you next time.

[14:14:02 - 14:14:04] It was a very strong pass. Look at that girl. Good morning.
```

Live mode also saves the complete captured session audio as a WAV file under `captures/`. That audio can later be transcribed again as one complete file for a more coherent final transcript.

Useful live-mode options:

```powershell
uv run python main.py live --chunk-seconds 1 --beam-size 1 --language en
```

Choose a specific TXT output path:

```powershell
uv run python main.py live --chunk-seconds 1 --output transcripts\meeting-notes.txt
```

Choose specific TXT and WAV output paths:

```powershell
uv run python main.py live --chunk-seconds 1 --output transcripts\meeting-notes.txt --audio-output captures\meeting-audio.wav
```

Automatically compute the cleaner final transcript when live mode stops:

```powershell
uv run python main.py live --chunk-seconds 1 --polish-on-stop
```

With explicit file names:

```powershell
uv run python main.py live --chunk-seconds 1 --output transcripts\meeting-live.txt --audio-output captures\meeting-audio.wav --final-output transcripts\meeting-final.txt --polish-on-stop
```

Create a cleaner final transcript from a saved session WAV:

```powershell
uv run python main.py polish-transcript captures\meeting-audio.wav --output transcripts\meeting-final.txt
```

Final-pass defaults:

- Model: `large-v3`
- Device: `cuda`
- Compute type: `float16`
- Language: `en`
- Beam size: `5`

This pass is slower than live mode, but it sees the complete audio file and can produce a more coherent transcript.

Finite smoke test:

```powershell
uv run python main.py live --chunk-seconds 1 --max-chunks 3 --min-peak 0
```

Live mode now captures continuously in a background thread while transcription runs in the main thread. This avoids stopping audio capture while the model is processing a chunk.

The default chunk size is `2` seconds. For lower latency, try `--chunk-seconds 1`. Very short chunks may reduce accuracy because the model has less context.

If transcription falls behind, live mode buffers up to `--queue-size` chunks and then drops the oldest chunk to stay close to current audio:

```powershell
uv run python main.py live --chunk-seconds 1 --queue-size 8
```

## Notes

- This prototype transcribes whatever the computer output device plays. If music, notifications, or videos are playing, those may be transcribed too.
- The terminal prototype will likely have a small delay because Whisper-style models work best on short chunks instead of single words.
- Before using it in real meetings, check company policy and consent rules for transcription.
