from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSET_DIR = PROJECT_DIR / "assets"
CAPTURE_DIR = PROJECT_DIR / "captures"
TRANSCRIPT_DIR = PROJECT_DIR / "transcripts"

CAPTURE_SAMPLE_RATE = 48_000
TARGET_SAMPLE_RATE = 16_000
CAPTURE_READ_SECONDS = 0.25
