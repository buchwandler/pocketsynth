"""Render prepared speakable text from a local Pocket bundle."""

from __future__ import annotations

import os
from pathlib import Path

from _output import artifact_path

from pocketsynth import PocketRuntime

TEXT = "Hello from PocketSynth. This is prepared speakable text."
bundle_dir_raw = os.environ.get("POCKETSYNTH_EXAMPLE_BUNDLE_DIR")
voice = os.environ.get("POCKETSYNTH_EXAMPLE_VOICE", "alba")

if not bundle_dir_raw:
    raise SystemExit("Set POCKETSYNTH_EXAMPLE_BUNDLE_DIR to a local Pocket ONNX bundle directory.")

bundle_dir = Path(bundle_dir_raw)
with PocketRuntime.load(bundle_dir, precision="int8") as runtime:
    prepared_voice = runtime.prepare_voice(voice)
    result = runtime.synthesize_text(TEXT, voice=prepared_voice)
    wav_path = artifact_path("basic_local.wav")
    result.save_wav(wav_path)

print(f"Bundle: {bundle_dir}")
print(f"Voice: {voice}")
print(f"WAV path: {wav_path}")
print(f"Sample rate: {result.sample_rate}")
print(f"Duration: {result.duration_seconds:.3f}s")
