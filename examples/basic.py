"""Render prepared speakable text from a managed Pocket bundle."""

from __future__ import annotations

import os

from _output import artifact_path

from pocketsynth import PocketRuntime

BUNDLE = os.environ.get("POCKETSYNTH_EXAMPLE_BUNDLE", "english_2026-10")
VOICE = os.environ.get("POCKETSYNTH_EXAMPLE_VOICE", "alba")
TEXT = "Hello from PocketSynth. This is prepared speakable text."

with PocketRuntime.from_pretrained(
    BUNDLE,
    precision="int8",
    offline=os.environ.get("POCKETSYNTH_EXAMPLE_OFFLINE") == "1",
) as runtime:
    voice = runtime.prepare_voice(VOICE)
    result = runtime.synthesize_text(TEXT, voice=voice)
    wav_path = artifact_path("basic.wav")
    result.save_wav(wav_path)

print(f"Bundle: {BUNDLE}")
print(f"Voice: {VOICE}")
print(f"WAV path: {wav_path}")
print(f"Sample rate: {result.sample_rate}")
print(f"Duration: {result.duration_seconds:.3f}s")
