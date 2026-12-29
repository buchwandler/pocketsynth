"""Smallest managed Pocket bundle-to-WAV example."""

from __future__ import annotations

import os

from _output import artifact_path

from pocketsynth.convenience import synthesize_to_wav

voice = os.environ.get("POCKETSYNTH_EXAMPLE_VOICE", "alba")
output = artifact_path("first_wav.wav")
synthesize_to_wav(
    "Hello from PocketSynth.",
    output,
    bundle=os.environ.get("POCKETSYNTH_EXAMPLE_BUNDLE", "english_2026-10"),
    voice=voice,
    precision="int8",
    offline=os.environ.get("POCKETSYNTH_EXAMPLE_OFFLINE") == "1",
)
print(f"Wrote {output.resolve()}")
