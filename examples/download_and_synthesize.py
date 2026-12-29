"""Download a managed Pocket bundle and render with a native predefined voice."""

from __future__ import annotations

import os

from _output import artifact_path

from pocketsynth import ConsoleAssetProgress
from pocketsynth.convenience import synthesize_to_wav

voice = os.environ.get("POCKETSYNTH_EXAMPLE_VOICE", "alba")
output = artifact_path("download_and_synthesize.wav")
synthesize_to_wav(
    "Hello from a managed Pocket bundle.",
    output,
    bundle=os.environ.get("POCKETSYNTH_EXAMPLE_BUNDLE", "english_2026-10"),
    voice=voice,
    precision="int8",
    progress=ConsoleAssetProgress(),
)
print(f"Wrote {output.resolve()}")
