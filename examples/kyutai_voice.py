"""Inspect Voicefolio reference-prompt metadata without synthesizing it."""

from __future__ import annotations

import argparse
from pathlib import Path

from pocketsynth import inspect_voice_prompt

DEFAULT_REF = "kyutai-tts-voices:alba-mackenna/casual"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default=DEFAULT_REF, help="Voicefolio prompt reference")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    prompt = inspect_voice_prompt(args.voice, cache_dir=args.cache_dir, offline=args.offline)
    print(f"Prompt metadata: {prompt.ref}")
    print(f"Source: {prompt.source_repository}@{prompt.source_revision}:{prompt.source_path}")
    print(f"License: {prompt.license}")
    print("Pocket ONNX v2 does not support reference-audio synthesis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
