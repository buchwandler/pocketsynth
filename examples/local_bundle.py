"""Synthesize from a local Pocket bundle with a native predefined voice."""

from __future__ import annotations

import argparse
from pathlib import Path

from _output import artifact_path

from pocketsynth import PocketRuntime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--voice", default="alba", help="bundle-declared native predefined voice")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--precision", choices=("int8",), default="int8")
    parser.add_argument("text", nargs="?", default="Hello from Pocket.")
    args = parser.parse_args(argv)
    output = args.output or artifact_path("local_bundle.wav")

    with PocketRuntime.load(args.bundle_dir, precision=args.precision) as runtime:
        result = runtime.synthesize_text(args.text, voice=args.voice)
        result.save_wav(output)

    print(f"Wrote {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
