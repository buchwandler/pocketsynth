"""List Voicefolio reference-prompt metadata. Pocket ONNX v2 cannot synthesize these prompts."""

from __future__ import annotations

import argparse
from pathlib import Path

from pocketsynth import list_voice_prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--variant")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    prompts = list_voice_prompts(
        cache_dir=args.cache_dir,
        offline=args.offline,
        dataset=args.dataset,
        variant=args.variant,
    )
    if args.limit is not None:
        prompts = prompts[: args.limit]

    print("REF\tDATASET\tVARIANT\tLICENSE\tSOURCE_PATH")
    for prompt in prompts:
        print(
            f"{prompt.ref}\t{prompt.dataset}\t{prompt.variant}\t"
            f"{prompt.license}\t{prompt.source_path}"
        )
    print("No audio rendered. Reference-audio synthesis is unsupported by Pocket ONNX v2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
