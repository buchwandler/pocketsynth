from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from examples.clone_all_kyutai_voices import main as clone_all_main
from examples.kyutai_voice import main as kyutai_voice_main

ROOT = Path(__file__).resolve().parents[1]


def test_example_runner_lists_only_supported_synthesis_examples() -> None:
    result = subprocess.run(
        [sys.executable, "examples/run_all.py", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "quickstart.py\tmanaged" in result.stdout
    assert "predefined_voice.py\tmanaged" in result.stdout
    assert "local_bundle.py\tlocal" in result.stdout
    assert "kyutai_voice.py" not in result.stdout


def test_quickstart_help_documents_native_predefined_voice() -> None:
    result = subprocess.run(
        [sys.executable, "examples/quickstart.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = " ".join(result.stdout.split())

    assert "--voice" in help_text
    assert "native predefined voice" in help_text
    assert "reference WAV" not in help_text


def test_local_bundle_help_is_available_without_runtime_assets() -> None:
    result = subprocess.run(
        [sys.executable, "examples/local_bundle.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "--bundle-dir" in result.stdout
    assert "native predefined voice" in result.stdout


def test_long_text_example_help_is_available_without_runtime_assets() -> None:
    result = subprocess.run(
        [sys.executable, "examples/long_text.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = " ".join(result.stdout.split())

    assert "lightweight sentence segmentation" in help_text
    assert "sentence_split='none' bypass" in help_text


def test_kyutai_example_inspects_metadata_without_opening_runtime(capsys) -> None:
    ref = "kyutai-tts-voices:alba-mackenna/casual"
    prompt = SimpleNamespace(
        ref=ref,
        source_repository="kyutai/tts-voices",
        source_revision="prompt-revision",
        source_path="alba-mackenna/casual.wav",
        license="cc-by-4.0",
    )
    with patch("examples.kyutai_voice.inspect_voice_prompt", return_value=prompt) as inspect:
        status = kyutai_voice_main(["--voice", ref, "--offline"])

    assert status == 0
    inspect.assert_called_once_with(ref, cache_dir=None, offline=True)
    output = capsys.readouterr().out
    assert f"Prompt metadata: {ref}" in output
    assert "does not support reference-audio synthesis" in output


def test_clone_all_example_lists_metadata_without_opening_runtime(capsys) -> None:
    prompt = SimpleNamespace(
        ref="kyutai-tts-voices:alba-mackenna/casual",
        dataset="alba-mackenna",
        variant="casual",
        license="cc-by-4.0",
        source_path="alba-mackenna/casual.wav",
    )
    with patch(
        "examples.clone_all_kyutai_voices.list_voice_prompts", return_value=(prompt,)
    ) as listing:
        status = clone_all_main(["--dataset", "alba-mackenna", "--offline"])

    assert status == 0
    listing.assert_called_once_with(
        cache_dir=None,
        offline=True,
        dataset="alba-mackenna",
        variant=None,
    )
    output = capsys.readouterr().out
    assert f"{prompt.ref}\talba-mackenna\tcasual\tcc-by-4.0\t{prompt.source_path}" in output
    assert "No audio rendered" in output
