from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pocketsynth.errors import InvalidVoicePromptMetadataError
from pocketsynth.voice_prompts import (
    VoicePromptInfo,
    inspect_voice_prompt,
    list_voice_prompts,
)

SHA256 = "a" * 64


def prompt_info(**changes: object) -> VoicePromptInfo:
    values: dict[str, object] = {
        "ref": "kyutai-tts-voices:alba-mackenna/casual",
        "source_repository": "kyutai/tts-voices",
        "source_revision": "pinned-revision",
        "source_path": "alba-mackenna/casual.wav",
        "size": 1234,
        "sha256": SHA256,
        "license": "cc-by-4.0",
        "dataset": "alba-mackenna",
        "variant": "casual",
    }
    values.update(changes)
    return VoicePromptInfo(**values)  # type: ignore[arg-type]


def catalog_record(**changes: object) -> MagicMock:
    values = {
        "ref": "kyutai-tts-voices:alba-mackenna/casual",
        "source_repository": "kyutai/tts-voices",
        "source_revision": "pinned-revision",
        "source_path": "alba-mackenna/casual.wav",
        "size": 1234,
        "sha256": SHA256,
        "license": "cc-by-4.0",
        "dataset": "alba-mackenna",
        "variant": "casual",
    }
    values.update(changes)
    return MagicMock(**values)


def test_voice_prompt_info_is_validated_frozen_and_value_comparable() -> None:
    prompt = prompt_info()

    assert prompt == prompt_info()
    assert prompt.sha256 == SHA256
    with pytest.raises(FrozenInstanceError):
        prompt.ref = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ref", ""),
        ("ref", "kyutai-tts-voices:"),
        ("ref", "kyutai-tts-voices: prompt"),
        ("source_repository", " "),
        ("source_revision", ""),
        ("source_path", ""),
        ("license", ""),
        ("dataset", ""),
        ("variant", ""),
    ],
)
def test_voice_prompt_info_rejects_blank_or_noncanonical_text(field: str, value: str) -> None:
    with pytest.raises(InvalidVoicePromptMetadataError):
        prompt_info(**{field: value})


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_voice_prompt_info_rejects_invalid_size(size: object) -> None:
    with pytest.raises(InvalidVoicePromptMetadataError, match="size"):
        prompt_info(size=size)


@pytest.mark.parametrize("sha256", ["a" * 63, "g" * 64, "A" * 64])
def test_voice_prompt_info_rejects_invalid_sha256(sha256: str) -> None:
    with pytest.raises(InvalidVoicePromptMetadataError, match="sha256"):
        prompt_info(sha256=sha256)


def test_list_voice_prompts_returns_only_typed_metadata_and_forwards_options(
    tmp_path: Path,
) -> None:
    record = catalog_record()
    progress = MagicMock()
    catalog_path = tmp_path / "voice-prompts.json"

    with patch(
        "pocketsynth.voice_prompts.list_voice_prompt_metadata", return_value=(record,)
    ) as query:
        result = list_voice_prompts(
            cache_dir=tmp_path / "cache",
            catalog_path=catalog_path,
            offline=True,
            refresh=True,
            dataset="alba-mackenna",
            variant="casual",
            license="cc-by-4.0",
            progress=progress,
        )

    assert isinstance(result, tuple)
    assert result == (prompt_info(),)
    query.assert_called_once_with(
        cache_dir=tmp_path / "cache",
        catalog_path=catalog_path,
        offline=True,
        refresh=True,
        dataset="alba-mackenna",
        variant="casual",
        license="cc-by-4.0",
        progress=progress,
    )


def test_inspect_voice_prompt_returns_typed_metadata_and_forwards_options(
    tmp_path: Path,
) -> None:
    record = catalog_record()
    catalog_path = tmp_path / "voice-prompts.json"

    with patch(
        "pocketsynth.voice_prompts.inspect_voice_prompt_metadata", return_value=record
    ) as query:
        result = inspect_voice_prompt(
            "kyutai-tts-voices:alba-mackenna/casual",
            cache_dir=tmp_path / "cache",
            catalog_path=catalog_path,
            offline=True,
            refresh=True,
        )

    assert result == prompt_info()
    query.assert_called_once_with(
        "kyutai-tts-voices:alba-mackenna/casual",
        cache_dir=tmp_path / "cache",
        catalog_path=catalog_path,
        offline=True,
        refresh=True,
    )


def test_public_api_rejects_incomplete_foreign_metadata() -> None:
    record = catalog_record()
    del record.source_path

    with patch("pocketsynth.voice_prompts.inspect_voice_prompt_metadata", return_value=record):
        with pytest.raises(InvalidVoicePromptMetadataError, match="incomplete"):
            inspect_voice_prompt("kyutai-tts-voices:alba-mackenna/casual")


def test_prompt_info_replace_preserves_validation() -> None:
    prompt = prompt_info()

    with pytest.raises(InvalidVoicePromptMetadataError):
        replace(prompt, sha256="invalid")
