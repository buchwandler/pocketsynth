from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pocketsynth._voicefolio import (
    fetch_voice_prompt,
    inspect_voice_prompt_metadata,
    list_voice_prompt_metadata,
)
from pocketsynth.asset_progress import AssetProgressEvent
from pocketsynth.errors import (
    AssetAccessError,
    AssetCacheError,
    AssetDownloadError,
    CatalogUnavailableError,
    OfflineAssetError,
    VoicePromptError,
)
from pocketsynth.voice_prompts import VoicePromptInfo

voicefolio_cache = importlib.import_module("voicefolio.cache")

PROMPT_ID = "fixture/casual"
PROMPT_REF = f"kyutai-tts-voices:{PROMPT_ID}"


def _catalog(tmp_path: Path, *, audio: bytes = b"verified voice audio") -> tuple[Path, Path, str]:
    wav = tmp_path / "source.wav"
    wav.write_bytes(audio)
    data = {
        "schema": 1,
        "kind": "voicefolio-catalog",
        "namespace": "kyutai-tts-voices",
        "voices": [
            {
                "id": PROMPT_ID,
                "dataset": "fixture",
                "variant": "original",
                "format": "wav",
                "url": wav.as_uri(),
                "size": len(audio),
                "sha256": hashlib.sha256(audio).hexdigest(),
                "source_repository": "example/voice-fixtures",
                "source_revision": "fixture-revision",
                "source_path": "fixture/casual.wav",
                "license": "cc0-1.0",
            }
        ],
    }
    catalog = tmp_path / "voicefolio-catalog.json"
    catalog.write_text(json.dumps(data), encoding="utf-8")
    return catalog, wav, hashlib.sha256(audio).hexdigest()


def test_catalog_list_and_get_use_custom_voicefolio_catalog(tmp_path: Path) -> None:
    catalog_path, _, sha256 = _catalog(tmp_path)

    entries = list_voice_prompt_metadata(
        catalog_path=catalog_path,
        offline=True,
        refresh=True,
        dataset="fixture",
        variant="original",
    )
    entry = inspect_voice_prompt_metadata(PROMPT_REF, catalog_path=catalog_path)

    assert entries == (entry,)
    assert str(entry.ref) == PROMPT_REF
    assert entry.sha256 == sha256
    assert entry.source_repository == "example/voice-fixtures"


def test_custom_catalog_fetch_verifies_wav_and_adapts_progress(tmp_path: Path) -> None:
    catalog_path, wav, sha256 = _catalog(tmp_path)
    events: list[AssetProgressEvent] = []

    resolved = fetch_voice_prompt(
        PROMPT_REF,
        cache_dir=tmp_path / "cache",
        catalog_path=catalog_path,
        progress=events.append,
    )

    assert resolved.path.read_bytes() == wav.read_bytes()
    assert resolved.sha256 == sha256
    assert resolved.ref == PROMPT_REF
    assert {event.phase for event in events} == {"cache", "download", "verify"}
    assert all(event.ref == PROMPT_REF for event in events)


def test_offline_cache_hit_is_verified_and_offline_miss_is_mapped(tmp_path: Path) -> None:
    catalog_path, _, _ = _catalog(tmp_path)
    cache_dir = tmp_path / "cache"
    fetched = fetch_voice_prompt(
        PROMPT_REF,
        cache_dir=cache_dir,
        catalog_path=catalog_path,
    )
    events: list[AssetProgressEvent] = []

    cached = fetch_voice_prompt(
        PROMPT_REF,
        cache_dir=cache_dir,
        catalog_path=catalog_path,
        offline=True,
        progress=events.append,
    )
    assert cached.path == fetched.path
    assert [event.phase for event in events] == ["cache", "verify", "verify"]

    with pytest.raises(OfflineAssetError, match="offline"):
        fetch_voice_prompt(
            PROMPT_REF,
            cache_dir=tmp_path / "empty-cache",
            catalog_path=catalog_path,
            offline=True,
        )


def test_corrupt_voicefolio_cache_maps_to_asset_cache_error(tmp_path: Path) -> None:
    catalog_path, _, _ = _catalog(tmp_path)
    resolved = fetch_voice_prompt(
        PROMPT_REF,
        cache_dir=tmp_path / "cache",
        catalog_path=catalog_path,
    )
    resolved.path.write_bytes(b"corrupt")

    with pytest.raises(AssetCacheError, match="mismatch"):
        fetch_voice_prompt(
            PROMPT_REF,
            cache_dir=tmp_path / "cache",
            catalog_path=catalog_path,
            offline=True,
        )


@pytest.mark.parametrize(
    ("upstream_error", "expected_error"),
    [
        (voicefolio_cache.AccessError, AssetAccessError),
        (voicefolio_cache.DownloadError, AssetDownloadError),
    ],
)
def test_fetch_maps_voicefolio_download_errors(
    tmp_path: Path,
    upstream_error: type[Exception],
    expected_error: type[Exception],
) -> None:
    catalog_path, _, _ = _catalog(tmp_path)
    with patch(
        "voicefolio.cache.fetch",
        side_effect=upstream_error("provider failure"),
    ):
        with pytest.raises(expected_error, match="provider failure"):
            fetch_voice_prompt(
                PROMPT_REF,
                cache_dir=tmp_path / "cache",
                catalog_path=catalog_path,
            )


def test_unknown_and_invalid_refs_map_to_voice_prompt_error(tmp_path: Path) -> None:
    catalog_path, _, _ = _catalog(tmp_path)

    with pytest.raises(VoicePromptError, match="not in the active catalog"):
        inspect_voice_prompt_metadata(
            "kyutai-tts-voices:unknown/voice",
            catalog_path=catalog_path,
        )
    with pytest.raises(VoicePromptError, match="Invalid managed voice prompt reference"):
        inspect_voice_prompt_metadata("not-a-ref", catalog_path=catalog_path)


def test_legacy_pocket_catalog_has_migration_guidance(tmp_path: Path) -> None:
    legacy = tmp_path / "old.json"
    legacy.write_text(json.dumps({"kind": "pocket-voice-prompt-catalog"}), encoding="utf-8")

    with pytest.raises(CatalogUnavailableError, match="voicefolio migrate-pocket"):
        list_voice_prompt_metadata(catalog_path=legacy)


def test_voicefolio_entry_converts_to_pocketsynth_metadata(tmp_path: Path) -> None:
    catalog_path, _, sha256 = _catalog(tmp_path)

    prompt = VoicePromptInfo(
        ref=PROMPT_REF,
        source_repository="example/voice-fixtures",
        source_revision="fixture-revision",
        source_path="fixture/casual.wav",
        size=len(b"verified voice audio"),
        sha256=sha256,
        license="cc0-1.0",
        dataset="fixture",
        variant="original",
    )
    resolved = fetch_voice_prompt(
        prompt,
        cache_dir=tmp_path / "cache",
        catalog_path=catalog_path,
    )

    assert resolved.source_revision == prompt.source_revision
    assert resolved.sha256 == prompt.sha256


def test_pinned_prompt_rechecks_sha_and_revision_before_fetch(tmp_path: Path) -> None:
    catalog_path, _, sha256 = _catalog(tmp_path)
    pinned = VoicePromptInfo(
        ref=PROMPT_REF,
        source_repository="example/voice-fixtures",
        source_revision="fixture-revision",
        source_path="fixture/casual.wav",
        size=len(b"verified voice audio"),
        sha256=sha256,
        license="cc0-1.0",
        dataset="fixture",
        variant="original",
    )
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    raw["voices"][0]["source_revision"] = "changed-revision"
    catalog_path.write_text(json.dumps(raw), encoding="utf-8")

    from pocketsynth.errors import VoicePromptChangedError

    with patch("voicefolio.cache.fetch") as fetch:
        with pytest.raises(VoicePromptChangedError) as caught:
            fetch_voice_prompt(pinned, catalog_path=catalog_path)

    assert caught.value.expected_sha256 == pinned.sha256
    assert caught.value.actual_sha256 == pinned.sha256
    assert caught.value.expected_revision == "fixture-revision"
    assert caught.value.actual_revision == "changed-revision"
    fetch.assert_not_called()
