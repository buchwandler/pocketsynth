from __future__ import annotations

import hashlib
import importlib
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

from pocketsynth.runtime import PocketRuntime

voicefolio = importlib.import_module("voicefolio")

PROMPT_REF = "kyutai-tts-voices:fixture/casual"


def test_runtime_prepare_voice_fetches_through_voicefolio_not_onnxvoice(tmp_path: Path) -> None:
    source_wav = tmp_path / "source.wav"
    with wave.open(str(source_wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x10\x00" * 256)
    audio = source_wav.read_bytes()
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "kind": "voicefolio-catalog",
                "namespace": "kyutai-tts-voices",
                "voices": [
                    {
                        "id": "fixture/casual",
                        "dataset": "fixture",
                        "variant": "original",
                        "format": "wav",
                        "url": source_wav.as_uri(),
                        "size": len(audio),
                        "sha256": hashlib.sha256(audio).hexdigest(),
                        "source_repository": "example/voice-fixtures",
                        "source_revision": "fixture-revision",
                        "source_path": "fixture/casual.wav",
                        "license": "cc0-1.0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    catalog = voicefolio.Catalog.from_paths([catalog_path])

    onnx_runtime = MagicMock()
    onnx_runtime.prepare_voice.return_value = object()
    runtime = cast(Any, object.__new__(PocketRuntime))
    runtime.metadata = SimpleNamespace(sample_rate=24000, predefined_voices=())
    runtime.runtime = onnx_runtime
    runtime.bundle_id = "fixture-bundle"
    runtime.source_revision = "bundle-revision"
    runtime._cache_dir = tmp_path / "cache"
    runtime._offline = False
    runtime._progress = None
    runtime._closed = False

    with (
        patch("voicefolio.load_catalog", return_value=catalog),
        patch(
            "pocketsynth._onnxvoice._onnxvoice",
            side_effect=AssertionError("managed prompt fetch must not use OnnxVoice"),
        ) as onnxvoice,
    ):
        prepared = runtime.prepare_voice(PROMPT_REF)

    assert prepared.voice_prompt is not None
    assert prepared.voice_prompt.ref == PROMPT_REF
    assert prepared.voice_prompt.sha256 == hashlib.sha256(audio).hexdigest()
    assert prepared.fingerprint is not None
    onnx_runtime.prepare_voice.assert_called_once()
    onnxvoice.assert_not_called()
