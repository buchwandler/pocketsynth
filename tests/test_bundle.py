import json
from pathlib import Path

import pytest

from pocketsynth.bundle import BundleMetadata, BundlePaths
from pocketsynth.errors import UnsupportedBundleError


def _bundle(tmp_path: Path) -> Path:
    data = {
        "bundle_name": "english_2026-10",
        "language": "english_2026-10",
        "schema_version": 2,
        "sample_rate": 24000,
        "samples_per_frame": 1920,
        "max_token_per_chunk": 50,
        "tokenizer_file": "tokenizer.model",
        "bos_before_voice_file": "bos_before_voice.npy",
        "supports_voice_cloning": False,
        "predefined_voices": ["alba"],
    }
    (tmp_path / "bundle.json").write_text(json.dumps(data))
    for name in (
        "tokenizer.model",
        "bos_before_voice.npy",
        "flow_lm_main_int8.onnx",
        "flow_lm_flow.onnx",
        "mimi_decoder.onnx",
        "text_conditioner.onnx",
    ):
        (tmp_path / name).write_bytes(b"x")
    return tmp_path


def test_metadata_and_int8_profile(tmp_path: Path) -> None:
    root = _bundle(tmp_path)
    metadata = BundleMetadata.load(root / "bundle.json")
    assert metadata.max_token_per_chunk == 50
    assert metadata.default_temperature is None
    paths = BundlePaths.from_directory(root, precision="int8")
    assert paths.flow_lm_main.name == "flow_lm_main_int8.onnx"
    assert paths.flow_lm_flow.name == "flow_lm_flow.onnx"
    assert paths.mimi_decoder.name == "mimi_decoder.onnx"
    assert paths.mimi_encoder is None
    assert paths.text_conditioner.name == "text_conditioner.onnx"
    assert "mimi_encoder" not in paths.runtime_files()


def test_fp32_profile_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedBundleError, match="only the 'int8' profile"):
        BundlePaths.from_directory(_bundle(tmp_path), precision="fp32")  # type: ignore[arg-type]


@pytest.mark.parametrize("schema_version", [True, 2.5, "2"])
def test_metadata_requires_integer_schema_version(tmp_path: Path, schema_version: object) -> None:
    root = _bundle(tmp_path)
    metadata_path = root / "bundle.json"
    data = json.loads(metadata_path.read_text())
    data["schema_version"] = schema_version
    metadata_path.write_text(json.dumps(data))

    with pytest.raises(UnsupportedBundleError, match="schema_version must be an integer"):
        BundleMetadata.load(metadata_path)


def test_v1_reference_cloning_bundle_is_rejected(tmp_path: Path) -> None:
    root = _bundle(tmp_path)
    metadata_path = root / "bundle.json"
    data = json.loads(metadata_path.read_text())
    data["supports_voice_cloning"] = True
    metadata_path.write_text(json.dumps(data))

    with pytest.raises(UnsupportedBundleError, match="reference-cloning bundle"):
        BundlePaths.from_directory(root)


def test_metadata_parses_default_temperature(tmp_path: Path) -> None:
    root = _bundle(tmp_path)
    metadata_path = root / "bundle.json"
    data = json.loads(metadata_path.read_text())
    data["default_temperature"] = 0.3
    metadata_path.write_text(json.dumps(data))

    metadata = BundleMetadata.load(metadata_path)

    assert metadata.default_temperature == 0.3


def test_metadata_rejects_invalid_default_temperature(tmp_path: Path) -> None:
    root = _bundle(tmp_path)
    metadata_path = root / "bundle.json"
    data = json.loads(metadata_path.read_text())
    data["default_temperature"] = True
    metadata_path.write_text(json.dumps(data))

    with pytest.raises(UnsupportedBundleError, match="default_temperature"):
        BundleMetadata.load(metadata_path)
