from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .errors import BundleNotFoundError, UnsupportedBundleError

Precision = Literal["int8"]


def _validate_precision(value: object) -> Precision:
    if value != "int8":
        raise UnsupportedBundleError("Pocket ONNX v2 supports only the 'int8' profile")
    return "int8"


def _validated_default_temperature(value: object, *, source: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 2.0
    ):
        raise UnsupportedBundleError(
            f"{source} default_temperature must be finite and between 0 and 2"
        )
    return float(value)


def _validated_optional_bool(raw: Mapping[str, Any], key: str, *, source: str) -> bool | None:
    if key not in raw:
        return None
    value = raw[key]
    if not isinstance(value, bool):
        raise UnsupportedBundleError(f"{source} {key} must be a boolean")
    return value


def _validated_replace_characters(value: object, *, source: str) -> Mapping[str, str] | None:
    if value is None:
        raise UnsupportedBundleError(f"{source} replace_characters must be an object")
    if not isinstance(value, Mapping):
        raise UnsupportedBundleError(f"{source} replace_characters must be an object")

    replacements: dict[str, str] = {}
    for key, replacement in value.items():
        if not isinstance(key, str) or len(key) != 1 or 0xD800 <= ord(key) <= 0xDFFF:
            raise UnsupportedBundleError(
                f"{source} replace_characters keys must be single Unicode characters"
            )
        if not isinstance(replacement, str) or any(
            0xD800 <= ord(character) <= 0xDFFF for character in replacement
        ):
            raise UnsupportedBundleError(
                f"{source} replace_characters values must be valid Unicode strings"
            )
        replacements[key] = replacement
    return MappingProxyType(replacements)


@dataclass(frozen=True, slots=True)
class BundleMetadata:
    path: Path
    bundle_name: str
    language: str
    schema_version: int
    sample_rate: int
    samples_per_frame: int
    max_token_per_chunk: int
    tokenizer_file: str
    bos_before_voice_file: str
    remove_semicolons: bool | None = None
    pad_with_spaces_for_short_inputs: bool | None = None
    append_terminal_punctuation: bool | None = None
    capitalize_first_letter: bool | None = None
    replace_characters: Mapping[str, str] | None = None
    model_recommended_frames_after_eos: int | None = None
    predefined_voices: tuple[str, ...] = ()
    raw: dict[str, Any] | None = None
    default_temperature: float | None = None

    @classmethod
    def load(cls, path: str | Path) -> BundleMetadata:
        source = Path(path)
        if not source.is_file():
            raise BundleNotFoundError(f"Missing Pocket bundle metadata: {source}")
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UnsupportedBundleError(f"Invalid Pocket bundle metadata: {source}") from exc
        required = {
            "bundle_name",
            "language",
            "schema_version",
            "sample_rate",
            "samples_per_frame",
            "max_token_per_chunk",
            "tokenizer_file",
            "bos_before_voice_file",
        }
        missing = sorted(required - set(raw))
        if missing:
            raise UnsupportedBundleError(f"Pocket bundle metadata is missing: {', '.join(missing)}")
        schema_version = raw["schema_version"]
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            raise UnsupportedBundleError(f"{source} schema_version must be an integer")
        return cls(
            path=source.resolve(),
            bundle_name=str(raw["bundle_name"]),
            language=str(raw["language"]),
            schema_version=schema_version,
            sample_rate=int(raw["sample_rate"]),
            samples_per_frame=int(raw["samples_per_frame"]),
            max_token_per_chunk=int(raw["max_token_per_chunk"]),
            tokenizer_file=str(raw["tokenizer_file"]),
            bos_before_voice_file=str(raw["bos_before_voice_file"]),
            remove_semicolons=_validated_optional_bool(
                raw, "remove_semicolons", source=str(source)
            ),
            pad_with_spaces_for_short_inputs=_validated_optional_bool(
                raw, "pad_with_spaces_for_short_inputs", source=str(source)
            ),
            append_terminal_punctuation=_validated_optional_bool(
                raw, "append_terminal_punctuation", source=str(source)
            ),
            capitalize_first_letter=_validated_optional_bool(
                raw, "capitalize_first_letter", source=str(source)
            ),
            replace_characters=_validated_replace_characters(
                raw["replace_characters"], source=str(source)
            )
            if "replace_characters" in raw
            else None,
            model_recommended_frames_after_eos=(
                int(raw["model_recommended_frames_after_eos"])
                if raw.get("model_recommended_frames_after_eos") is not None
                else None
            ),
            predefined_voices=tuple(str(v) for v in raw.get("predefined_voices", ())),
            default_temperature=_validated_default_temperature(
                raw.get("default_temperature"), source=str(source)
            ),
            raw=dict(raw),
        )

    @property
    def frame_duration(self) -> float:
        return self.samples_per_frame / self.sample_rate


@dataclass(frozen=True, slots=True)
class BundlePaths:
    root: Path
    metadata: BundleMetadata
    tokenizer: Path
    bos_conditioning: Path
    flow_lm_main: Path
    flow_lm_flow: Path
    mimi_decoder: Path
    mimi_encoder: Path | None
    text_conditioner: Path
    precision: Precision

    @classmethod
    def from_directory(cls, directory: str | Path, *, precision: Precision = "int8") -> BundlePaths:
        precision = _validate_precision(precision)
        root = Path(directory).expanduser().resolve()
        metadata = BundleMetadata.load(root / "bundle.json")
        if metadata.schema_version != 2:
            raise UnsupportedBundleError(
                f"Pocket ONNX v2 requires bundle schema_version 2; found {metadata.schema_version}"
            )
        if metadata.raw and metadata.raw.get("supports_voice_cloning") is True:
            raise UnsupportedBundleError("Pocket ONNX v2 cannot load a reference-cloning bundle")
        if any((root / name).exists() for name in ("mimi_encoder.onnx", "mimi_encoder_int8.onnx")):
            raise UnsupportedBundleError(
                "Pocket ONNX v2 bundle must not include Mimi encoder artifacts"
            )

        def required(name: str) -> Path:
            path = root / name
            if not path.is_file():
                raise BundleNotFoundError(f"Missing Pocket bundle artifact: {path}")
            return path

        return cls(
            root=root,
            metadata=metadata,
            tokenizer=required(metadata.tokenizer_file),
            bos_conditioning=required(metadata.bos_before_voice_file),
            flow_lm_main=required("flow_lm_main_int8.onnx"),
            flow_lm_flow=required("flow_lm_flow.onnx"),
            mimi_decoder=required("mimi_decoder.onnx"),
            mimi_encoder=None,
            text_conditioner=required("text_conditioner.onnx"),
            precision=precision,
        )

    def runtime_files(self) -> dict[str, Path]:
        return {
            "bundle_metadata": self.metadata.path,
            "bos_conditioning": self.bos_conditioning,
            "flow_lm_main": self.flow_lm_main,
            "flow_lm_flow": self.flow_lm_flow,
            "mimi_decoder": self.mimi_decoder,
            "text_conditioner": self.text_conditioner,
        }
