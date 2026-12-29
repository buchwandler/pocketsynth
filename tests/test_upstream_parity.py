from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest

from pocketsynth.bundle import BundleMetadata
from pocketsynth.errors import EmptyTextError, UnsupportedBundleError
from pocketsynth.frontend import PocketFrontend
from pocketsynth.runtime import PocketRuntime
from pocketsynth.types import SynthesisRequest, SynthesisSegment
from pocketsynth.voice import PreparedVoice

REFERENCE_REVISION = "796abfa0037a4172e9334566b3cfbf6df8eec240"


def _metadata(tmp_path: Path, **options: object) -> BundleMetadata:
    data: dict[str, object] = {
        "bundle_name": "parity-test",
        "language": "en",
        "schema_version": 2,
        "sample_rate": 24_000,
        "samples_per_frame": 1_920,
        "max_token_per_chunk": 64,
        "tokenizer_file": "tokenizer.model",
        "bos_before_voice_file": "bos.npy",
        **options,
    }
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return BundleMetadata.load(path)


class CharacterProcessor:
    """Tokenizer stub where whitespace and punctuation each consume a token."""

    def __init__(self) -> None:
        self.encoded: list[tuple[str, tuple[int, ...]]] = []

    def EncodeAsIds(self, text: str) -> list[int]:
        token_ids = [ord(character) for character in text]
        self.encoded.append((text, tuple(token_ids)))
        return token_ids


class RecordingBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def infer(self, token_ids: tuple[int, ...], **kwargs: object) -> SimpleNamespace:
        self.calls.append(tuple(token_ids))
        return SimpleNamespace(
            audio=np.ones(len(token_ids), dtype=np.float32),
            sample_rate=24_000,
            metadata=None,
        )


def test_metadata_validates_prompt_policy_types_and_replacement_mapping(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        append_terminal_punctuation=True,
        capitalize_first_letter=False,
        replace_characters={"~": "", "x": "ks"},
        remove_semicolons=False,
        pad_with_spaces_for_short_inputs=True,
    )

    assert metadata.append_terminal_punctuation is True
    assert metadata.capitalize_first_letter is False
    assert metadata.replace_characters is not None
    assert dict(metadata.replace_characters) == {"~": "", "x": "ks"}
    with pytest.raises(TypeError):
        cast(dict[str, str], metadata.replace_characters)["x"] = "changed"
    assert metadata.remove_semicolons is False
    assert metadata.pad_with_spaces_for_short_inputs is True


def test_legacy_missing_prompt_flags_remain_distinct_from_explicit_false(
    tmp_path: Path,
) -> None:
    legacy = _metadata(tmp_path)
    assert legacy.append_terminal_punctuation is None
    assert legacy.capitalize_first_letter is None
    assert legacy.replace_characters is None
    assert legacy.raw is not None
    assert "append_terminal_punctuation" not in legacy.raw

    explicit = _metadata(
        tmp_path,
        append_terminal_punctuation=False,
        capitalize_first_letter=False,
    )
    assert explicit.append_terminal_punctuation is False
    assert explicit.capitalize_first_letter is False


@pytest.mark.parametrize(
    "options",
    [
        {"append_terminal_punctuation": 1},
        {"capitalize_first_letter": "true"},
        {"remove_semicolons": None},
        {"pad_with_spaces_for_short_inputs": 0},
        {"replace_characters": None},
        {"replace_characters": []},
        {"replace_characters": {"ab": "x"}},
        {"replace_characters": {"x": 1}},
    ],
)
def test_metadata_rejects_malformed_prompt_policy(
    tmp_path: Path, options: dict[str, object]
) -> None:
    with pytest.raises(UnsupportedBundleError):
        _metadata(tmp_path, **options)


@pytest.mark.parametrize(
    ("raw_text", "options", "expected"),
    [
        ("hello world", {}, "Hello world."),
        ("hello,", {}, "Hello."),
        ('"hello"', {}, '"Hello".'),
        ('"hello!"', {}, '"Hello!"'),
        ("hello; world", {"remove_semicolons": True}, "Hello, world."),
        ("hello", {"pad_with_spaces_for_short_inputs": True}, "        Hello."),
        (
            "one two three four five",
            {"pad_with_spaces_for_short_inputs": True},
            "One two three four five.",
        ),
        (
            "hello",
            {"capitalize_first_letter": False, "append_terminal_punctuation": False},
            "hello",
        ),
        ("Price is 3.14", {}, "Price is 3.14."),
        ("Wait…", {}, "Wait…"),
        ("“hello…”", {}, "“Hello…”"),
        ("ßeta", {}, "SSeta."),
        ("one  two", {}, "One two."),
        ("one    two", {}, "One  two."),
        ("one" + chr(9) + "two", {}, "One" + chr(9) + "two."),
        ('"', {}, '"'),
        ("!!!", {}, "!!!"),
    ],
)
def test_preparation_matches_pinned_upstream_vectors(
    tmp_path: Path, raw_text: str, options: dict[str, object], expected: str
) -> None:
    assert REFERENCE_REVISION == "796abfa0037a4172e9334566b3cfbf6df8eec240"
    configuration: dict[str, object] = {
        "append_terminal_punctuation": True,
        "capitalize_first_letter": True,
        **options,
    }
    processor = CharacterProcessor()
    frontend = PocketFrontend(
        "unused",
        _metadata(tmp_path, **configuration),
        processor=processor,
    )

    prepared, token_ids = frontend.prepare_and_encode(raw_text)
    assert prepared == expected
    assert token_ids == tuple(ord(character) for character in expected)


def test_replacement_is_applied_once_and_deleted_text_is_empty(tmp_path: Path) -> None:
    frontend = PocketFrontend(
        "unused",
        _metadata(
            tmp_path,
            append_terminal_punctuation=True,
            capitalize_first_letter=False,
            replace_characters={"x": "xx", "~": ""},
        ),
        processor=CharacterProcessor(),
    )

    assert frontend.prepare_text("xylophone~") == "xxylophone."
    with pytest.raises(EmptyTextError):
        frontend.prepare_and_encode("~~~")


def test_chunk_inference_uses_padded_final_model_text_and_exact_limited_ids(
    tmp_path: Path,
) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=17,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
        pad_with_spaces_for_short_inputs=True,
    )
    processor = CharacterProcessor()
    frontend = PocketFrontend("unused", metadata, processor=processor)
    backend = RecordingBackend()
    with patch("pocketsynth.runtime.PocketFrontend", return_value=frontend):
        runtime = PocketRuntime(
            paths=None,
            metadata=metadata,
            tokenizer_path=Path("unused"),
            runtime=backend,
            bundle_id="parity-test",
            precision="int8",
        )

    voice = PreparedVoice(
        state=object(),
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    chunks = list(
        runtime.iter_chunks(
            SynthesisSegment(id="parity", text="one two three four five"),
            voice=voice,
        )
    )

    assert chunks
    assert [chunk.text for chunk in chunks] == ["one two", "three", "four", "five"]
    assert all(chunk.model_text.startswith("        ") for chunk in chunks)
    assert all(0 < len(chunk.token_ids) <= metadata.max_token_per_chunk for chunk in chunks)
    assert [chunk.token_ids for chunk in chunks] == backend.calls
    assert all(
        chunk.token_ids == tuple(ord(character) for character in chunk.model_text)
        for chunk in chunks
    )


def test_measure_strict_and_single_chunk_share_the_final_token_sequence(
    tmp_path: Path,
) -> None:
    metadata = _metadata(
        tmp_path,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())
    backend = RecordingBackend()
    with patch("pocketsynth.runtime.PocketFrontend", return_value=frontend):
        runtime = PocketRuntime(
            paths=None,
            metadata=metadata,
            tokenizer_path=Path("unused"),
            runtime=backend,
            bundle_id="parity-test",
            precision="int8",
        )

    request = SynthesisRequest(id="same-text", text="hello")
    measure = runtime.measure_request(request)
    assert measure.amount == len("Hello.")
    assert backend.calls == []

    voice = PreparedVoice(
        state=object(),
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    runtime.synthesize(request, voice=voice)
    chunks = list(runtime.iter_chunks(SynthesisSegment(id="same-text", text="hello"), voice=voice))

    assert len(chunks) == 1
    assert chunks[0].text == "hello"
    assert chunks[0].model_text == "Hello."
    assert backend.calls == [chunks[0].token_ids, chunks[0].token_ids]


@pytest.mark.parametrize(
    ("raw_text", "limit", "expected_raw_chunks"),
    [
        ("Dr. Smith left. Next line.", 18, ["Dr. Smith left.", "Next line."]),
        ("He said “Stop.” Next line.", 18, ["He said “Stop.”", "Next line."]),
        (
            "Use e.g. this example. Next line.",
            24,
            ["Use e.g. this example.", "Next line."],
        ),
        (
            "Email jo@icloud.com now. Visit www.kyutai.org.",
            29,
            ["Email jo@icloud.com now.", "Visit www.kyutai.org."],
        ),
        ("Fee 822,95, next phrase.", 17, ["Fee 822,95, next", "phrase."]),
        ("Wait... Next one.", 12, ["Wait...", "Next one."]),
    ],
)
def test_chunk_boundaries_protect_titles_quotes_decimals_and_ellipses(
    tmp_path: Path, raw_text: str, limit: int, expected_raw_chunks: list[str]
) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=limit,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())
    backend = RecordingBackend()
    with patch("pocketsynth.runtime.PocketFrontend", return_value=frontend):
        runtime = PocketRuntime(
            paths=None,
            metadata=metadata,
            tokenizer_path=Path("unused"),
            runtime=backend,
            bundle_id="parity-test",
            precision="int8",
        )

    voice = PreparedVoice(
        state=object(),
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    chunks = list(runtime.iter_chunks(SynthesisSegment(id="boundary", text=raw_text), voice=voice))

    assert [chunk.text for chunk in chunks] == expected_raw_chunks
    assert all(len(chunk.token_ids) <= limit for chunk in chunks)
    assert [chunk.token_ids for chunk in chunks] == backend.calls


def test_long_text_candidate_tokenization_cost_is_bounded_by_chunk_size(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=64,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    processor = CharacterProcessor()
    frontend = PocketFrontend("unused", metadata, processor=processor)
    text = " ".join(["Alpha beta gamma." for _ in range(200)])

    chunks = frontend._plan_chunks(text)
    candidate_characters = sum(len(candidate) for candidate, _ in processor.encoded)

    assert len(chunks) > 1
    assert candidate_characters < len(text) * 10


def test_exact_limit_includes_model_punctuation(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=6,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())

    assert frontend.split_for_model("hello") == ("Hello.",)


def test_punctuation_induced_overflow_is_unsplittable_and_not_truncated(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=5,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())

    with pytest.raises(ValueError, match="single Pocket tokenization unit"):
        frontend.split_for_model("hello")


def test_non_idempotent_replacement_is_applied_once_per_chunk_candidate(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=6,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
        replace_characters={"x": "xx"},
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())
    backend = RecordingBackend()
    with patch("pocketsynth.runtime.PocketFrontend", return_value=frontend):
        runtime = PocketRuntime(
            paths=None,
            metadata=metadata,
            tokenizer_path=Path("unused"),
            runtime=backend,
            bundle_id="parity-test",
            precision="int8",
        )

    voice = PreparedVoice(
        state=object(),
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    chunks = list(
        runtime.iter_chunks(SynthesisSegment(id="replacement", text="x x x x x"), voice=voice)
    )

    assert [chunk.text for chunk in chunks] == ["x x", "x x", "x"]
    assert [chunk.model_text for chunk in chunks] == ["Xx xx.", "Xx xx.", "Xx."]
    assert [chunk.token_ids for chunk in chunks] == backend.calls


def test_all_chunks_are_validated_before_the_first_inference(tmp_path: Path) -> None:
    metadata = _metadata(
        tmp_path,
        max_token_per_chunk=6,
        append_terminal_punctuation=True,
        capitalize_first_letter=True,
    )
    frontend = PocketFrontend("unused", metadata, processor=CharacterProcessor())
    backend = RecordingBackend()
    with patch("pocketsynth.runtime.PocketFrontend", return_value=frontend):
        runtime = PocketRuntime(
            paths=None,
            metadata=metadata,
            tokenizer_path=Path("unused"),
            runtime=backend,
            bundle_id="parity-test",
            precision="int8",
        )

    voice = PreparedVoice(
        state=object(),
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    with pytest.raises(ValueError, match="single Pocket tokenization unit"):
        list(
            runtime.iter_chunks(
                SynthesisSegment(id="overflow", text="hello superlongword"),
                voice=voice,
            )
        )

    assert backend.calls == []
