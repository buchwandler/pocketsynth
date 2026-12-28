from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bundle import BundleMetadata
from .errors import EmptyTextError, OptionalDependencyError

_TERMINAL_PUNCTUATION = ".!?…"
_WEAK_PUNCTUATION = ",;:-–—"
_CLOSERS = "\"'”’)]»"
_OPENERS = "\"'“‘([«"
_TITLES = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e.", "a.m.", "p.m."}
_ENDS_WITH_DECIMAL_NUMBER = re.compile(r"\d[.,]\d+\W*$")


def _ensure_terminal_punctuation(text: str) -> str:
    core = text.rstrip(_CLOSERS + " ")
    closers = text[len(core) :].strip()
    if not core or core[-1] in _TERMINAL_PUNCTUATION:
        return text
    if core[-1] in _WEAK_PUNCTUATION:
        return core.rstrip(_WEAK_PUNCTUATION + " ") + "." + closers
    return text + "."


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    index = 0
    while index < len(text):
        if text.startswith("...", index):
            marker_end = index + 3
        elif text[index] in _TERMINAL_PUNCTUATION:
            marker_end = index + 1
        else:
            index += 1
            continue

        boundary_end = marker_end
        while boundary_end < len(text) and text[boundary_end] in _CLOSERS:
            boundary_end += 1
        if boundary_end < len(text) and text[boundary_end].isspace():
            next_start = boundary_end
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            previous_words = text[start:marker_end].split()
            previous_word = previous_words[-1].strip(_OPENERS) if previous_words else ""
            if next_start < len(text) and previous_word not in _TITLES:
                parts.append(text[start:boundary_end])
                start = next_start
                index = next_start
                continue
        index = marker_end

    if start < len(text):
        parts.append(text[start:])
    return parts or [text]


def _split_clauses(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for index, character in enumerate(text):
        if character not in ",;:" or index + 1 >= len(text) or not text[index + 1].isspace():
            continue
        if character == "," and _ENDS_WITH_DECIMAL_NUMBER.search(text[start:index].rstrip()):
            continue

        next_start = index + 1
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1
        parts.append(text[start : index + 1])
        start = next_start

    if start < len(text):
        parts.append(text[start:])
    return parts or [text]


@dataclass(frozen=True, slots=True)
class _PlannedChunk:
    raw_text: str
    model_text: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _OversizedText:
    raw_text: str


class PocketFrontend:
    """Pocket model text normalization, SentencePiece encoding, and token-limit chunking.

    The caller owns document semantics. Chunks exist only to satisfy model limits.
    """

    def __init__(
        self,
        tokenizer_path: str | Path,
        metadata: BundleMetadata,
        *,
        processor: Any | None = None,
    ) -> None:
        self.metadata = metadata
        if processor is None:
            try:
                import sentencepiece as spm
            except ModuleNotFoundError as exc:
                raise OptionalDependencyError(
                    "Pocket tokenization requires sentencepiece. Install pocketsynth."
                ) from exc
            processor = spm.SentencePieceProcessor()
            if not processor.Load(str(tokenizer_path)):
                raise ValueError(f"Could not load SentencePiece model: {tokenizer_path}")
        self.processor = processor

    def prepare_text(self, text: str) -> str:
        value = text.strip()
        replacements = self.metadata.replace_characters
        if replacements:
            translation_table: dict[int, str | int | None] = {
                ord(key): replacement for key, replacement in replacements.items()
            }
            value = " ".join(value.translate(str.maketrans(translation_table)).split())
            value = re.sub(r"([.!?…])\s*[,;:]", r"\1", value)
        if not value:
            raise EmptyTextError("text must not be empty or whitespace")

        value = value.replace("\n", " ").replace("\r", " ").replace("  ", " ")
        if self.metadata.remove_semicolons is True:
            value = value.replace(";", ",")
        word_count = len(value.split())

        if self.metadata.capitalize_first_letter is True:
            start = len(value) - len(value.lstrip(_OPENERS))
            if start < len(value) and not value[start].isupper():
                value = value[:start] + value[start].upper() + value[start + 1 :]
        if self.metadata.append_terminal_punctuation is True:
            value = _ensure_terminal_punctuation(value)
        if self.metadata.pad_with_spaces_for_short_inputs is True and word_count < 5:
            value = " " * 8 + value
        return value

    def prepare_and_encode(self, text: str) -> tuple[str, tuple[int, ...]]:
        prepared = self.prepare_text(text)
        return prepared, self.encode_prepared(prepared)

    def encode_prepared(self, prepared: str) -> tuple[int, ...]:
        """Encode text that has already passed through :meth:`prepare_text`."""
        if not prepared:
            return ()
        values = self.processor.EncodeAsIds(prepared)
        return tuple(int(value) for value in values)

    def encode(self, text: str) -> tuple[int, ...]:
        _, token_ids = self.prepare_and_encode(text)
        return token_ids

    def _plan_chunks(self, text: str) -> tuple[_PlannedChunk, ...]:
        full = self._encode_chunk(text)
        limit = self.metadata.max_token_per_chunk
        if len(full.token_ids) <= limit:
            return (full,)

        result: list[_PlannedChunk] = []
        sentence_parts = self._pack_parts(_split_sentences(text), limit)
        for sentence in sentence_parts:
            if isinstance(sentence, _PlannedChunk):
                result.append(sentence)
                continue
            clause_parts = self._pack_parts(_split_clauses(sentence.raw_text), limit)
            for clause in clause_parts:
                if isinstance(clause, _PlannedChunk):
                    result.append(clause)
                    continue
                word_parts = self._pack_parts(clause.raw_text.split(), limit)
                for word_part in word_parts:
                    if isinstance(word_part, _OversizedText):
                        raise ValueError(
                            "A single Pocket tokenization unit exceeds max_token_per_chunk; "
                            "cannot split safely by whitespace"
                        )
                    result.append(word_part)
        return tuple(result)

    def split_for_model(self, text: str) -> tuple[str, ...]:
        return tuple(chunk.model_text for chunk in self._plan_chunks(text))

    def _encode_chunk(self, raw_text: str) -> _PlannedChunk:
        model_text, token_ids = self.prepare_and_encode(raw_text)
        if not token_ids:
            raise EmptyTextError("chunk text produced no Pocket tokens")
        return _PlannedChunk(raw_text=raw_text, model_text=model_text, token_ids=token_ids)

    def _pack_parts(
        self, parts: Sequence[str], limit: int
    ) -> tuple[_PlannedChunk | _OversizedText, ...]:
        result: list[_PlannedChunk | _OversizedText] = []
        current: _PlannedChunk | None = None
        for raw_part in parts:
            part = raw_part.strip()
            if not part:
                continue

            candidate_text = part if current is None else f"{current.raw_text} {part}"
            try:
                candidate = self._encode_chunk(candidate_text)
            except EmptyTextError:
                continue
            if len(candidate.token_ids) <= limit:
                current = candidate
                continue

            if current is not None:
                result.append(current)
                current = None
            try:
                single = self._encode_chunk(part)
            except EmptyTextError:
                continue
            if len(single.token_ids) <= limit:
                current = single
            else:
                result.append(_OversizedText(raw_text=part))

        if current is not None:
            result.append(current)
        return tuple(result)
