from __future__ import annotations

from .bundle import BundleMetadata

_LANGUAGE_MAP = {
    "english_2026-10": "en",
    "english": "en",
    "en": "en",
    "french": "fr",
    "fr": "fr",
    "german": "de",
    "de": "de",
    "italian": "it",
    "it": "it",
    "portuguese": "pt",
    "pt": "pt",
    "spanish": "es",
    "es": "es",
    "dutch": "nl",
    "nl": "nl",
}


def normalize_language(language: str) -> str:
    value = language.strip().casefold().replace("_", "-")
    return _LANGUAGE_MAP.get(
        value, _LANGUAGE_MAP.get(value.split("-", 1)[0], value.split("-", 1)[0])
    )


def bundle_language(metadata: BundleMetadata) -> str:
    """Return the normalized language declared by a Pocket bundle."""
    return normalize_language(metadata.language)
