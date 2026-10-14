from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .asset_progress import AssetProgressCallback, AssetProgressEvent, ProgressPhase
from .errors import (
    AssetAccessError,
    AssetCacheError,
    AssetDownloadError,
    CatalogUnavailableError,
    OfflineAssetError,
    OptionalDependencyError,
    VoicePromptChangedError,
    VoicePromptError,
)

_PROMPT_NAMESPACE = "kyutai-tts-voices"
_LEGACY_CATALOG_KIND = "pocket-voice-prompt-catalog"


@dataclass(frozen=True, slots=True)
class ResolvedVoicePrompt:
    ref: str
    path: Path
    source_repository: str
    source_revision: str
    source_path: str
    size: int
    sha256: str
    license: str
    dataset: str
    variant: str


def _voicefolio() -> Any:
    try:
        return importlib.import_module("voicefolio")
    except ModuleNotFoundError as exc:
        if exc.name not in {"voicefolio", "voicefolio.cache"}:
            raise
        raise OptionalDependencyError(
            "Voicefolio is required for managed reference voices. Install pocketsynth with its runtime dependencies."
        ) from exc


def _mapped_error(exc: Exception, module: Any) -> Exception | None:
    if isinstance(exc, module.AccessError):
        return AssetAccessError(str(exc))
    if isinstance(exc, module.OfflineError):
        return OfflineAssetError(str(exc))
    if isinstance(exc, module.IntegrityError):
        return AssetCacheError(str(exc))
    if isinstance(exc, module.VoiceNotFoundError):
        return VoicePromptError(str(exc))
    if isinstance(exc, module.CatalogError):
        return CatalogUnavailableError(str(exc))
    if isinstance(exc, (module.AssetNotFoundError, module.DownloadError)):
        return AssetDownloadError(str(exc))
    return None


def _call_voicefolio(fn: Callable[[], Any], module: Any) -> Any:
    try:
        return fn()
    except Exception as exc:
        mapped = _mapped_error(exc, module)
        if mapped is None:
            raise
        raise mapped from exc


def _is_legacy_pocket_catalog(catalog_path: str | Path | None) -> bool:
    if catalog_path is None:
        return False
    try:
        raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(raw, dict) and raw.get("kind") == _LEGACY_CATALOG_KIND


def _load_catalog(catalog_path: str | Path | None) -> tuple[Any, Any]:
    module = _voicefolio()
    if _is_legacy_pocket_catalog(catalog_path):
        raise CatalogUnavailableError(
            "This custom catalog uses the legacy Pocket prompt schema. Migrate it with "
            "`voicefolio migrate-pocket OLD.json --output NEW.json` and pass the resulting "
            "Voicefolio catalog to catalog_path."
        )
    paths = [catalog_path] if catalog_path is not None else []
    catalog = _call_voicefolio(lambda: module.load_catalog(extra_paths=paths), module)
    return module, catalog


def _parse_prompt_ref(ref: str, module: Any) -> Any:
    if not isinstance(ref, str) or not ref.strip():
        raise VoicePromptError("Managed voice prompt reference must not be empty")
    try:
        parsed = module.VoiceRef.parse(ref)
    except (TypeError, ValueError) as exc:
        raise VoicePromptError(f"Invalid managed voice prompt reference: {ref!r}") from exc
    if parsed.namespace != _PROMPT_NAMESPACE:
        raise VoicePromptError(f"Not a managed Pocket voice prompt reference: {ref!r}")
    return parsed


def _get_prompt_entry(ref: str, catalog_path: str | Path | None) -> tuple[Any, Any]:
    module, catalog = _load_catalog(catalog_path)
    parsed = _parse_prompt_ref(ref, module)
    entry = _call_voicefolio(lambda: catalog.get(parsed), module)
    return module, entry


def inspect_voice_prompt_metadata(
    ref: str,
    *,
    cache_dir: str | Path | None = None,
    catalog_path: str | Path | None = None,
    offline: bool = False,
    refresh: bool = False,
) -> Any:
    """Resolve packaged/custom Voicefolio metadata without fetching the WAV."""
    del cache_dir, offline, refresh
    _, entry = _get_prompt_entry(ref, catalog_path)
    return entry


def list_voice_prompt_metadata(
    *,
    cache_dir: str | Path | None = None,
    catalog_path: str | Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    dataset: str | None = None,
    variant: str | None = None,
    license: str | None = None,
    progress: AssetProgressCallback | None = None,
) -> tuple[Any, ...]:
    """List the packaged/custom prompt catalog; listing does not perform network I/O."""
    del cache_dir, offline, refresh, progress
    module, catalog = _load_catalog(catalog_path)
    return _call_voicefolio(
        lambda: catalog.list(
            namespace=_PROMPT_NAMESPACE,
            dataset=dataset,
            variant=variant,
            license=license,
        ),
        module,
    )


def _adapt_progress(callback: AssetProgressCallback | None) -> Callable[[Any], None] | None:
    if callback is None:
        return None

    phase_map: dict[str, ProgressPhase] = {
        "cache_check": "cache",
        "download": "download",
        "verify": "verify",
        "ready": "verify",
    }

    def receive(value: Any) -> None:
        status = str(getattr(value, "phase", "progress"))
        callback(
            AssetProgressEvent(
                phase=phase_map.get(status, "download"),
                status=status,
                ref=str(getattr(value, "ref", "")) or None,
                completed=getattr(value, "completed", None),
                total=getattr(value, "total", None),
            )
        )

    return receive


def fetch_voice_prompt(
    source: Any,
    *,
    cache_dir: str | Path | None = None,
    catalog_path: str | Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    progress: AssetProgressCallback | None = None,
) -> ResolvedVoicePrompt:
    """Resolve catalog metadata, verify any pin, and fetch the reference WAV."""
    del refresh
    from .voice_prompts import VoicePromptInfo, _from_catalog_record

    if isinstance(source, VoicePromptInfo):
        expected = source
        ref = source.ref
    elif isinstance(source, str):
        expected = None
        ref = source
    else:
        raise TypeError("source must be a prompt reference or VoicePromptInfo")

    module, entry = _get_prompt_entry(ref, catalog_path)
    info = _from_catalog_record(entry)
    if expected is not None and (
        info.sha256 != expected.sha256 or info.source_revision != expected.source_revision
    ):
        raise VoicePromptChangedError(
            ref=ref,
            expected_sha256=expected.sha256,
            actual_sha256=info.sha256,
            expected_revision=expected.source_revision,
            actual_revision=info.source_revision,
        )

    try:
        cache_module = importlib.import_module("voicefolio.cache")
    except ModuleNotFoundError as exc:
        if exc.name not in {"voicefolio", "voicefolio.cache"}:
            raise
        raise OptionalDependencyError(
            "Voicefolio cache support is required for managed voices"
        ) from exc
    fetch = cache_module.fetch

    resolved = _call_voicefolio(
        lambda: fetch(
            entry,
            cache_dir=cache_dir,
            offline=offline,
            progress=_adapt_progress(progress),
        ),
        module,
    )
    return ResolvedVoicePrompt(
        ref=info.ref,
        path=Path(resolved.path),
        source_repository=info.source_repository,
        source_revision=info.source_revision,
        source_path=info.source_path,
        size=info.size,
        sha256=info.sha256,
        license=info.license,
        dataset=info.dataset,
        variant=info.variant,
    )


def resolve_voice_prompt(
    ref: str,
    *,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    progress: AssetProgressCallback | None = None,
) -> ResolvedVoicePrompt:
    """Fetch a managed prompt using the current catalog identity."""
    return fetch_voice_prompt(
        ref,
        cache_dir=cache_dir,
        offline=offline,
        progress=progress,
    )
