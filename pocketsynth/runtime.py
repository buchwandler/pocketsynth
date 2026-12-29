from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ._onnxvoice import (
    ResolvedPocketBundle,
    _call,
    install_pretrained_bundle,
    normalize_pocket_voice_ref,
    open_installed_bundle,
    open_local_bundle,
    runtime_diagnostics,
)
from ._voicefolio import ResolvedVoicePrompt, fetch_voice_prompt
from .asset_progress import AssetProgressCallback
from .bundle import (
    BundleMetadata,
    BundlePaths,
    Precision,
    _validate_precision,
    _validated_default_temperature,
)
from .config import DEFAULT_TEMPERATURE, GenerationConfig
from .diagnostics import RuntimeDiagnostics, SynthesisTiming
from .errors import (
    EmptyTextError,
    InvalidGenerationConfigError,
    InvalidLanguageError,
    InvalidRequestError,
    InvalidVoiceError,
    ModelInferenceError,
    RuntimeCapabilityError,
    RuntimeClosedError,
    SynthesisInputTooLongError,
    UnsupportedBundleError,
    UnsupportedFeatureError,
    VoicePromptError,
)
from .frontend import PocketFrontend
from .language import bundle_language as resolve_bundle_language
from .language import normalize_language
from .types import (
    RenderedChunk,
    RequestMeasure,
    SynthesisRequest,
    SynthesisResult,
    SynthesisSegment,
)
from .voice import PreparedVoice, _looks_like_path_string, prepare_voice
from .voice_level import VoiceLevelConfig, apply_voice_level_calibration
from .voice_prompts import VoicePromptInfo
from .voice_prompts import inspect_voice_prompt as query_inspect_voice_prompt
from .voice_prompts import list_voice_prompts as query_voice_prompts


@dataclass(frozen=True, slots=True)
class _EncodedRequest:
    language: str
    model_text: str
    token_ids: tuple[int, ...]
    measure: RequestMeasure


@dataclass(frozen=True, slots=True)
class _InferenceOutput:
    audio: np.ndarray
    metadata: Mapping[str, object]
    frames_after_eos: int | None
    frames_after_eos_source: str


class PocketRuntime:
    """Low-level Pocket bundle runtime backed by an OnnxVoice PocketAdapter."""

    def __init__(
        self,
        *,
        paths: BundlePaths | None,
        metadata: BundleMetadata,
        tokenizer_path: Path,
        runtime: Any,
        bundle_id: str | None = None,
        precision: str | None = None,
        source_revision: str | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        progress: AssetProgressCallback | None = None,
    ) -> None:
        self.paths = paths
        self.metadata = metadata
        self.tokenizer_path = tokenizer_path
        self.runtime = runtime
        self.bundle_id = bundle_id or metadata.bundle_name
        self.precision = precision
        self.source_revision = source_revision
        self._cache_dir = cache_dir
        self._offline = offline
        self._progress = progress
        self.frontend = PocketFrontend(tokenizer_path, metadata)
        self._closed = False

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        precision: Precision = "int8",
        providers: Sequence[Any] | str | None = None,
        provider_options: Mapping[str, Any] | None = None,
        session_options: Any | None = None,
    ) -> PocketRuntime:  # noqa: UP037
        paths = BundlePaths.from_directory(directory, precision=precision)
        runtime = open_local_bundle(
            paths,
            providers=providers,
            provider_options=provider_options,
            session_options=session_options,
        )
        return cls(
            paths=paths,
            metadata=paths.metadata,
            tokenizer_path=paths.tokenizer,
            runtime=runtime,
            precision=precision,
        )

    @classmethod
    def from_pretrained(
        cls,
        bundle: str,
        *,
        precision: Precision = "int8",
        cache_dir: str | Path | None = None,
        offline: bool | None = None,
        refresh_catalog: bool = False,
        force_download: bool = False,
        providers: Sequence[Any] | str | None = None,
        provider_options: Mapping[str, Any] | None = None,
        session_options: Any | None = None,
        progress: AssetProgressCallback | None = None,
    ) -> PocketRuntime:
        precision = _validate_precision(precision)
        resolved = install_pretrained_bundle(
            bundle,
            precision=precision,
            cache_dir=cache_dir,
            offline=offline,
            refresh_catalog=refresh_catalog,
            force_download=force_download,
            progress=progress,
        )
        return cls.from_resolved(
            resolved,
            providers=providers,
            provider_options=provider_options,
            session_options=session_options,
            cache_dir=cache_dir,
            offline=bool(offline),
            progress=progress,
        )

    @classmethod
    def from_resolved(
        cls,
        resolved: ResolvedPocketBundle,
        *,
        providers: Sequence[Any] | str | None = None,
        provider_options: Mapping[str, Any] | None = None,
        session_options: Any | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        progress: AssetProgressCallback | None = None,
    ) -> PocketRuntime:  # noqa: UP037
        metadata = BundleMetadata.load(resolved.metadata_path)
        precision = _validate_precision(resolved.precision)
        if metadata.schema_version != 2:
            raise UnsupportedBundleError(
                f"Pocket ONNX v2 requires bundle schema_version 2; found {metadata.schema_version}"
            )
        if metadata.raw and metadata.raw.get("supports_voice_cloning") is True:
            raise UnsupportedBundleError("Pocket ONNX v2 cannot load a reference-cloning bundle")
        raw_voice_names = resolved.metadata.get("predefined_voice_names")
        if raw_voice_names is not None:
            if not isinstance(raw_voice_names, Sequence) or isinstance(
                raw_voice_names, (str, bytes)
            ):
                raise UnsupportedBundleError(
                    "Pocket catalog predefined_voice_names must be a sequence"
                )
            catalog_voice_names = tuple(raw_voice_names)
            if not all(isinstance(name, str) for name in catalog_voice_names):
                raise UnsupportedBundleError(
                    "Pocket catalog predefined_voice_names must contain strings"
                )
            if metadata.predefined_voices and set(metadata.predefined_voices) != set(
                catalog_voice_names
            ):
                raise UnsupportedBundleError(
                    "Pocket bundle and catalog disagree about predefined voice names"
                )
            if not metadata.predefined_voices:
                metadata = replace(metadata, predefined_voices=catalog_voice_names)
        catalog_temperature = _validated_default_temperature(
            resolved.metadata.get("default_temperature"), source="Pocket catalog"
        )
        if catalog_temperature is not None:
            if (
                metadata.default_temperature is not None
                and metadata.default_temperature != catalog_temperature
            ):
                raise UnsupportedBundleError(
                    "Pocket bundle and catalog disagree about default_temperature"
                )
            if metadata.default_temperature is None:
                metadata = replace(metadata, default_temperature=catalog_temperature)
        runtime = open_installed_bundle(
            resolved,
            providers=providers,
            provider_options=provider_options,
            session_options=session_options,
            cache_dir=cache_dir,
            offline=offline,
        )
        return cls(
            paths=None,
            metadata=metadata,
            tokenizer_path=resolved.tokenizer_path,
            runtime=runtime,
            bundle_id=resolved.bundle_id,
            precision=precision,
            source_revision=resolved.source_revision,
            cache_dir=cache_dir,
            offline=offline,
            progress=progress,
        )

    @property
    def predefined_voices(self) -> tuple[str, ...]:
        return tuple(getattr(self.runtime, "predefined_voices", self.metadata.predefined_voices))

    def list_voice_prompts(
        self,
        *,
        dataset: str | None = None,
        variant: str | None = None,
        license: str | None = None,
        refresh: bool = False,
    ) -> tuple[VoicePromptInfo, ...]:
        self._ensure_open()
        return query_voice_prompts(
            cache_dir=self._cache_dir,
            offline=self._offline,
            refresh=refresh,
            dataset=dataset,
            variant=variant,
            license=license,
            progress=self._progress,
        )

    def inspect_voice_prompt(self, ref: str, *, refresh: bool = False) -> VoicePromptInfo:
        self._ensure_open()
        return query_inspect_voice_prompt(
            ref,
            cache_dir=self._cache_dir,
            offline=self._offline,
            refresh=refresh,
        )

    @property
    def bundle_language(self) -> str:
        return resolve_bundle_language(self.metadata)

    def _validate_language(self, language: str | None) -> str:
        bundle_language = self.bundle_language
        if language is not None and (
            not language.strip() or normalize_language(language) != bundle_language
        ):
            raise InvalidLanguageError(
                f"Language {language!r} is incompatible with Pocket bundle "
                f"{self.bundle_id!r} (language {bundle_language!r})"
            )
        return bundle_language

    @staticmethod
    def _is_v2_predefined_voice_state(voice: PreparedVoice) -> bool:
        return (
            voice.metadata.get("kind") == "predefined"
            and voice.metadata.get("bundle_schema_version") == 2
        )

    @property
    def sample_rate(self) -> int:
        return self.metadata.sample_rate

    def _resolve_voice_prompt(self, source: str | VoicePromptInfo) -> ResolvedVoicePrompt:
        return fetch_voice_prompt(
            source,
            cache_dir=self._cache_dir,
            offline=self._offline,
            progress=self._progress,
        )

    def prepare_voice(self, source: Any) -> PreparedVoice:
        self._ensure_open()
        if isinstance(source, str) and source.casefold().startswith("pocket:"):
            normalized = normalize_pocket_voice_ref(source)
            item_id = normalized.partition(":")[2]
            bundle_id, separator, voice_id = item_id.partition("/")
            if separator:
                if bundle_id != self.bundle_id:
                    raise VoicePromptError(
                        f"Pocket voice reference targets {bundle_id!r}, but the active bundle is "
                        f"{self.bundle_id!r}"
                    )
                source = voice_id
        if isinstance(source, PreparedVoice) and not self._is_v2_predefined_voice_state(source):
            raise RuntimeCapabilityError(
                "Pocket ONNX v2 accepts only catalogued predefined voice states; legacy embedding-based "
                "and reference-audio voice states are unsupported."
            )
        if isinstance(source, (Path, tuple, VoicePromptInfo)) or (
            isinstance(source, str)
            and (source.startswith("kyutai-tts-voices:") or _looks_like_path_string(source))
        ):
            raise RuntimeCapabilityError(
                "Pocket ONNX v2 has no Mimi encoder; reference-audio voice cloning is unsupported. "
                "Use a catalogued predefined voice state."
            )

        def load_voice() -> PreparedVoice:
            return prepare_voice(
                self.runtime,
                source,
                sample_rate=self.sample_rate,
                bundle_id=self.bundle_id,
                source_revision=self.source_revision,
                predefined_voices=self.predefined_voices,
                managed_voice_resolver=self._resolve_voice_prompt,
            )

        if isinstance(source, str) and source in self.predefined_voices:
            voice = _call("prepare_voice", load_voice)
        else:
            voice = load_voice()
        if not self._is_v2_predefined_voice_state(voice):
            raise RuntimeCapabilityError(
                "Pocket ONNX v2 accepts only catalogued predefined voice states; legacy embedding-based "
                "and reference-audio voice states are unsupported."
            )
        voice.validate_compatible(
            bundle_id=self.bundle_id,
            sample_rate=self.sample_rate,
            source_revision=self.source_revision,
        )
        if voice.bundle_id == self.bundle_id and voice.source_revision == self.source_revision:
            return voice
        return PreparedVoice(
            state=voice.state,
            sample_rate=voice.sample_rate,
            source=voice.source,
            bundle_id=self.bundle_id,
            runtime_fingerprint=self.bundle_id,
            metadata=voice.metadata,
            fingerprint=voice.fingerprint,
            source_revision=self.source_revision,
            voice_prompt=voice.voice_prompt,
        )

    def infer_tokens(
        self,
        token_ids: Sequence[int],
        voice: PreparedVoice,
        generation: GenerationConfig,
        *,
        text_length: int | None = None,
    ) -> np.ndarray:
        self._ensure_open()
        if not isinstance(voice, PreparedVoice):
            raise InvalidVoiceError("voice must be a PreparedVoice")
        if not self._is_v2_predefined_voice_state(voice):
            raise InvalidVoiceError(
                "Pocket ONNX v2 accepts only catalogued predefined voice states; legacy embedding-based "
                "and reference-audio voice states are unsupported."
            )
        try:
            voice.validate_compatible(
                bundle_id=self.bundle_id,
                sample_rate=self.sample_rate,
                source_revision=self.source_revision,
            )
        except VoicePromptError as exc:
            raise InvalidVoiceError(str(exc)) from exc
        if not isinstance(generation, GenerationConfig):
            raise InvalidGenerationConfigError("config must be a GenerationConfig")
        if len(token_ids) > self.metadata.max_token_per_chunk:
            raise SynthesisInputTooLongError(
                text_length=text_length,
                token_count=len(token_ids),
                max_tokens=self.metadata.max_token_per_chunk,
                bundle_id=self.bundle_id,
            )
        return self._infer_tokens_unchecked(token_ids, voice, generation)

    def _resolve_frames_after_eos(
        self,
        generation: GenerationConfig,
        *,
        model_text: str | None,
    ) -> tuple[int | None, str]:
        if generation.frames_after_eos is not None:
            return generation.frames_after_eos, "explicit"

        recommended = self.metadata.model_recommended_frames_after_eos
        if recommended is not None:
            return recommended, "bundle"

        if model_text is None:
            return None, "backend"

        if len(model_text.split()) <= 4:
            return 5, "automatic_short"
        return 3, "automatic_default"

    def _resolve_temperature(self, generation: GenerationConfig) -> tuple[float, str]:
        if generation.temperature is not None:
            return generation.temperature, "explicit"
        if self.metadata.default_temperature is not None:
            return self.metadata.default_temperature, "bundle"
        return DEFAULT_TEMPERATURE, "pocketsynth_default"

    def _effective_generation_metadata(
        self,
        generation: GenerationConfig,
        inference: _InferenceOutput,
    ) -> dict[str, object]:
        temperature, temperature_source = self._resolve_temperature(generation)
        return {
            "temperature": temperature,
            "temperature_source": temperature_source,
            "lsd_steps": generation.lsd_steps,
            "max_frames": generation.max_frames,
            "frames_after_eos": inference.frames_after_eos,
            "frames_after_eos_source": inference.frames_after_eos_source,
        }

    def _validated_backend_metadata(self, result: Any) -> dict[str, object]:
        raw_metadata = getattr(result, "metadata", None)
        if raw_metadata is None:
            return {}
        if not isinstance(raw_metadata, Mapping):
            raise ModelInferenceError("backend inference metadata must be a mapping")

        metadata: dict[str, object] = {}
        for key, raw_value in raw_metadata.items():
            value = raw_value.item() if isinstance(raw_value, np.generic) else raw_value
            if not isinstance(key, str) or not (
                value is None
                or isinstance(value, (str, bool, int))
                or (isinstance(value, float) and isfinite(value))
            ):
                raise ModelInferenceError(
                    "backend inference metadata must contain JSON-safe scalar values"
                )
            metadata[key] = value
        return metadata

    def _infer_tokens_detailed(
        self,
        token_ids: Sequence[int],
        voice: PreparedVoice,
        generation: GenerationConfig,
        *,
        model_text: str | None = None,
    ) -> _InferenceOutput:
        self._ensure_open()
        frames_after_eos, frames_source = self._resolve_frames_after_eos(
            generation,
            model_text=model_text,
        )
        try:
            result = self.runtime.infer(
                token_ids,
                voice_state=voice.state,
                temperature=self._resolve_temperature(generation)[0],
                lsd_steps=generation.lsd_steps,
                max_frames=generation.max_frames,
                frames_after_eos=frames_after_eos,
            )
        except Exception as exc:
            if isinstance(exc, (ValueError, ModelInferenceError)):
                raise
            raise ModelInferenceError(f"Pocket ONNX inference failed: {exc}") from exc
        sample_rate = int(getattr(result, "sample_rate", 0))
        if sample_rate != self.sample_rate:
            raise ModelInferenceError(
                f"runtime sample rate {sample_rate} does not match bundle {self.sample_rate}"
            )
        audio = np.asarray(result.audio, dtype=np.float32)
        if audio.ndim != 1 or not np.all(np.isfinite(audio)):
            raise ModelInferenceError("inference audio must be one-dimensional and finite")
        if audio.size == 0:
            raise ModelInferenceError("inference audio must not be empty")
        return _InferenceOutput(
            audio=audio,
            metadata=self._validated_backend_metadata(result),
            frames_after_eos=frames_after_eos,
            frames_after_eos_source=frames_source,
        )

    def _infer_tokens_unchecked(
        self, token_ids: Sequence[int], voice: PreparedVoice, generation: GenerationConfig
    ) -> np.ndarray:
        return self._infer_tokens_detailed(token_ids, voice, generation).audio

    def iter_chunks(
        self,
        segment: SynthesisSegment,
        *,
        voice: PreparedVoice,
        generation: GenerationConfig | None = None,
    ) -> Iterator[RenderedChunk]:
        """Yield model-limit chunks for explicitly chunked convenience rendering."""
        self._ensure_open()
        if not isinstance(segment, SynthesisSegment):
            raise InvalidRequestError("segment must be a SynthesisSegment")
        if not segment.text.strip():
            raise EmptyTextError("segment text must not be empty or whitespace")
        self._validate_language(segment.language)
        if not isinstance(voice, PreparedVoice):
            raise InvalidVoiceError("voice must be a PreparedVoice")
        if not self._is_v2_predefined_voice_state(voice):
            raise InvalidVoiceError(
                "Pocket ONNX v2 accepts only catalogued predefined voice states; legacy embedding-based "
                "and reference-audio voice states are unsupported."
            )
        try:
            voice.validate_compatible(
                bundle_id=self.bundle_id,
                sample_rate=self.sample_rate,
                source_revision=self.source_revision,
            )
        except VoicePromptError as exc:
            raise InvalidVoiceError(str(exc)) from exc
        config = GenerationConfig() if generation is None else generation
        if not isinstance(config, GenerationConfig):
            raise InvalidGenerationConfigError("config must be a GenerationConfig")
        planned_chunks = self.frontend._plan_chunks(segment.text)
        if not planned_chunks:
            raise EmptyTextError("segment text produced no Pocket model chunks")
        for index, chunk in enumerate(planned_chunks):
            inference = self._infer_tokens_detailed(
                chunk.token_ids,
                voice,
                config,
                model_text=chunk.model_text,
            )
            yield RenderedChunk(
                index=index,
                text=chunk.raw_text,
                model_text=chunk.model_text,
                token_ids=chunk.token_ids,
                audio=inference.audio,
                sample_rate=self.sample_rate,
                metadata={
                    "effective_generation": self._effective_generation_metadata(config, inference),
                    "backend_inference": dict(inference.metadata),
                },
            )

    def _validate_request(self, request: SynthesisRequest) -> str:
        self._ensure_open()
        if not isinstance(request, SynthesisRequest):
            raise InvalidRequestError("request must be a SynthesisRequest")
        if not request.text.strip():
            raise EmptyTextError("request text must not be empty or whitespace")
        if request.tokens:
            raise UnsupportedFeatureError(feature="linguistic_tokens")
        if request.pronunciation_overrides:
            raise UnsupportedFeatureError(feature="pronunciation_overrides")
        return self._validate_language(request.language)

    def _encode_request(self, request: SynthesisRequest, language: str) -> _EncodedRequest:
        model_text, token_ids = self.frontend.prepare_and_encode(request.text)
        if not token_ids:
            raise EmptyTextError("request text produced no Pocket tokens")
        measure = RequestMeasure(
            amount=len(token_ids),
            maximum=self.metadata.max_token_per_chunk,
        )
        return _EncodedRequest(
            language=language,
            model_text=model_text,
            token_ids=token_ids,
            measure=measure,
        )

    def measure_request(self, request: SynthesisRequest) -> RequestMeasure:
        """Measure one complete request without voice preparation or inference."""
        language = self._validate_request(request)
        return self._encode_request(request, language).measure

    def synthesize(
        self,
        request: SynthesisRequest,
        *,
        voice: PreparedVoice,
        config: GenerationConfig | None = None,
        voice_level: VoiceLevelConfig | None = None,
    ) -> SynthesisResult:
        """Render one complete request with one encoding and at most one inference."""
        language = self._validate_request(request)
        generation = GenerationConfig() if config is None else config
        if not isinstance(generation, GenerationConfig):
            raise InvalidGenerationConfigError("config must be a GenerationConfig")
        voice_level_config = VoiceLevelConfig() if voice_level is None else voice_level
        if not isinstance(voice_level_config, VoiceLevelConfig):
            raise InvalidGenerationConfigError("voice_level must be a VoiceLevelConfig")
        if not isinstance(voice, PreparedVoice):
            raise InvalidVoiceError("voice must be a PreparedVoice")
        if not self._is_v2_predefined_voice_state(voice):
            raise InvalidVoiceError(
                "Pocket ONNX v2 accepts only catalogued predefined voice states; legacy embedding-based "
                "and reference-audio voice states are unsupported."
            )
        try:
            voice.validate_compatible(
                bundle_id=self.bundle_id,
                sample_rate=self.sample_rate,
                source_revision=self.source_revision,
            )
        except VoicePromptError as exc:
            raise InvalidVoiceError(str(exc)) from exc

        started = time.perf_counter()
        frontend_started = time.perf_counter()
        encoded = self._encode_request(request, language)
        frontend_ms = (time.perf_counter() - frontend_started) * 1000
        token_ids = encoded.token_ids
        if encoded.measure.fits is False:
            assert encoded.measure.maximum is not None
            raise SynthesisInputTooLongError(
                text_length=len(request.text),
                token_count=encoded.measure.amount,
                max_tokens=encoded.measure.maximum,
                bundle_id=self.bundle_id,
            )
        inference_started = time.perf_counter()
        inference = self._infer_tokens_detailed(
            token_ids,
            voice,
            generation,
            model_text=encoded.model_text,
        )
        audio = inference.audio
        inference_ms = (time.perf_counter() - inference_started) * 1000
        voice_identity = voice.identity
        calibration_catalog: Mapping[str, object] = {}
        if voice_level_config.mode == "calibrated" and voice_level_config.gain_db is None:
            raw_metadata = self.metadata.raw or {}
            raw_catalog = raw_metadata.get("voice_level_calibration", {})
            if not isinstance(raw_catalog, Mapping):
                raise UnsupportedBundleError("bundle voice_level_calibration must be an object")
            calibration_catalog = raw_catalog
        audio, voice_level_application = apply_voice_level_calibration(
            audio,
            voice_level_config,
            identity=voice_identity,
            catalog=calibration_catalog,
        )
        total_ms = (time.perf_counter() - started) * 1000
        diagnostics = self.diagnostics
        return SynthesisResult(
            id=request.id,
            audio=audio,
            sample_rate=self.sample_rate,
            text=request.text,
            language=language,
            metadata={
                "bundle_id": self.bundle_id,
                "bundle_revision": self.source_revision,
                "voice_identity": voice_identity,
                "token_count": len(token_ids),
                "generation_config": asdict(generation),
                "effective_generation": self._effective_generation_metadata(generation, inference),
                "backend_inference": dict(inference.metadata),
                "voice_level_config": asdict(voice_level_config),
                "voice_level_application": asdict(voice_level_application),
                "runtime_diagnostics": asdict(diagnostics),
                "timing": asdict(
                    SynthesisTiming(
                        frontend_ms=frontend_ms,
                        inference_ms=inference_ms,
                        total_ms=total_ms,
                    )
                ),
            },
        )

    def synthesize_text(
        self,
        text: str,
        *,
        voice: PreparedVoice | Any,
        id: str = "speech",
        language: str | None = None,
        config: GenerationConfig | None = None,
        voice_level: VoiceLevelConfig | None = None,
    ) -> SynthesisResult:
        """Prepare a voice for one strict, unsplit text request."""
        request = SynthesisRequest(id=id, text=text, language=language)
        if not request.text.strip():
            raise EmptyTextError("request text must not be empty or whitespace")
        self._validate_language(language)
        try:
            prepared_voice = (
                voice if isinstance(voice, PreparedVoice) else self.prepare_voice(voice)
            )
        except VoicePromptError as exc:
            raise InvalidVoiceError(str(exc)) from exc
        return self.synthesize(
            request,
            voice=prepared_voice,
            config=config,
            voice_level=voice_level,
        )

    @property
    def diagnostics(self) -> RuntimeDiagnostics:
        raw = runtime_diagnostics(self.runtime)
        return RuntimeDiagnostics(
            bundle_id=self.bundle_id,
            bundle_path=str(self.paths.root if self.paths is not None else "managed"),
            sample_rate=self.sample_rate,
            precision=self.precision,
            providers_requested=tuple(raw.get("providers_requested", ())),
            providers_active=tuple(raw.get("providers_active", ())),
            sessions=tuple(raw.get("sessions", ())),
            source_revision=self.source_revision,
        )

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self.runtime, "close", None)
        if close is not None:
            close()
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeClosedError("PocketRuntime is closed")

    def __enter__(self) -> PocketRuntime:  # noqa: UP037
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
