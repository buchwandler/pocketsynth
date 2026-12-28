# Architecture

PocketSynth is an engine for Pocket TTS ONNX bundles. Its strict runtime API renders one complete `SynthesisRequest` with one encode, one capacity decision, and at most one inference. It does not segment or split a strict request. Explicit document and model-limit convenience splitting is available from `pocketsynth.convenience` and the CLI, outside the strict package import surface.

```text
source document / SSMD
        |
        v
application orchestration and document preparation
        |
        | one prepared SynthesisRequest + PreparedVoice
        v
+-----------------------------------------------+
|                  PocketSynth                  |
|                                               |
| strict request validation                    |
| Pocket text normalization and encoding       |
| one model-capacity check                     |
| voice preparation and calibration metadata   |
| OnnxVoice Pocket inference                   |
| finite mono float32 SynthesisResult          |
+----------------------+------------------------+
                       |
                       v
                caller / application
                       |
                       v
              application composition

Explicit convenience path:
  sentence splitting (opt-in) -> model-limit chunks -> joined RenderedSegment
```

## Ownership

1. **Application orchestration and document planning** own source parsing, SSMD, written-to-spoken preparation, semantic units, language routing, logical voice roles, directives, pauses, and marker resolution.
2. **PocketSynth strict runtime** owns bundle/runtime lifecycle, request validation, Pocket-specific model text normalization, SentencePiece encoding, one-request capacity validation, concrete voice preparation, generation controls, static voice-level calibration, waveform validation, diagnostics, and `SynthesisResult` construction.
3. **PocketSynth convenience module and CLI** may segment sentences and divide text at model limits, then join the rendered chunks into a `RenderedSegment`. Sentence splitting defaults to `none`; Phrasplit is opt-in. These modules are not imported by `pocketsynth` or `pocketsynth.runtime`.
4. **OnnxVoice** owns Pocket ONNX bundle catalogs and bundle assets, installation/cache integrity, provider selection, ONNX sessions and graph contracts, predefined voice-state resolution, inference, decoding, native sample rates, and model runtime diagnostics.
5. **Voicefolio** owns managed reference-voice catalog snapshots, metadata lookup, WAV fetching, cache integrity, offline behavior, and source provenance. PocketSynth uses a verified local WAV from Voicefolio.
6. **Application composition** owns explicit silence, clips, timeline position, markers, output policy, external audio, and final mastering.
   PocketSynth has no runtime dependency on document-planning or audio-composition layers. Those may be used by callers around either API surface.

## Strict request and convenience rendering

`PocketRuntime.synthesize(request, voice=..., config=...)` accepts a `SynthesisRequest` and a prepared voice. It validates supported fields and compatibility before encoding the original complete text once. If the resulting token count exceeds the bundle's model capacity, it raises `SynthesisInputTooLongError`; otherwise it performs one inference and returns one `SynthesisResult`. The result has no public chunk collection. `synthesize_text()` is a strict plain-text wrapper that can prepare a supplied voice source.

```text
PocketRuntime.synthesize(SynthesisRequest(...))
    -> validate request, language, config, and voice
    -> PocketFrontend.encode(complete request text) exactly once
    -> compare token count with bundle capacity
    -> one OnnxVoice inference, or typed capacity error
    -> apply configured static voice level
    -> finite mono float32 SynthesisResult

pocketsynth.convenience.synthesize_with_runtime(...)
    -> optional sentence segmentation (Phrasplit is opt-in)
    -> PocketRuntime.iter_chunks() for model-limit subdivision
    -> ordered waveform joining
    -> RenderedSegment
```

`PocketRuntime.iter_chunks()` is an explicit chunked-rendering operation. It divides only at Pocket model limits and does not perform sentence segmentation. The convenience module owns calls to `split_text_for_synthesis`; strict runtime modules do not import it. Convenience functions return `RenderedSegment` and must not be mistaken for atomic synthesis.

Each private chunk plan carries raw chunk text, prepared model text, and the accepted SentencePiece IDs. `RenderedChunk.text` remains the raw chunk content, `RenderedChunk.model_text` exposes the prompt after model-facing preparation, and the same accepted IDs are passed to inference without a second tokenization. Strict `SynthesisResult.text` remains the original request text.

## Request measurement and public API contract

`PocketRuntime.measure_request(request)` accepts the same caller-shaped `SynthesisRequest` as strict synthesis, applies the same request/text/language/unsupported-feature validation, and encodes the complete text once. It returns `RequestMeasure(amount, maximum, unit="tokens", fits=...)`; an oversized request has `fits=False` without raising a capacity exception. Synthesis consumes the same private encoded-request helper and raises `SynthesisInputTooLongError` before inference when that measurement does not fit. Measurement does not prepare voices, download assets, perform inference, or call either model or sentence splitters.

The root package exports `RequestMeasure`, `REQUEST_API_VERSION`, `RequestApiContract`, and `request_api_contract()`. Contract version 1 declares the request/result/runtime types and public method names, caller-owned text boundaries, and explicit capability flags. Building the descriptor does not inspect files or caches, install a bundle, open a runtime, or prepare a voice. Pocket supports named, reference, and managed reference voices and voice-level configuration; it does not support linguistic tokens, pronunciation overrides, whole-request phonemes, or word timings. Typed public asset/catalog/session/runtime errors are also exported from the package root.

## Runtime and bundle lifecycle

`PocketRuntime.load(directory)` opens a concrete local bundle without network access. `PocketRuntime.from_pretrained(bundle)` resolves and opens a managed bundle through OnnxVoice. Both expose bundle metadata, language, sample rate, predefined voices, voice preparation, token inference, diagnostics, and idempotent close/context-manager lifecycle.

An explicit request language is a compatibility assertion against the active bundle. `None` accepts the bundle-declared language. PocketSynth does not select or switch bundles.

## Voice conditioning

`PreparedVoice` is reusable conditioning state for a compatible bundle and source revision. Reference WAV data is validated as uncompressed PCM, downmixed to mono when multichannel, resampled to the bundle rate, and passed to OnnxVoice for Pocket conditioning; managed reference WAVs are resolved and verified by Voicefolio. Its stable identity is based on normalized accepted audio and sample rate. A predefined voice identity includes bundle ID, voice name, and source revision when available.
Voice-state isolation belongs to the backend boundary. OnnxVoice initializes fresh Mimi decoder state for each inference, initializes fresh Flow-LM state for embedding voices, and copies Flow-LM state arrays for reusable recurrent voice states. PocketSynth does not assume that `PreparedVoice.state` is copied; a boundary regression exercises `PocketAdapter.infer` with mocked graph sessions and checks that repeated or cross-voice calls do not mutate the source states.

### Metadata-only discovery and pinned managed voices

`list_voice_prompts()` and `inspect_voice_prompt(ref)` are standalone public APIs returning PocketSynth-owned `VoicePromptInfo` records populated from Voicefolio `VoiceEntry` metadata. They use the package-versioned Voicefolio catalog snapshot plus optional custom Voicefolio catalogs, accept `catalog_path`, and do not require a `PocketRuntime`, install a bundle, open an ONNX session, fetch WAVs, or perform network catalog refresh. `refresh` remains source-compatible but is a no-op for voice catalogs; custom catalogs must use `kind="voicefolio-catalog"` (legacy Pocket catalogs can be migrated with `voicefolio migrate-pocket OLD.json --output NEW.json`). Listing supports dataset/variant/license filters; progress events are emitted for fetch/cache work, not local catalog reads. `discover_bundles()` returns `DiscoveredBundle` and `DiscoveredVoice` records, accepts language and cache/catalog/offline/refresh/progress options, and does not install or open a bundle. `BundleAssetManager` remains available for advanced bundle installation and resolution; the DTO discovery functions are the stable metadata boundary.

`VoicePromptInfo.sha256` and `source_revision` identify the catalog prompt artifact. `PocketRuntime.prepare_voice(ref)` keeps the convenient current-catalog behavior. `PocketRuntime.prepare_voice(info)` re-reads the current Voicefolio catalog entry and compares its SHA-256 and source revision before fetching audio. A changed reference raises `VoicePromptChangedError` instead of silently preparing a newer prompt. Voicefolio verifies the downloaded/cached WAV and applies offline behavior; PocketSynth keeps the WAV-to-conditioning preparation path unchanged.

A managed `PreparedVoice` exposes its typed `voice_prompt`; its `source_revision` and `bundle_revision` refer to the active Pocket bundle, not the prompt. Its `identity` has kind `managed_reference`, with `source_sha256` for the catalog WAV and `prepared_sha256` for the normalized float32 audio fingerprint after decoding, downmixing, resampling, and normalization. These hashes are deliberately distinct. Local reference and predefined voice identities keep their existing semantics.

`runtime_identity(bundle=None)` reports PocketSynth's `engine_version`, the installed OnnxVoice `runtime_revision`, `request_api_version`, an optional `catalog_revision`, and the selected `bundle_revision`. It reads package metadata only, is deterministic, excludes cache/absolute paths and process-specific values, and does not open a model. OnnxVoice exposes bundle revisions but no separate catalog revision, so PocketSynth returns `catalog_revision=None` rather than inventing one. Supported dependencies are `voicefolio>=0.1.1,<0.2` and `onnxvoice>=0.2.4,<0.3`.

The basic workflow prepares the current catalog entry; the pinned workflow inspects metadata before opening a runtime and then passes that record to `prepare_voice()`. Prompt inspection and fetching are separate stages.
Voice-level configuration can leave audio unchanged, apply a catalog calibration, or explicitly override gain. Missing calibration is reported in metadata; PocketSynth does not invent measurements or measure loudness per request.

## Generation and results

`GenerationConfig` contains Pocket inference controls: temperature, LSD steps, maximum frames, and frames after EOS. Text-aware synthesis resolves the tail by explicit override (including `0`), bundle recommendation, then automatic fallback: 5 frames for prepared text of at most four words, or 3 frames for longer text. `synthesize()`, `synthesize_text()`, and `iter_chunks()` apply this policy, with chunked rendering resolving each chunk independently. Raw `infer_tokens()` has no original text and therefore uses an explicit value or bundle recommendation, otherwise passing `None` rather than guessing from token IDs.

`SynthesisResult` contains finite mono float32 audio at the bundle's native sample rate, request ID and text, resolved language, empty word timings when the engine has none, and structured bundle, voice, token, requested/effective generation, backend inference, calibration, diagnostics, and timing metadata. `generation_config` preserves caller-requested settings; `effective_generation` records the settings actually sent to OnnxVoice and `frames_after_eos_source` (`explicit`, `bundle`, `automatic_short`, `automatic_default`, or `backend`); `backend_inference` contains validated JSON-safe scalar metadata when available and excludes recurrent model state. WAV conversion clamps samples when writing PCM16. Output mastering remains caller-owned.
