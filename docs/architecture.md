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
5. **Voicefolio** owns managed reference-prompt catalog snapshots, metadata lookup, and source provenance. PocketSynth does not use Voicefolio audio for Pocket ONNX v2 synthesis.
6. **Application composition** owns explicit silence, clips, timeline position, markers, output policy, external audio, and final mastering.
   PocketSynth has no runtime dependency on document-planning or audio-composition layers. Those may be used by callers around either API surface.

## Strict request and convenience rendering

`PocketRuntime.synthesize(request, voice=..., config=...)` accepts a `SynthesisRequest` and a native predefined voice state. It validates supported fields and compatibility before encoding the original complete text once. If the resulting token count exceeds the bundle's model capacity, it raises `SynthesisInputTooLongError`; otherwise it performs one inference and returns one `SynthesisResult`. The result has no public chunk collection. `synthesize_text()` is a strict plain-text wrapper that prepares a supplied predefined voice name.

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

The root package exports `RequestMeasure`, `REQUEST_API_VERSION`, `RequestApiContract`, and `request_api_contract()`. Contract version 2 declares request/result/runtime types, caller-owned text boundaries, and explicit capability flags. Pocket ONNX v2 supports native predefined voices only. Reference WAVs, managed reference prompts, legacy embedding states, streaming, and cancellation are unsupported. Building the descriptor does not inspect files or caches, install a bundle, open a runtime, or prepare a voice.

## Runtime and bundle lifecycle

`PocketRuntime.load(directory)` opens a concrete local bundle without network access. `PocketRuntime.from_pretrained(bundle)` resolves and opens a managed bundle through OnnxVoice. Both expose bundle metadata, language, sample rate, predefined voices, voice preparation, token inference, diagnostics, and idempotent close/context-manager lifecycle.

An explicit request language is a compatibility assertion against the active bundle. `None` accepts the bundle-declared language. PocketSynth does not select or switch bundles.

## Voice conditioning

`PreparedVoice` is reusable native conditioning state for a compatible schema-v2 bundle and source revision. PocketSynth rejects local reference audio, Voicefolio prompts, and legacy embedding-based states before inference. OnnxVoice initializes fresh Mimi decoder state for each inference and preserves native predefined voice-state compatibility. PocketSynth does not assume that `PreparedVoice.state` is copied; a boundary regression exercises `PocketAdapter.infer` and checks that repeated calls do not mutate source states.

### Metadata-only discovery and pinned managed voices

`list_voice_prompts()` and `inspect_voice_prompt(ref)` remain standalone public APIs returning `VoicePromptInfo` metadata from Voicefolio. They use the package-versioned catalog and optional custom catalogs, do not fetch WAVs or open a runtime, and remain metadata-only. Passing a prompt reference or record to Pocket ONNX v2 synthesis is rejected.

`discover_bundles()` returns `DiscoveredBundle` and `DiscoveredVoice` records without installing or opening a bundle. Bundle discovery advertises only the verified `int8` profile and does not infer precision claims from graph artifacts. `runtime_identity(bundle=None)` reports package and bundle revisions without opening a model. OnnxVoice exposes no separate catalog revision, so PocketSynth returns `catalog_revision=None`. Supported dependencies are `voicefolio>=0.1.1,<0.2` and `onnxvoice>=0.2.19,<0.3`.

`runtime_identity(bundle=None)` reports PocketSynth's engine version, installed OnnxVoice runtime revision, request API version, optional catalog revision, and selected bundle revision without opening a model. OnnxVoice exposes no separate catalog revision, so PocketSynth returns `catalog_revision=None`. Supported dependencies are `voicefolio>=0.1.1,<0.2` and `onnxvoice>=0.2.19,<0.3`.

A prepared native voice is reusable on a compatible schema-v2 bundle and source revision. Voice-level configuration can leave audio unchanged, apply a verified catalog calibration, or explicitly override gain. Missing calibration is reported in metadata; PocketSynth does not invent measurements or measure loudness per request.

## Generation and results

`GenerationConfig` contains Pocket inference controls: temperature, LSD steps, maximum frames, and frames after EOS. Text-aware synthesis resolves the tail by explicit override (including `0`), bundle recommendation, then automatic fallback: 5 frames for prepared text of at most four words, or 3 frames for longer text. `synthesize()`, `synthesize_text()`, and `iter_chunks()` apply this policy, with chunked rendering resolving each chunk independently. Raw `infer_tokens()` has no original text and therefore uses an explicit value or bundle recommendation, otherwise passing `None` rather than guessing from token IDs.

`SynthesisResult` contains finite mono float32 audio at the bundle's native sample rate, request ID and text, resolved language, empty word timings when the engine has none, and structured bundle, voice, token, requested/effective generation, backend inference, calibration, diagnostics, and timing metadata. `generation_config` preserves caller-requested settings; `effective_generation` records the settings actually sent to OnnxVoice and `frames_after_eos_source` (`explicit`, `bundle`, `automatic_short`, `automatic_default`, or `backend`); `backend_inference` contains validated JSON-safe scalar metadata when available and excludes recurrent model state. WAV conversion clamps samples when writing PCM16. Output mastering remains caller-owned.
