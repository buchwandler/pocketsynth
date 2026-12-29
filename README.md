[![PyPI - Version](https://img.shields.io/pypi/v/pocketsynth)](https://pypi.org/project/pocketsynth/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/pocketsynth)
![PyPI - Downloads](https://img.shields.io/pypi/dm/pocketsynth)
[![codecov](https://codecov.io/gh/buchwandler/pocketsynth/graph/badge.svg?token=ticsUMNuF8)](https://codecov.io/gh/buchwandler/pocketsynth)

# PocketSynth

PocketSynth is a Python synthesis engine for verified Pocket TTS ONNX v2 bundles. It owns Pocket-specific text normalization, SentencePiece tokenization, model-limit chunking, native predefined-voice preparation, and generation controls while delegating bundle assets and runtime execution to OnnxVoice. Voicefolio prompt catalogs remain available for metadata inspection only. Pocket ONNX v2 has no Mimi encoder, so reference-audio cloning is unsupported.

Document parsing, SSMD, written-to-spoken semantic preparation, logical voice binding, semantic pauses, markers, timeline composition, and final mastering are intentionally outside PocketSynth.

## Install

Install PocketSynth with the OnnxVoice CPU runtime. Voicefolio core is included for reference-prompt metadata inspection:

```bash
python -m pip install 'pocketsynth[cpu]'
```

The `gpu` extra selects OnnxVoice's GPU runtime. `playback` adds `sounddevice` for `RenderedSegment.play()`.

Voicefolio owns the managed reference-prompt catalog snapshot, metadata lookup, cache, offline behavior, and provenance. PocketSynth does not use Voicefolio WAVs for Pocket ONNX v2 synthesis. OnnxVoice remains responsible for Pocket model bundles and runtime execution. Supported dependencies are `voicefolio>=0.1.1,<0.2` and `onnxvoice>=0.2.19,<0.3`.

## Direct engine use

Use `PocketRuntime` for a reusable local or managed bundle session. Prepare a native predefined voice once and reuse it across independent requests:

```python
from pocketsynth import PocketRuntime, SynthesisRequest

with PocketRuntime.from_pretrained("english_2026-10") as runtime:
    request = SynthesisRequest(
        id="line-001",
        text="Hello from Pocket.",
        language="en",
    )
    measure = runtime.measure_request(request)
    print(measure.amount, measure.maximum, measure.fits)
    voice = runtime.prepare_voice("alba")
    result = runtime.synthesize(request, voice=voice)
    result.save_wav("example-artifacts/hello.wav")
```

`PocketRuntime.synthesize()` is strict and atomic. It encodes the complete request once, then either performs one inference or raises `SynthesisInputTooLongError`. It never splits text. `config=` accepts a validated `GenerationConfig`; `synthesize_text()` is a strict plain-text wrapper that prepares a bundle-declared native predefined voice.

`runtime.measure_request(request)` validates and encodes the complete request without preparing a voice, fetching assets, inferring, or splitting text. It returns a public `RequestMeasure` with `amount`, `maximum`, `unit` (`"tokens"`), and `fits`; an oversized measurement reports `fits=False`, while `synthesize()` still raises `SynthesisInputTooLongError` before inference.

`request_api_contract()` returns the versioned public capability declaration (`REQUEST_API_VERSION == 2`). Pocket ONNX v2 supports native predefined voices only. Reference WAVs, managed reference prompts, and legacy embedding-based voice states are explicitly unsupported. Creating the descriptor does not inspect assets or open a runtime. Import the typed public asset/runtime errors from `pocketsynth` for explicit failure handling.

`PocketRuntime.load(directory)` opens a local v2 bundle without catalog access or network activity. `PocketRuntime.from_pretrained(bundle)` resolves and opens a managed bundle through OnnxVoice.

Document-friendly splitting is available only from the explicit convenience module:

```python
from pocketsynth.convenience import synthesize_to_wav

synthesize_to_wav(
    "Hello from Pocket.",
    "example-artifacts/hello-convenience.wav",
    bundle="english_2026-10",
    voice="alba",
    sentence_split="phrasplit",  # opt in to sentence segmentation
)
```

`pocketsynth.convenience.synthesize_with_runtime()` and `pocketsynth.convenience.synthesize()` return a `RenderedSegment`. `pocketsynth.convenience.synthesize_to_wav()` returns the destination `Path` after atomically writing the WAV. Convenience rendering may split at Pocket model limits. Sentence splitting defaults to `"none"`; pass `sentence_split="phrasplit"` to opt in. Convenience functions are not aliases for the strict runtime API and are not imported by `pocketsynth`.

## Text and model chunks

Input text must already be speakable. PocketSynth does not parse documents, expand numbers or dates, or apply pronunciation directives. Strict synthesis neither segments sentences nor subdivides at the model token limit. Oversized requests fail with `SynthesisInputTooLongError`.

Model-facing prompt settings are read from verified schema-v2 bundle metadata. PocketSynth does not infer v1 per-model settings or backfill omitted values from legacy configuration files. Explicit `false` remains distinct from omission, and replacement maps are validated and exposed as immutable mappings.

The explicit convenience layer can split text to fit model limits. Its optional Phrasplit mode segments sentences first, then Pocket model-limit chunks are rendered and joined in order. `PocketRuntime.iter_chunks()` exposes model-limit chunks for applications that explicitly want chunked rendering; it does not perform sentence segmentation.

`RenderedChunk.text` preserves the raw chunk text, while `model_text` is the exact prepared prompt, including configured replacements, punctuation/capitalization, and short-input padding. `token_ids` is the accepted sequence sent directly to inference. Strict `SynthesisResult.text` remains the caller's text.

```python
from pocketsynth.convenience import synthesize_with_runtime
from pocketsynth import PocketRuntime

with PocketRuntime.from_pretrained("english_2026-10") as runtime:
    long_text = "Dr. Smith arrived early. Then he started the presentation."
    result = synthesize_with_runtime(runtime, long_text, voice="alba", sentence_split="phrasplit")
```

An explicit request language is a compatibility assertion against the active bundle. `None` uses the bundle language. PocketSynth does not switch bundles or route languages automatically.

## EOS tail policy and result metadata

Text-aware synthesis resolves `frames_after_eos` in this order: an explicit `GenerationConfig` value (including `0`), the bundle's fixed recommendation, then an automatic fallback. The fallback is 5 frames for prepared text with at most four words and 3 frames for longer text. `synthesize()`, `synthesize_text()`, and `iter_chunks()` apply this policy; chunked rendering resolves it independently for each model-text chunk.

Raw `infer_tokens()` receives token IDs without their original text, so it does not guess word boundaries: it uses an explicit value or bundle recommendation and otherwise passes `None` to OnnxVoice. `SynthesisResult.metadata["generation_config"]` records the requested configuration; `effective_generation` records the actual settings and `frames_after_eos_source` (`explicit`, `bundle`, `automatic_short`, `automatic_default`, or `backend`); `backend_inference` preserves validated scalar backend metadata when available. Recurrent model state is not exposed.

## Voices

Pocket ONNX v2 supports bundle-declared native predefined voice states only. `prepare_voice()` accepts a declared name or a `PreparedVoice` created from a schema-v2 native voice state. Local PCM WAV paths, `Path` objects, in-memory `(audio, sample_rate)` tuples, Voicefolio prompt references, and legacy voice states without the v2 marker raise `RuntimeCapabilityError`. Pocket v2 has no Mimi encoder and cannot turn reference audio into conditioning.

Prepared native voices can be reused on a compatible bundle and source revision. Voice-state assets are separate from model bundles and may require accepting upstream access terms and authenticating with Hugging Face. OnnxVoice resolves and verifies these voice states.

`list_voice_prompts()` and `inspect_voice_prompt()` remain metadata-only Voicefolio APIs. They do not download WAVs, install a bundle, or open a runtime. Their records are useful for catalog inspection, but passing them to `prepare_voice()` is rejected for Pocket ONNX v2. `pocketsynth voices list --dataset alba-mackenna` lists prompt metadata without implying synthesis support.

`discover_bundles()` returns PocketSynth-owned `DiscoveredBundle` and `DiscoveredVoice` records without installing or opening a bundle. `runtime_identity(bundle)` reports `engine_version`, `runtime_revision`, `request_api_version`, `catalog_revision`, and `bundle_revision` without opening a model. OnnxVoice does not expose a separate catalog revision, so `catalog_revision` is `None`.


`normalize_pocket_voice_ref(ref)` migrates bundle-qualified saved voice IDs, including `pocket:english_2026-04/<name>` to `pocket:english_2026-10/<name>`, and is idempotent. `PocketRuntime.prepare_voice()` accepts the old or canonical form only when it resolves to the active bundle, then loads the current catalogued state. It never reuses April state bytes. PocketSynth has no persisted settings store, so a consuming application should persist the normalized ID after target preparation succeeds.
For Pocket v2, `DiscoveredBundle.predefined_voices` keeps the native names and adds provider-qualified Kokoro IDs such as `kokoro:af_heart`. `DiscoveredVoice.provider` identifies `native-pocket` or `kokoro`; Kokoro records also expose their pinned source repository and revision. Discovery is catalog-only and does not claim that a voice state is installed. `prepare_voice()` resolves and verifies the state on demand, and offline cache misses remain errors.
To inspect supported bundle and voice inputs:

```bash
pocketsynth check --bundle english_2026-10 --voice alba
pocketsynth check --bundle-dir ./onnx/english_2026-10 --voice alba
```

## CLI

Managed bundle:

```bash
pocketsynth synthesize \
  --bundle english_2026-10 \
  --voice alba \
  --output example-artifacts/hello.wav \
  "Hello from Pocket."
```

Local bundle:

```bash
pocketsynth synthesize \
  --bundle-dir ./onnx/english_2026-10 \
  --voice alba \
  --output example-artifacts/hello-local.wav \
  "Hello from Pocket."
```

Reference-audio inputs are rejected rather than silently substituted. For example, `pocketsynth check --voice reference.wav` reports that reference-audio cloning is unsupported. Voicefolio catalog browsing remains available through `pocketsynth voices list`; it does not enable reference synthesis.

The `synthesize` CLI is a convenience renderer. Sentence splitting defaults to `none`, which still permits Pocket model-limit chunking. Pass `--sentence-split phrasplit` to opt into Phrasplit's lightweight regex sentence segmentation. Other inference controls include `--temperature`, `--lsd-steps`, `--max-frames`, and `--frames-after-eos`. Asset controls include `--cache-dir`, `--offline`, `--refresh-catalog`, and `--force-download` for managed bundles.

## Orchestrated use

An application that renders documents resolves document meaning and concrete engine inputs before calling PocketSynth:

```text
source document / SSMD
    -> application orchestration and document planning
    -> prepared speakable text + concrete bundle + PreparedVoice
    -> PocketRuntime
    -> SynthesisResult
    -> application composition and output policy
```

PocketSynth does not import or require the neighboring document-planning or audio-composition packages. Callers own semantic pauses, markers, logical voice roles, external audio, timeline placement, and final mastering.

## Breaking boundary change

PocketSynth's engine API is strict and atomic: `PocketRuntime.synthesize()` accepts one `SynthesisRequest` and never splits it. `synthesize_text()` is the strict plain-text wrapper. Document and model-limit splitting lives in the explicit `pocketsynth.convenience` module and the CLI. Convenience imports are not loaded by importing `pocketsynth`.

The strict API returns finite mono float32 audio with request and runtime metadata, but no chunk collection. Applications that deliberately need model-limit chunks can use `PocketRuntime.iter_chunks()` or the explicit convenience layer. Document pauses, markers, role routing, and final timelines remain application responsibilities.

### Migration from 0.1

| 0.1 API or responsibility                                     | 0.2 replacement                                                                                                                                                       |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PocketPipeline` and `set_default_voice()`                    | Open with `PocketRuntime.load()` or `from_pretrained()`, prepare a voice, and pass it to each synthesis call                                                          |
| UtterPlan, document parsing, and semantic preparation         | Prepare speakable text in the application before calling PocketSynth                                                                                                  |
| Implicit sentence/document splitting                          | Use `pocketsynth.convenience.synthesize_with_runtime()` or convenience `synthesize()` with `sentence_split="phrasplit"`; use `"none"` to bypass sentence segmentation |
| Pipeline document-unit streaming                              | Use `PocketRuntime.iter_chunks()` only for explicit model-limit chunks; application code owns semantic units                                                          |
| `AudioResult`, AudioJob, and AudioCompose timelines           | Use strict `SynthesisResult` or convenience `RenderedSegment`; compose timelines in the application                                                                   |
| Package-root `synthesize()` and `synthesize_to_wav()` imports | Import these functions from `pocketsynth.convenience`                                                                                                                 |
| `normalize_audio` and `volume` request controls               | Use static `VoiceLevelConfig` calibration where appropriate, or perform mastering in the application                                                                  |

## Examples and checks

See [`examples/README.md`](examples/README.md). The runner does not start managed downloads unless requested:

```bash
python examples/run_all.py --list
python examples/run_all.py --local-only
python examples/run_all.py --include-network
python examples/run_all.py --include-network --offline
```

`examples/kyutai_voice.py` and `examples/clone_all_kyutai_voices.py` inspect Voicefolio metadata only. They do not download reference audio or synthesize it. Set `POCKETSYNTH_EXAMPLE_VOICE` only to a bundle-declared native predefined voice, and set `POCKETSYNTH_EXAMPLE_BUNDLE_DIR` for local bundle examples.

Run project checks with:

```bash
python -m pytest
python -m ruff check pocketsynth tests examples
python -m mypy --config-file pyproject.toml pocketsynth
python -m compileall -q pocketsynth tests examples
```

Real model tests are environment-gated and use native predefined voice states. Set `POCKETSYNTH_TEST_BUNDLE` or `POCKETSYNTH_TEST_BUNDLE_DIR` to select the verified v2 bundle. Reference-WAV synthesis tests are not part of the v2 runtime acceptance path.
