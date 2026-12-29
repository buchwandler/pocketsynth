# PocketSynth examples

These examples demonstrate PocketSynth with the verified Pocket ONNX v2 bundle format. Synthesis uses bundle-declared native predefined voices, currently the verified `int8` profile. The examples do not parse documents or create plans.

## Prerequisites

Install the Pocket-capable runtime:

```bash
python -m pip install -e '.[cpu]'
```

Managed examples use `english_2026-10` and the predefined voice `alba` by default. Override `POCKETSYNTH_EXAMPLE_VOICE` only with a native voice declared by the selected bundle. Reference WAVs, `(audio, sample_rate)` tuples, Voicefolio prompts, and legacy embedding states are not supported for Pocket ONNX v2 synthesis.

Local examples also need a bundle directory:

```bash
export POCKETSYNTH_EXAMPLE_BUNDLE_DIR=/path/to/onnx/english_2026-10
```

Unless an explicit output path or `POCKETSYNTH_EXAMPLE_OUTPUT_DIR` is supplied, examples write WAV files under `example-artifacts/`.

## Native predefined voice

```bash
python examples/predefined_voice.py
python examples/quickstart.py
```

The bundle's `predefined_voice_names` declares compatibility. Voice-state assets are separate, may require accepted upstream access terms and authentication, and are resolved and cached by OnnxVoice. Set `POCKETSYNTH_EXAMPLE_OFFLINE=1` to use cached assets only.

## Reference prompt metadata

Voicefolio prompt metadata remains available for inspection, but Pocket ONNX v2 cannot synthesize these reference prompts. These examples do not download prompt WAVs or open a synthesis runtime:

```bash
python examples/kyutai_voice.py --offline
python examples/clone_all_kyutai_voices.py --dataset alba-mackenna --offline
pocketsynth voices list --dataset alba-mackenna
```

## Long text and token limits

`long_text.py` demonstrates opt-in Phrasplit sentence boundaries and `sentence_split="none"`. Sentence splitting defaults to `none`, which still applies Pocket model-limit chunking.

```bash
python examples/long_text.py
python examples/token_shape_matrix.py --measure-only
```

The token-shape diagnostic measures candidate text with the active Pocket tokenizer. It is not part of the lightweight example runner.

## Local bundle

```bash
python examples/local_bundle.py \
  --bundle-dir /path/to/onnx/english_2026-10 \
  --voice alba
```

## Reusing a prepared voice

`basic.py` and `basic_local.py` prepare a native voice once and reuse it for synthesis on the same compatible runtime:

```bash
python examples/basic.py
python examples/basic_local.py
```

## Run supported synthesis examples

The runner avoids managed downloads by default. `--include-network` enables managed bundle downloads. Local examples require `POCKETSYNTH_EXAMPLE_BUNDLE_DIR`.

```bash
python examples/run_all.py --list
python examples/run_all.py --local-only
python examples/run_all.py --include-network
python examples/run_all.py --include-network --offline
```

The runner verifies generated WAV files are mono, 16-bit PCM, and contain non-silent audio.
