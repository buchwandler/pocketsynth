import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from onnxvoice.systems.pocket import PocketAdapter, PocketVoiceState

from pocketsynth._onnxvoice import (
    ResolvedPocketBundle,
    _call,
    normalize_pocket_ref,
    normalize_pocket_voice_ref,
    normalize_provider_request,
    open_installed_bundle,
)
from pocketsynth.config import GenerationConfig
from pocketsynth.errors import (
    AssetAccessError,
    AssetCacheError,
    AssetDownloadError,
    BundleNotFoundError,
    ModelInferenceError,
    OfflineAssetError,
    OptionalDependencyError,
    UnsupportedBundleError,
)
from pocketsynth.runtime import PocketRuntime
from pocketsynth.voice import PreparedVoice
from tests.fakes import FakeBundleMetadata


def test_normalize_pocket_ref():
    assert normalize_pocket_ref("english_2026-04") == "pocket:english_2026-10"
    assert normalize_pocket_ref("pocket:english_2026-10") == "pocket:english_2026-10"
    assert normalize_pocket_ref("pocket:german") == "pocket:german"
    assert normalize_pocket_ref("french_24l") == "pocket:french"
    with pytest.raises(BundleNotFoundError):
        normalize_pocket_ref("piper:en_US-lessac-medium")


@pytest.mark.parametrize(
    "voice_id",
    ("alba", "azelma", "cosette", "eponine", "fantine", "javert", "jean", "marius"),
)
def test_normalize_april_native_voice_refs(voice_id: str) -> None:
    old_ref = f"pocket:english_2026-04/{voice_id}"
    new_ref = f"pocket:english_2026-10/{voice_id}"
    assert normalize_pocket_voice_ref(old_ref) == new_ref
    assert normalize_pocket_voice_ref(new_ref) == new_ref


def test_provider_default_is_cpu():
    providers, options = normalize_provider_request(None, None)
    assert providers == "CPUExecutionProvider"
    assert options is None


def test_open_installed_bundle_passes_cache_and_offline_to_onnxvoice(tmp_path: Path) -> None:
    module = MagicMock()
    manager = module.OnnxVoice.return_value
    resolved = MagicMock()
    cache_dir = tmp_path / "onnxvoice-cache"

    with patch("pocketsynth._onnxvoice._onnxvoice", return_value=module):
        open_installed_bundle(
            resolved,
            providers="CPUExecutionProvider",
            cache_dir=cache_dir,
            offline=True,
        )

    module.OnnxVoice.assert_called_once_with(cache_dir=cache_dir, offline=True)
    manager.open.assert_called_once_with(
        resolved.installation,
        providers="CPUExecutionProvider",
        provider_options=None,
        session_options=None,
    )


def test_flow_voice_state_is_isolated_across_backend_inference_calls() -> None:

    adapter = PocketAdapter.__new__(PocketAdapter)
    adapter._bundle_metadata = {
        "sample_rate": 24_000,
        "latent_dim": 1,
        "conditioning_dim": 1,
        "max_frames": 2,
    }
    adapter._validated = True
    adapter._flow_specs = ()
    adapter._mimi_specs = ()

    seen_states: list[dict[str, np.ndarray]] = []
    starting_values: list[float] = []

    def generate(_main, _flow, flow_state, **_kwargs):
        seen_states.append(flow_state)
        starting_values.append(float(flow_state["carry"][0]))
        flow_state["carry"][0] += 100.0
        return SimpleNamespace(
            latents=np.zeros((1, 2, 1), dtype=np.float32),
            eos_observed=False,
            eos_step=None,
            frames_generated=2,
            frames_after_eos=None,
            min_frames_before_eos=0,
        )

    state_a_array = np.array([1.0], dtype=np.float32)
    state_b_array = np.array([8.0], dtype=np.float32)
    state_a = PocketVoiceState(flow_state={"carry": state_a_array}, sample_rate=24_000)
    state_b = PocketVoiceState(flow_state={"carry": state_b_array}, sample_rate=24_000)
    voice_a = PreparedVoice(
        state=state_a,
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )
    voice_b = PreparedVoice(
        state=state_b,
        sample_rate=24_000,
        bundle_id="parity-test",
        metadata={"kind": "predefined", "bundle_schema_version": 2},
    )

    with (
        patch("pocketsynth.runtime.PocketFrontend"),
        patch("onnxvoice.systems.pocket.initialize_state", return_value={}),
        patch.object(adapter, "_get_session", return_value=object()),
        patch.object(adapter, "_encode_text", return_value=np.zeros((1, 1, 1))),
        patch.object(adapter, "_condition_embeddings"),
        patch.object(adapter, "_generate_latents", side_effect=generate),
        patch.object(
            adapter,
            "_decode_latents",
            return_value=np.asarray([0.1, 0.2], dtype=np.float32),
        ),
    ):
        runtime = PocketRuntime(
            paths=None,
            metadata=FakeBundleMetadata(bundle_name="parity-test"),
            tokenizer_path=Path("unused"),
            runtime=adapter,
            bundle_id="parity-test",
            precision="int8",
        )
        runtime.infer_tokens((1, 2), voice_a, GenerationConfig(max_frames=2))
        runtime.infer_tokens((1, 2), voice_b, GenerationConfig(max_frames=2))
        runtime.infer_tokens((1, 2), voice_a, GenerationConfig(max_frames=2))

    assert starting_values == [1.0, 8.0, 1.0]
    assert state_a_array.tolist() == [1.0]
    assert state_b_array.tolist() == [8.0]
    assert seen_states[0] is not seen_states[1]
    assert seen_states[0] is not seen_states[2]
    assert seen_states[0]["carry"] is not state_a_array
    assert seen_states[1]["carry"] is not state_b_array


def test_runtime_error_mapping_preserves_cause():
    class InferenceFailure(Exception):
        pass

    def fail():
        raise InferenceFailure("missing graph output 'audio'")

    with pytest.raises(ModelInferenceError, match="missing graph output 'audio'") as caught:
        _call("infer", fail)
    assert isinstance(caught.value.__cause__, InferenceFailure)


@pytest.mark.parametrize(
    ("error_name", "expected_type"),
    [
        ("PredefinedVoiceAccessError", AssetAccessError),
        ("PredefinedVoiceNotFoundError", AssetDownloadError),
        ("PredefinedVoiceIntegrityError", AssetCacheError),
        ("OfflineError", OfflineAssetError),
    ],
)
def test_predefined_voice_errors_remain_actionable(error_name, expected_type) -> None:
    error_type = type(error_name, (Exception,), {})

    def fail() -> None:
        raise error_type("safe error detail")

    with pytest.raises(expected_type, match="safe error detail") as caught:
        _call("prepare_voice", fail)
    assert isinstance(caught.value.__cause__, error_type)


def test_huggingface_dependency_error_explains_pocketsynth_install() -> None:
    error_type = type("OptionalDependencyError", (Exception,), {})

    def fail() -> None:
        raise error_type(
            "Remote Pocket downloads require Hugging Face support. Install 'onnxvoice[pocket]'."
        )

    with pytest.raises(
        OptionalDependencyError,
        match=r"pocketsynth\[cpu\].*pocketsynth\[gpu\]",
    ):
        _call("install", fail)


def test_managed_bundle_catalog_voice_names_reach_runtime(tmp_path: Path) -> None:
    bundle = {
        "bundle_name": "english_2026-10",
        "language": "en",
        "schema_version": 2,
        "sample_rate": 24000,
        "samples_per_frame": 1920,
        "max_token_per_chunk": 50,
        "tokenizer_file": "tokenizer.model",
        "bos_before_voice_file": "bos.npy",
    }
    metadata_path = tmp_path / "bundle.json"
    metadata_path.write_text(json.dumps(bundle), encoding="utf-8")
    resolved = ResolvedPocketBundle(
        ref="pocket:english_2026-10",
        bundle_id="english_2026-10",
        path=tmp_path,
        tokenizer_path=tmp_path / "tokenizer.model",
        metadata_path=metadata_path,
        precision="int8",
        source_revision="catalog-revision",
        metadata={"predefined_voice_names": ["alba"], "default_temperature": 0.4},
    )

    cache_dir = tmp_path / "onnxvoice-cache"
    progress = MagicMock()
    adapter = MagicMock()
    adapter.predefined_voices = ("alba", "kokoro:af_heart")
    state = object()
    adapter.prepare_predefined_voice.return_value = state
    with (
        patch("pocketsynth.runtime.open_installed_bundle", return_value=adapter) as open_runtime,
        patch("pocketsynth.runtime.PocketFrontend"),
    ):
        runtime = PocketRuntime.from_resolved(
            resolved, cache_dir=cache_dir, offline=True, progress=progress
        )

    assert runtime._cache_dir == cache_dir
    assert runtime._offline is True
    assert runtime._progress is progress
    with patch("pocketsynth.runtime.fetch_voice_prompt") as resolve_prompt:
        runtime._resolve_voice_prompt("kyutai-tts-voices:alba-mackenna/casual")
    resolve_prompt.assert_called_once_with(
        "kyutai-tts-voices:alba-mackenna/casual",
        cache_dir=cache_dir,
        offline=True,
        progress=progress,
    )
    with patch("pocketsynth.runtime.query_voice_prompts", return_value=("prompt",)) as list_prompts:
        assert runtime.list_voice_prompts(
            dataset="alba-mackenna", variant="casual", license="cc-by-4.0"
        ) == ("prompt",)
    list_prompts.assert_called_once_with(
        cache_dir=cache_dir,
        offline=True,
        refresh=False,
        dataset="alba-mackenna",
        variant="casual",
        license="cc-by-4.0",
        progress=progress,
    )
    with patch(
        "pocketsynth.runtime.query_inspect_voice_prompt", return_value="prompt-info"
    ) as inspect:
        assert runtime.inspect_voice_prompt("kyutai-tts-voices:alba-mackenna/casual", refresh=True)
        inspect.assert_called_once_with(
            "kyutai-tts-voices:alba-mackenna/casual",
            cache_dir=cache_dir,
            offline=True,
            refresh=True,
        )
    assert runtime.predefined_voices == ("alba", "kokoro:af_heart")
    assert runtime.metadata.default_temperature == 0.4
    open_runtime.assert_called_once_with(
        resolved,
        providers=None,
        provider_options=None,
        session_options=None,
        cache_dir=cache_dir,
        offline=True,
    )
    voice = runtime.prepare_voice("pocket:english_2026-04/alba")
    canonical_voice = runtime.prepare_voice("pocket:english_2026-10/alba")
    assert canonical_voice.metadata == voice.metadata
    assert adapter.prepare_predefined_voice.call_count == 2
    adapter.prepare_predefined_voice.assert_called_with("alba")
    adapter.prepare_voice.assert_not_called()
    assert voice.state is state
    assert voice.metadata == {
        "kind": "predefined",
        "bundle_schema_version": 2,
        "name": "alba",
        "source_revision": "catalog-revision",
    }
    assert voice.bundle_id == "english_2026-10"


def test_managed_bundle_rejects_catalog_voice_name_disagreement(tmp_path: Path) -> None:
    bundle = {
        "bundle_name": "english_2026-10",
        "language": "en",
        "schema_version": 2,
        "sample_rate": 24000,
        "samples_per_frame": 1920,
        "max_token_per_chunk": 50,
        "tokenizer_file": "tokenizer.model",
        "bos_before_voice_file": "bos.npy",
        "predefined_voices": ["alba"],
    }
    metadata_path = tmp_path / "bundle.json"
    metadata_path.write_text(json.dumps(bundle), encoding="utf-8")
    resolved = ResolvedPocketBundle(
        ref="pocket:english_2026-10",
        bundle_id="english_2026-10",
        path=tmp_path,
        tokenizer_path=tmp_path / "tokenizer.model",
        metadata_path=metadata_path,
        precision="int8",
        source_revision="catalog-revision",
        metadata={"predefined_voice_names": ["other"]},
    )

    with pytest.raises(UnsupportedBundleError, match="disagree"):
        PocketRuntime.from_resolved(resolved)
