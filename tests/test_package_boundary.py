from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pocketsynth"
FORBIDDEN_IMPORTS = {"utterplan", "ssmd", "audiocompose"}
FORBIDDEN_TERMS = (
    "utterplan",
    "ssmd",
    "audiocompose",
    "utteranceplan",
    "utteranceplanner",
    "pocketpipeline",
    "pipelineconfig",
    "preparedaudiounits",
    "audiojob",
    "audiomarker",
    "audiounitdescriptor",
    "audiounitresult",
    "planner_language",
    "planner_diagnostics",
    "planning_ms",
    "composition_ms",
    "composer",
    "compositionresult",
    "audioresult",
    "voicebindingerror",
    "unsupportedplandirectiveerror",
    "unsupportedplanlanguageerror",
    "pipelineclosederror",
    "plan_adapter",
    "planning.py",
    "audio_job",
    "planner_config",
    "plan_id",
    "unit_id",
    "pause_before",
    "pause_after",
    "marker_ids",
    "language_policy",
    "normalize_audio",
    "retain_unit_audio",
)


def test_strict_public_import_does_not_load_convenience_or_text_split() -> None:
    code = (
        "import sys; import pocketsynth; "
        "from pocketsynth import PocketRuntime, SynthesisRequest, VoicePromptInfo, list_voice_prompts, inspect_voice_prompt, DiscoveredVoice, DiscoveredBundle, discover_bundles, runtime_identity; "
        "assert all((PocketRuntime, SynthesisRequest, VoicePromptInfo, list_voice_prompts, inspect_voice_prompt, DiscoveredVoice, DiscoveredBundle, discover_bundles, runtime_identity)); "
        "assert 'onnxvoice' not in sys.modules; "
        "assert 'pocketsynth.convenience' not in sys.modules; "
        "assert 'voicefolio' not in sys.modules; "
        "assert 'pocketsynth.text_split' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_runtime_package_has_no_neighboring_layer_imports() -> None:
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported_modules = {
            node.name.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for node in node.names
        }
        imported_modules.update(
            node.module.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        )
        assert imported_modules.isdisjoint(FORBIDDEN_IMPORTS), path


def test_runtime_package_has_no_removed_architecture_terminology() -> None:
    for path in PACKAGE.rglob("*.py"):
        source = path.read_text(encoding="utf-8").casefold()
        for term in FORBIDDEN_TERMS:
            assert re.search(rf"\b{re.escape(term)}\b", source) is None, (path, term)


def test_cli_and_examples_do_not_import_private_onnxvoice_catalog_adapters() -> None:
    paths = [PACKAGE / "__main__.py", *(ROOT / "examples").rglob("*.py")]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "pocketsynth._onnxvoice", path
                if path.is_relative_to(ROOT / "examples"):
                    assert node.module != "onnxvoice", path
            if isinstance(node, ast.Attribute):
                assert node.attr != "OnnxVoice", path


def test_project_metadata_has_only_supported_engine_dependencies() -> None:
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8").casefold()
    assert all(name not in metadata for name in FORBIDDEN_IMPORTS)
    assert '"onnxvoice>=0.2.20,<0.3"' in metadata
    assert '"onnxvoice[cpu,pocket]>=0.2.20,<0.3"' in metadata
    assert '"onnxvoice[gpu,pocket]>=0.2.20,<0.3"' in metadata
    onnxvoice_minimums = re.findall(r'"onnxvoice(?:\[[^]]+\])?>=([^,<"]+)', metadata)
    assert onnxvoice_minimums
    assert '"voicefolio>=0.1.1,<0.2"' in metadata
    assert '"voicefolio[playback]' not in metadata
    assert set(onnxvoice_minimums) == {"0.2.20"}
    adapter = (PACKAGE / "_onnxvoice.py").read_text(encoding="utf-8")
    assert '_ONNXVOICE_MINIMUM_VERSION = "0.2.20"' in adapter


def test_managed_prompt_adapter_is_separate_from_onnxvoice_prompt_operations() -> None:
    onnxvoice_source = (PACKAGE / "_onnxvoice.py").read_text(encoding="utf-8")
    voicefolio_source = (PACKAGE / "_voicefolio.py").read_text(encoding="utf-8")

    assert "fetch_pocket_voice_prompt" not in onnxvoice_source
    assert "list_pocket_voice_prompts" not in onnxvoice_source
    assert "_voice_prompt_manager" not in onnxvoice_source
    assert "OnnxVoice" not in voicefolio_source
    assert "load_catalog" in voicefolio_source
    assert "voicefolio.cache" in voicefolio_source


def test_onnxvoice_compatibility_workflow_covers_supported_versions() -> None:
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")

    assert 'onnxvoice-version: ["0.2.20"]' in workflow
    for test_file in (
        "tests/test_onnxvoice_boundary.py",
        "tests/test_package_boundary.py",
        "tests/test_runtime_synthesis.py",
        "tests/test_voice.py",
    ):
        assert test_file in workflow


def test_publish_workflow_requires_supported_onnxvoice_window() -> None:
    workflow = (ROOT / ".github" / "workflows" / "python-publish.yml").read_text(encoding="utf-8")

    assert 'has_minimum([requirement], "onnxvoice", "0.2.20")' in workflow
    assert 'spec.operator == "<" and Version(spec.version) == Version("0.3")' in workflow
