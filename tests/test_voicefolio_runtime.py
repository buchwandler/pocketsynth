from __future__ import annotations

from typing import cast
from unittest.mock import patch

import pytest

from pocketsynth.errors import RuntimeCapabilityError
from pocketsynth.runtime import PocketRuntime


def test_runtime_rejects_managed_reference_voice_before_catalog_access() -> None:
    runtime = cast(PocketRuntime, object.__new__(PocketRuntime))
    runtime._closed = False

    with (
        patch("pocketsynth.runtime.fetch_voice_prompt") as fetch,
        pytest.raises(RuntimeCapabilityError, match="reference-audio voice cloning is unsupported"),
    ):
        runtime.prepare_voice("kyutai-tts-voices:fixture/casual")

    fetch.assert_not_called()
