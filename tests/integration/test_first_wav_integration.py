from __future__ import annotations

import os
import wave

import numpy as np
import pytest

from pocketsynth import PocketRuntime

pytestmark = pytest.mark.integration


def test_configured_local_first_wav_is_valid(tmp_path) -> None:
    bundle_raw = os.environ.get("POCKETSYNTH_TEST_BUNDLE_DIR")
    if not bundle_raw:
        pytest.skip("set POCKETSYNTH_TEST_BUNDLE_DIR")

    output = tmp_path / "first-wav.wav"
    with PocketRuntime.load(bundle_raw, precision="int8") as runtime:
        result = runtime.synthesize_text(
            "Hello from the PocketSynth v2 first WAV integration test.", voice="alba"
        )
        result.save_wav(output)

    with wave.open(str(output), "rb") as stream:
        assert stream.getnchannels() == 1
        assert stream.getsampwidth() == 2
        assert stream.getnframes() > 0
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")

    assert samples.size > 0
    assert np.all(np.isfinite(samples))
    assert np.max(np.abs(samples)) > 0
