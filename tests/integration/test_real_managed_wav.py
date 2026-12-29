from __future__ import annotations

import pytest

from pocketsynth import request_api_contract

pytestmark = pytest.mark.integration


def test_reference_voice_capabilities_are_disabled_for_v2() -> None:
    contract = request_api_contract()

    assert contract.version == 2
    assert contract.supports_reference_voice is False
    assert contract.supports_managed_reference_voice is False
