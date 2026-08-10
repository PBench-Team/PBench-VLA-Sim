from __future__ import annotations

from types import SimpleNamespace

import pytest

from so101_sim_robot.evaluation.sweep import run_sweep


def test_unsupported_provider_batch_is_rejected_before_configuration() -> None:
    args = SimpleNamespace(provider="starvla", inference_batch_size=4)
    with pytest.raises(ValueError, match="supports inference batch sizes"):
        run_sweep(args, {"providers": {}})
