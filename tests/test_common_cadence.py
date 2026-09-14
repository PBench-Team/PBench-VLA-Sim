from __future__ import annotations

import pytest

from tasks.common.cadence import CadenceConfig, cadence_from_metadata


@pytest.mark.parametrize(
    ("expert_hz", "dataset_fps", "hold", "sample", "covers"),
    (
        (25, 25, 2, 2, True),
        (25, 50, 2, 1, True),
        (50, 25, 1, 2, False),
        (50, 50, 1, 1, True),
    ),
)
def test_supported_cadence_combinations(
    expert_hz: int,
    dataset_fps: int,
    hold: int,
    sample: int,
    covers: bool,
) -> None:
    cadence = CadenceConfig(expert_hz=expert_hz, dataset_fps=dataset_fps)

    assert cadence.action_hold_control_ticks == hold
    assert cadence.control_ticks_per_sample == sample
    assert cadence.action_covers_full_sample_interval is covers
    assert cadence.to_dict()["expert_hz"] == expert_hz
    assert cadence.to_dict()["dataset_fps"] == dataset_fps


@pytest.mark.parametrize("field", ("expert_hz", "dataset_fps"))
def test_unsupported_cadence_rate_is_rejected(field: str) -> None:
    values = {"expert_hz": 50, "dataset_fps": 25, field: 20}
    with pytest.raises(ValueError, match=field):
        CadenceConfig(**values)


def test_legacy_metadata_resolves_to_default_expert_rate() -> None:
    cadence = cadence_from_metadata({}, fallback_dataset_fps=25)
    assert cadence == CadenceConfig(expert_hz=50, dataset_fps=25)


def test_legacy_metadata_infers_expert_rate_from_hold_ticks() -> None:
    cadence = cadence_from_metadata(
        {"action_hold_control_ticks": 2},
        fallback_dataset_fps=25,
    )
    assert cadence == CadenceConfig(expert_hz=25, dataset_fps=25)


def test_inconsistent_cadence_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="inconsistent cadence metadata"):
        cadence_from_metadata(
            {
                "expert_hz": 25,
                "dataset_fps": 25,
                "action_hold_control_ticks": 1,
            }
        )
