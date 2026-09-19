"""四个任务共用的控制与录制节拍。

物理步长 1 ms，``SUBSTEPS`` 个物理步为一个控制拍。专家每
``ACTION_HOLD_CONTROL_TICKS`` 个控制拍换一次 ``data.ctrl``，录制器每
``CONTROL_TICKS_PER_SAMPLE`` 个控制拍写一帧数据集，两者互相独立。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

BASE_CONTROL_HZ = 50
SUPPORTED_RATES_HZ = (25, 50)
SUBSTEPS = 20  # 0.001 * 20 = 50 Hz control


@dataclass(frozen=True)
class CadenceConfig:
    """Independent expert-command and dataset-sampling rates."""

    expert_hz: int = 50
    dataset_fps: int = 50

    def __post_init__(self) -> None:
        for field, value in (
            ("expert_hz", self.expert_hz),
            ("dataset_fps", self.dataset_fps),
        ):
            if value not in SUPPORTED_RATES_HZ:
                raise ValueError(
                    f"{field} must be one of {SUPPORTED_RATES_HZ}, got {value}"
                )
            if BASE_CONTROL_HZ % value:
                raise ValueError(f"{field} must divide {BASE_CONTROL_HZ} Hz")

    @property
    def action_hold_control_ticks(self) -> int:
        return BASE_CONTROL_HZ // self.expert_hz

    @property
    def control_ticks_per_sample(self) -> int:
        return BASE_CONTROL_HZ // self.dataset_fps

    @property
    def action_covers_full_sample_interval(self) -> bool:
        return self.expert_hz <= self.dataset_fps

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "base_control_hz": BASE_CONTROL_HZ,
            "expert_hz": self.expert_hz,
            "dataset_fps": self.dataset_fps,
            "action_hold_control_ticks": self.action_hold_control_ticks,
            "control_ticks_per_sample": self.control_ticks_per_sample,
            "action_covers_full_sample_interval": (
                self.action_covers_full_sample_interval
            ),
        }


def cadence_from_metadata(
    metadata: Mapping[str, object],
    *,
    fallback_dataset_fps: int = 25,
) -> CadenceConfig:
    """Read cadence metadata, inferring rates from legacy tick fields."""

    action_hold = int(metadata.get("action_hold_control_ticks", 1))
    sample_every = int(
        metadata.get(
            "control_ticks_per_sample",
            BASE_CONTROL_HZ // fallback_dataset_fps,
        )
    )
    cadence = CadenceConfig(
        expert_hz=int(
            metadata.get("expert_hz", BASE_CONTROL_HZ // action_hold)
        ),
        dataset_fps=int(
            metadata.get("dataset_fps", BASE_CONTROL_HZ // sample_every)
        ),
    )
    expected = cadence.to_dict()
    for key, value in expected.items():
        if key in metadata and metadata[key] != value:
            raise ValueError(
                f"inconsistent cadence metadata {key}: "
                f"{metadata[key]!r} != {value!r}"
            )
    return cadence


DEFAULT_CADENCE = CadenceConfig()
ACTION_HOLD_CONTROL_TICKS = DEFAULT_CADENCE.action_hold_control_ticks
CONTROL_TICKS_PER_SAMPLE = DEFAULT_CADENCE.control_ticks_per_sample
DATASET_FPS = DEFAULT_CADENCE.dataset_fps

__all__ = [
    "ACTION_HOLD_CONTROL_TICKS",
    "BASE_CONTROL_HZ",
    "CONTROL_TICKS_PER_SAMPLE",
    "DATASET_FPS",
    "DEFAULT_CADENCE",
    "SUBSTEPS",
    "SUPPORTED_RATES_HZ",
    "CadenceConfig",
    "cadence_from_metadata",
]
