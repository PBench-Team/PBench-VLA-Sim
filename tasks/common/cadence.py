"""四个任务共用的控制与录制节拍。

物理步长 1 ms，控制拍固定 30 Hz（与真机一致）。1000/30 不是整数，第 ``k`` 拍推进
``physics_steps(k)`` 个物理步（33/34/33 循环），每 30 拍严格等于 1 s。专家每拍换一次
``data.ctrl``，录制器每拍写一帧数据集，动作与帧一一对应。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PHYSICS_STEPS_PER_SECOND = 1000  # model.opt.timestep = 1 ms
BASE_CONTROL_HZ = 30
SUPPORTED_RATES_HZ = (BASE_CONTROL_HZ,)


def physics_steps(tick: int) -> int:
    """Physics steps of control tick ``tick`` (0-based); 33/34/33 at 30 Hz."""

    return round(
        (tick + 1) * PHYSICS_STEPS_PER_SECOND / BASE_CONTROL_HZ
    ) - round(tick * PHYSICS_STEPS_PER_SECOND / BASE_CONTROL_HZ)


def frames(seconds: float) -> int:
    """Control ticks covering ``seconds`` (at least one)."""

    return max(1, round(seconds * BASE_CONTROL_HZ))


@dataclass(frozen=True)
class CadenceConfig:
    """Expert-command and dataset-sampling rates (both fixed at 30 Hz)."""

    expert_hz: int = BASE_CONTROL_HZ
    dataset_fps: int = BASE_CONTROL_HZ

    def __post_init__(self) -> None:
        for field, value in (
            ("expert_hz", self.expert_hz),
            ("dataset_fps", self.dataset_fps),
        ):
            if value not in SUPPORTED_RATES_HZ:
                raise ValueError(
                    f"{field} must be one of {SUPPORTED_RATES_HZ}, got {value}"
                )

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
    fallback_dataset_fps: int = BASE_CONTROL_HZ,
) -> CadenceConfig:
    """Read cadence metadata; a missing dataset rate falls back to the info fps."""

    cadence = CadenceConfig(
        expert_hz=int(metadata.get("expert_hz", BASE_CONTROL_HZ)),
        dataset_fps=int(metadata.get("dataset_fps", fallback_dataset_fps)),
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
    "PHYSICS_STEPS_PER_SECOND",
    "SUPPORTED_RATES_HZ",
    "CadenceConfig",
    "cadence_from_metadata",
    "frames",
    "physics_steps",
]
