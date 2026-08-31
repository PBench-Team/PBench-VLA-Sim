"""Pure-Python contract for toaster_v2 task0 through task9.

Task ids are the toaster_v21 dataset ``task_index`` values.  Semantic names
stay in this module; the legacy MuJoCo left/right labels live in
``tasks.toaster_v2.instance`` and must not leak into instructions or steps.

- task0: Place the bread from the front box into the left slot of the toaster, and the bread from the back box into the right slot
面包片位置固定在外置容器
- task1: Place the bread slice on the left side of the bread machine into the back box, and the bread slice on the right side into the front box
面包片位置固定在内置容器
- task2: Push the black button on the left
面包片位置固定在外置容器
- task3: Push the white button on the right
面包片位置固定在外置容器
- task4: Press the gray lever on the left side
面包片位置固定在外置容器
- task5: Lift the gray lever on the left side upward
面包片位置固定在外置容器
- task6: Place the bread from the front box into the right toaster slot, then slide the gray lever on the left downward, and press the black button on the left
可移动的面包片位置固定在内置左容器
- task7: Press the white button on the right, then lift the gray lever on the left upward, and finally place the bread from the left toaster slot into the back box
可移动的面包片位置固定在内置右容器
- task8: Place the bread from the front box into the left toaster slot
可移动的面包片位置以1:1比例分布在内置右容器和外置后容器
- task9: Place the bread from the right toaster slot into the back box
可移动的面包片位置以1:1比例分布在内置左容器和外置前容器
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, TypeAlias, cast

from tasks.toaster_v2.ids import (
    BASELINE_CASES,
    LAYOUT_IDS,
    REAL_DATASET_LAYOUTS,
    TASK_IDS,
)

BreadId = Literal["left", "right"]
BreadLocation = Literal[
    "toaster_left_slot",
    "toaster_right_slot",
    "front_container",
    "rear_container",
]
SwitchColor = Literal["black", "white"]
SliderDirection = Literal["down", "up"]
InitialProfile = Literal[
    "toaster_tilted_white_up",
    "containers_tilted_white_up",
    "toaster_inserted_white_up",
    "toaster_tilted_black_up",
    "toaster_inserted_black_up",
    "toaster_tilted_black_down",
]

BREAD_IDS = ("left", "right")
BREAD_LOCATIONS = (
    "toaster_left_slot",
    "toaster_right_slot",
    "front_container",
    "rear_container",
)
TOASTER_SLOTS = ("toaster_left_slot", "toaster_right_slot")
CONTAINERS = ("front_container", "rear_container")
SWITCH_COLORS = ("black", "white")
SLIDER_DIRECTIONS = ("down", "up")
INITIAL_PROFILES = (
    "toaster_tilted_white_up",
    "containers_tilted_white_up",
    "toaster_inserted_white_up",
    "toaster_tilted_black_up",
    "toaster_inserted_black_up",
    "toaster_tilted_black_down",
)


def layouts_for_task(task_id: str) -> tuple[int, ...]:
    """Numbered layouts this task is implemented for; the rest are out of scope."""

    try:
        return REAL_DATASET_LAYOUTS[task_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster task {task_id!r}") from error


def is_covered(layout_id: int, task_id: str) -> bool:
    """Whether the real dataset covers this cell."""

    try:
        return layout_id in layouts_for_task(task_id)
    except KeyError:
        return False


def covered_cases(
    task_ids: tuple[str, ...] | None = None,
    layout_ids: tuple[int, ...] | None = None,
) -> tuple[tuple[str, int], ...]:
    """Every ``(task_id, layout_id)`` the real dataset covers, in catalog order."""

    selected_tasks = tuple(task.task_id for task in TASKS) if task_ids is None else task_ids
    return tuple(
        (task_id, layout_id)
        for task_id in selected_tasks
        for layout_id in layouts_for_task(task_id)
        if layout_ids is None or layout_id in layout_ids
    )


def covered_layout_cases(
    task_ids: tuple[str, ...] | None = None,
    layout_ids: tuple[int, ...] | None = None,
) -> tuple[tuple[int, str], ...]:
    """Every ``(layout_id, task_id)`` the real dataset covers, layout-major."""

    selected_tasks = TASK_IDS if task_ids is None else task_ids
    selected_layouts = LAYOUT_IDS if layout_ids is None else layout_ids
    return tuple(
        (layout_id, task_id)
        for layout_id in selected_layouts
        for task_id in selected_tasks
        if is_covered(layout_id, task_id)
    )


def baseline_cases(
    task_ids: tuple[str, ...] | None = None,
    layout_ids: tuple[int, ...] | None = None,
) -> tuple[tuple[int, str], ...]:
    """The first alignment slice: pick-and-place plus slider-up per layout."""

    return tuple(
        (layout_id, task_id)
        for layout_id, task_id in BASELINE_CASES
        if (task_ids is None or task_id in task_ids)
        and (layout_ids is None or layout_id in layout_ids)
    )


def _require_mapping(raw: object, context: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be an object")
    return cast(Mapping[str, Any], raw)


def _require_exact_keys(
    raw: Mapping[str, Any], expected: set[str], context: str
) -> None:
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{context} fields differ: missing={missing!r}, extra={extra!r}"
        )


def _require_string(raw: object, field_name: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string")
    return raw


@dataclass(frozen=True)
class BreadTransfer:
    """Move one physical bread slice between a slot and a container."""

    bread: BreadId
    source: BreadLocation
    target: BreadLocation
    kind: Literal["bread_transfer"] = field(default="bread_transfer", init=False)

    def __post_init__(self) -> None:
        if self.bread not in BREAD_IDS:
            raise ValueError(f"unknown bread id {self.bread!r}")
        if self.source not in BREAD_LOCATIONS:
            raise ValueError(f"unknown bread source {self.source!r}")
        if self.target not in BREAD_LOCATIONS:
            raise ValueError(f"unknown bread target {self.target!r}")
        source_is_slot = self.source in TOASTER_SLOTS
        target_is_slot = self.target in TOASTER_SLOTS
        if source_is_slot == target_is_slot:
            raise ValueError(
                "bread transfer must move between a toaster slot and a container"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "bread": self.bread,
            "source": self.source,
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, raw: object) -> BreadTransfer:
        values = _require_mapping(raw, "bread transfer")
        _require_exact_keys(
            values,
            {"kind", "bread", "source", "target"},
            "bread transfer",
        )
        if values["kind"] != "bread_transfer":
            raise ValueError(f"unknown primitive kind {values['kind']!r}")
        return cls(
            bread=cast(BreadId, _require_string(values["bread"], "bread")),
            source=cast(
                BreadLocation,
                _require_string(values["source"], "bread source"),
            ),
            target=cast(
                BreadLocation,
                _require_string(values["target"], "bread target"),
            ),
        )


@dataclass(frozen=True)
class PressSwitch:
    """Press a visible switch using its semantic color."""

    color: SwitchColor
    kind: Literal["press_switch"] = field(default="press_switch", init=False)

    def __post_init__(self) -> None:
        if self.color not in SWITCH_COLORS:
            raise ValueError(f"unknown switch color {self.color!r}")

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "color": self.color}

    @classmethod
    def from_dict(cls, raw: object) -> PressSwitch:
        values = _require_mapping(raw, "switch press")
        _require_exact_keys(values, {"kind", "color"}, "switch press")
        if values["kind"] != "press_switch":
            raise ValueError(f"unknown primitive kind {values['kind']!r}")
        return cls(
            color=cast(
                SwitchColor,
                _require_string(values["color"], "switch color"),
            )
        )


@dataclass(frozen=True)
class MoveSlider:
    """Move the toaster's left slider to one of its two endpoints."""

    direction: SliderDirection
    kind: Literal["move_slider"] = field(default="move_slider", init=False)

    def __post_init__(self) -> None:
        if self.direction not in SLIDER_DIRECTIONS:
            raise ValueError(f"unknown slider direction {self.direction!r}")

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "direction": self.direction}

    @classmethod
    def from_dict(cls, raw: object) -> MoveSlider:
        values = _require_mapping(raw, "slider move")
        _require_exact_keys(values, {"kind", "direction"}, "slider move")
        if values["kind"] != "move_slider":
            raise ValueError(f"unknown primitive kind {values['kind']!r}")
        return cls(
            direction=cast(
                SliderDirection,
                _require_string(values["direction"], "slider direction"),
            )
        )


PrimitiveStep: TypeAlias = BreadTransfer | PressSwitch | MoveSlider


def primitive_from_dict(raw: object) -> PrimitiveStep:
    values = _require_mapping(raw, "primitive step")
    kind = values.get("kind")
    if kind == "bread_transfer":
        return BreadTransfer.from_dict(values)
    if kind == "press_switch":
        return PressSwitch.from_dict(values)
    if kind == "move_slider":
        return MoveSlider.from_dict(values)
    raise ValueError(f"unknown primitive kind {kind!r}")


@dataclass(frozen=True)
class TaskSpec:
    """One independently collectable toaster task."""

    task_id: str
    instruction: str
    initial_profile: InitialProfile
    steps: tuple[PrimitiveStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]*", self.task_id
        ):
            raise ValueError("task_id must be a non-empty lower_snake_case identifier")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        if self.instruction != self.instruction.strip():
            raise ValueError("instruction must not contain surrounding whitespace")
        if self.initial_profile not in INITIAL_PROFILES:
            raise ValueError(f"unknown initial profile {self.initial_profile!r}")
        if not isinstance(self.steps, tuple):
            object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("task must contain at least one primitive step")
        if not all(
            isinstance(step, (BreadTransfer, PressSwitch, MoveSlider))
            for step in self.steps
        ):
            raise ValueError("steps must contain only toaster primitive steps")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "initial_profile": self.initial_profile,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: object) -> TaskSpec:
        values = _require_mapping(raw, "task spec")
        _require_exact_keys(
            values,
            {"task_id", "instruction", "initial_profile", "steps"},
            "task spec",
        )
        raw_steps = values["steps"]
        if not isinstance(raw_steps, list | tuple):
            raise ValueError("task steps must be an array")
        return cls(
            task_id=_require_string(values["task_id"], "task_id"),
            instruction=_require_string(values["instruction"], "instruction"),
            initial_profile=cast(
                InitialProfile,
                _require_string(values["initial_profile"], "initial profile"),
            ),
            steps=tuple(primitive_from_dict(step) for step in raw_steps),
        )


TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="task0",
        instruction="Push the white button on the right.",
        initial_profile="toaster_tilted_black_up",
        steps=(PressSwitch(color="white"),),
    ),
    TaskSpec(
        task_id="task1",
        instruction="Push the black button on the left.",
        initial_profile="toaster_inserted_white_up",
        steps=(PressSwitch(color="black"),),
    ),
    TaskSpec(
        task_id="task2",
        instruction="Press the gray lever on the left side.",
        initial_profile="toaster_inserted_black_up",
        steps=(MoveSlider(direction="down"),),
    ),
    TaskSpec(
        task_id="task3",
        instruction=(
            "Place the bread from the front box into the left slot of the "
            "toaster, and the bread from the back box into the right slot."
        ),
        initial_profile="containers_tilted_white_up",
        steps=(
            BreadTransfer("left", "front_container", "toaster_left_slot"),
            BreadTransfer("right", "rear_container", "toaster_right_slot"),
        ),
    ),
    TaskSpec(
        task_id="task4",
        instruction=(
            "Place the bread slice on the left side of the bread machine into "
            "the back box, and the bread slice on the right side into the "
            "front box."
        ),
        initial_profile="toaster_tilted_white_up",
        steps=(
            BreadTransfer(
                bread="left",
                source="toaster_left_slot",
                target="rear_container",
            ),
            BreadTransfer(
                bread="right",
                source="toaster_right_slot",
                target="front_container",
            ),
        ),
    ),
    TaskSpec(
        task_id="task5",
        instruction=(
            "Place the bread from the front box into the right toaster slot, "
            "then slide the gray lever on the left downward, and press the "
            "black button on the left."
        ),
        initial_profile="containers_tilted_white_up",
        steps=(
            BreadTransfer("left", "front_container", "toaster_right_slot"),
            MoveSlider("down"),
            PressSwitch("black"),
        ),
    ),
    TaskSpec(
        task_id="task6",
        instruction=(
            "Press the white button on the right, then lift the gray lever on "
            "the left upward, and finally place the bread from the left toaster "
            "slot into the back box."
        ),
        initial_profile="toaster_tilted_black_down",
        steps=(
            PressSwitch("white"),
            MoveSlider("up"),
            BreadTransfer("left", "toaster_left_slot", "rear_container"),
        ),
    ),
    TaskSpec(
        task_id="task7",
        instruction="Lift the gray lever on the left side upward.",
        initial_profile="toaster_tilted_black_down",
        steps=(MoveSlider(direction="up"),),
    ),
    TaskSpec(
        task_id="task8",
        instruction="Place the bread from the right toaster slot into the back box.",
        initial_profile="toaster_tilted_white_up",
        steps=(BreadTransfer("right", "toaster_right_slot", "rear_container"),),
    ),
    TaskSpec(
        task_id="task9",
        instruction="Place the bread from the front box into the left toaster slot.",
        initial_profile="containers_tilted_white_up",
        steps=(BreadTransfer("left", "front_container", "toaster_left_slot"),),
    ),
)

TASK_BY_ID: Mapping[str, TaskSpec] = MappingProxyType(
    {task.task_id: task for task in TASKS}
)


def get_task(task_id: str) -> TaskSpec:
    try:
        return TASK_BY_ID[task_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster task {task_id!r}") from error


def catalog_payload() -> dict[str, Any]:
    return {
        "task_name": "toaster_v2",
        "tasks": [task.to_dict() for task in TASKS],
        "covered_cases": [
            {"task_id": task_id, "layout_id": layout_id}
            for task_id, layout_id in covered_cases()
        ],
        "baseline_cases": [
            {"layout_id": layout_id, "task_id": task_id}
            for layout_id, task_id in baseline_cases()
        ],
    }


def validate_catalog() -> list[str]:
    """Return deterministic catalog-contract errors without raising."""

    errors: list[str] = []
    ids = tuple(task.task_id for task in TASKS)
    if ids != TASK_IDS:
        errors.append(f"task order/ids {ids!r} != {TASK_IDS!r}")
    if len(TASK_BY_ID) != len(TASKS):
        errors.append("task_id values are not unique")
    if len({task.instruction for task in TASKS}) != len(TASKS):
        errors.append("instructions are not unique")
    if tuple(REAL_DATASET_LAYOUTS) != TASK_IDS:
        errors.append(
            f"REAL_DATASET_LAYOUTS keys {tuple(REAL_DATASET_LAYOUTS)!r} != {TASK_IDS!r}"
        )
    for task_id, layout_ids in REAL_DATASET_LAYOUTS.items():
        if not layout_ids:
            errors.append(f"{task_id} has no covered layout")
        if tuple(sorted(set(layout_ids))) != tuple(layout_ids):
            errors.append(f"{task_id} layout ids are unsorted or duplicated")
        if any(layout_id not in (0, 1, 2, 3, 4) for layout_id in layout_ids):
            errors.append(f"{task_id} references an unknown layout")
    if any(not task.instruction.isascii() for task in TASKS):
        errors.append("instructions must be English ASCII text")

    expected_steps: dict[str, tuple[PrimitiveStep, ...]] = {
        "task0": (PressSwitch("white"),),
        "task1": (PressSwitch("black"),),
        "task2": (MoveSlider("down"),),
        "task3": (
            BreadTransfer("left", "front_container", "toaster_left_slot"),
            BreadTransfer("right", "rear_container", "toaster_right_slot"),
        ),
        "task4": (
            BreadTransfer("left", "toaster_left_slot", "rear_container"),
            BreadTransfer("right", "toaster_right_slot", "front_container"),
        ),
        "task5": (
            BreadTransfer("left", "front_container", "toaster_right_slot"),
            MoveSlider("down"),
            PressSwitch("black"),
        ),
        "task6": (
            PressSwitch("white"),
            MoveSlider("up"),
            BreadTransfer("left", "toaster_left_slot", "rear_container"),
        ),
        "task7": (MoveSlider("up"),),
        "task8": (
            BreadTransfer("right", "toaster_right_slot", "rear_container"),
        ),
        "task9": (BreadTransfer("left", "front_container", "toaster_left_slot"),),
    }
    for task in TASKS:
        if expected_steps.get(task.task_id) != task.steps:
            errors.append(f"{task.task_id}: primitive order differs from contract")

    for layout_id, task_id in BASELINE_CASES:
        if not is_covered(layout_id, task_id):
            errors.append(f"baseline ({layout_id}, {task_id}) is not in the real dataset")
    return errors


__all__ = [
    "BREAD_IDS",
    "BREAD_LOCATIONS",
    "CONTAINERS",
    "INITIAL_PROFILES",
    "SLIDER_DIRECTIONS",
    "SWITCH_COLORS",
    "REAL_DATASET_LAYOUTS",
    "TASKS",
    "TASK_BY_ID",
    "TOASTER_SLOTS",
    "BreadId",
    "BreadLocation",
    "baseline_cases",
    "covered_cases",
    "covered_layout_cases",
    "is_covered",
    "layouts_for_task",
    "BreadTransfer",
    "InitialProfile",
    "MoveSlider",
    "PressSwitch",
    "PrimitiveStep",
    "SliderDirection",
    "SwitchColor",
    "TaskSpec",
    "catalog_payload",
    "get_task",
    "primitive_from_dict",
    "validate_catalog",
]
