"""Pure-Python contract for toaster_v2 task0 through task9.

Task ids are the toaster_v21 dataset ``task_index`` values.  Semantic names
stay in this module; the legacy MuJoCo left/right labels live in
``tasks.toaster_v2.instance`` and must not leak into instructions or steps.

Where the two slices start is a property of the cell, not of the task: the
same instruction was recorded with different placements on different tables,
and four cells split between two placements episode by episode.
``INITIAL_PROFILE_BY_CELL`` and ``EPISODE_INITIAL_PROFILE`` carry that, read
off the first frame of all 430 real episodes.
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
    layout_id_for_episode,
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
    "toaster_tilted_black_up",
    "toaster_tilted_black_down",
    "containers_tilted_white_up",
    "containers_tilted_black_up",
    "containers_tilted_black_down",
    "front_left_tilted_white_up",
    "front_right_tilted_white_up",
    "left_front_tilted_black_down",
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
    "toaster_tilted_black_up",
    "toaster_tilted_black_down",
    "containers_tilted_white_up",
    "containers_tilted_black_up",
    "containers_tilted_black_down",
    "front_left_tilted_white_up",
    "front_right_tilted_white_up",
    "left_front_tilted_black_down",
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
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: object) -> TaskSpec:
        values = _require_mapping(raw, "task spec")
        _require_exact_keys(
            values,
            {"task_id", "instruction", "steps"},
            "task spec",
        )
        raw_steps = values["steps"]
        if not isinstance(raw_steps, list | tuple):
            raise ValueError("task steps must be an array")
        return cls(
            task_id=_require_string(values["task_id"], "task_id"),
            instruction=_require_string(values["instruction"], "instruction"),
            steps=tuple(primitive_from_dict(step) for step in raw_steps),
        )


TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="task0",
        instruction="Push the white button on the right.",
        steps=(PressSwitch(color="white"),),
    ),
    TaskSpec(
        task_id="task1",
        instruction="Push the black button on the left.",
        steps=(PressSwitch(color="black"),),
    ),
    TaskSpec(
        task_id="task2",
        instruction="Press the gray lever on the left side.",
        steps=(MoveSlider(direction="down"),),
    ),
    TaskSpec(
        task_id="task3",
        instruction=(
            "Place the bread from the front box into the left slot of the "
            "toaster, and the bread from the back box into the right slot."
        ),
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
        steps=(
            PressSwitch("white"),
            MoveSlider("up"),
            BreadTransfer("left", "toaster_left_slot", "rear_container"),
        ),
    ),
    TaskSpec(
        task_id="task7",
        instruction="Lift the gray lever on the left side upward.",
        steps=(MoveSlider(direction="up"),),
    ),
    TaskSpec(
        task_id="task8",
        instruction="Place the bread from the right toaster slot into the back box.",
        steps=(BreadTransfer("right", "toaster_right_slot", "rear_container"),),
    ),
    TaskSpec(
        task_id="task9",
        instruction="Place the bread from the front box into the left toaster slot.",
        steps=(BreadTransfer("left", "front_container", "toaster_left_slot"),),
    ),
)

TASK_BY_ID: Mapping[str, TaskSpec] = MappingProxyType(
    {task.task_id: task for task in TASKS}
)

# Where the two slices start, per real-dataset cell.  Read off the first frame
# of every toaster_v21 episode: the yellow slices are the only things in the
# scene that move between episodes, so a per-layout box mask counts how many
# sit in the containers and the task's own source/target seats fix the rest.
#
# The same instruction does not imply the same placement.  On layout0 the
# operator left both slices in the containers for the button and lever tasks;
# on layout1/3/4 they were left in the slots.  task5 is a slot-and-container
# mix on every table, and task6 is one on layout0 only.
INITIAL_PROFILE_BY_CELL: Mapping[tuple[int, str], InitialProfile] = MappingProxyType(
    {
        (0, "task0"): "containers_tilted_black_up",
        (0, "task1"): "containers_tilted_white_up",
        (0, "task2"): "containers_tilted_black_up",
        (0, "task3"): "containers_tilted_white_up",
        (0, "task4"): "toaster_tilted_white_up",
        (0, "task5"): "front_left_tilted_white_up",
        (0, "task6"): "left_front_tilted_black_down",
        (1, "task0"): "toaster_tilted_black_up",
        (1, "task1"): "toaster_tilted_white_up",
        (1, "task2"): "containers_tilted_black_up",
        (1, "task3"): "containers_tilted_white_up",
        (1, "task4"): "toaster_tilted_white_up",
        (1, "task5"): "front_left_tilted_white_up",
        (1, "task6"): "toaster_tilted_black_down",
        (1, "task7"): "containers_tilted_black_down",
        (1, "task8"): "front_right_tilted_white_up",
        (1, "task9"): "containers_tilted_white_up",
        (2, "task5"): "front_left_tilted_white_up",
        (2, "task6"): "toaster_tilted_black_down",
        (3, "task0"): "toaster_tilted_black_up",
        (3, "task1"): "toaster_tilted_white_up",
        (3, "task3"): "containers_tilted_white_up",
        (3, "task4"): "toaster_tilted_white_up",
        (3, "task8"): "toaster_tilted_white_up",
        (3, "task9"): "containers_tilted_white_up",
        (4, "task0"): "toaster_tilted_black_up",
        (4, "task1"): "toaster_tilted_white_up",
        (4, "task3"): "containers_tilted_white_up",
        (4, "task4"): "toaster_tilted_white_up",
        (4, "task5"): "front_left_tilted_white_up",
        (4, "task7"): "containers_tilted_black_down",
    }
)

# Four cells were not collected with one placement.  The instruction pins the
# slice it names; the other one was left wherever the previous episode had put
# it, and the operator alternated.  These are the episodes that deviate from
# their cell entry, so replaying a cell's real episodes reproduces the real
# split (task8 6:4 / 3:7, task9 4:6 / 4:6).
#
# layout1 task8 ep302 and ep303 start with the spare slice already in the rear
# container, which is that task's target seat.  Two episodes out of 430 is not
# worth a seat that holds two slices, so they use the front-container
# placement the other four box episodes of that cell have.
EPISODE_INITIAL_PROFILE: Mapping[tuple[int, str, int], InitialProfile] = (
    MappingProxyType(
        {
            (1, "task8", 295): "toaster_tilted_white_up",
            (1, "task8", 296): "toaster_tilted_white_up",
            (1, "task8", 297): "toaster_tilted_white_up",
            (1, "task8", 304): "toaster_tilted_white_up",
            (1, "task9", 292): "front_right_tilted_white_up",
            (1, "task9", 293): "front_right_tilted_white_up",
            (1, "task9", 294): "front_right_tilted_white_up",
            (1, "task9", 307): "front_right_tilted_white_up",
            (3, "task8", 252): "front_right_tilted_white_up",
            (3, "task8", 253): "front_right_tilted_white_up",
            (3, "task8", 260): "front_right_tilted_white_up",
            (3, "task9", 257): "front_right_tilted_white_up",
            (3, "task9", 267): "front_right_tilted_white_up",
            (3, "task9", 268): "front_right_tilted_white_up",
            (3, "task9", 269): "front_right_tilted_white_up",
        }
    )
)


def initial_profile_for(
    layout_id: int, task_id: str, *, episode: int | None = None
) -> InitialProfile:
    """The initial profile this cell was recorded with.

    ``episode`` is the real toaster_v21 episode the trajectory comes from; it
    only matters for the four cells that split between two placements.
    """

    cell = (int(layout_id), task_id)
    if episode is not None:
        override = EPISODE_INITIAL_PROFILE.get((*cell, int(episode)))
        if override is not None:
            return override
    try:
        return INITIAL_PROFILE_BY_CELL[cell]
    except (KeyError, TypeError, ValueError) as error:
        raise KeyError(
            f"no initial profile for layout {layout_id!r} task {task_id!r}"
        ) from error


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
        "initial_profiles": [
            {
                "layout_id": layout_id,
                "task_id": task_id,
                "profile": INITIAL_PROFILE_BY_CELL[(layout_id, task_id)],
            }
            for layout_id, task_id in covered_layout_cases()
        ],
        "episode_initial_profiles": [
            {
                "layout_id": layout_id,
                "task_id": task_id,
                "episode": episode,
                "profile": profile,
            }
            for (layout_id, task_id, episode), profile in sorted(
                EPISODE_INITIAL_PROFILE.items()
            )
        ],
    }


PROFILE_SEATS: Mapping[InitialProfile, tuple[BreadLocation, BreadLocation]] = (
    MappingProxyType(
        {
            "toaster_tilted_white_up": ("toaster_left_slot", "toaster_right_slot"),
            "toaster_tilted_black_up": ("toaster_left_slot", "toaster_right_slot"),
            "toaster_tilted_black_down": ("toaster_left_slot", "toaster_right_slot"),
            "containers_tilted_white_up": ("front_container", "rear_container"),
            "containers_tilted_black_up": ("front_container", "rear_container"),
            "containers_tilted_black_down": ("front_container", "rear_container"),
            "front_left_tilted_white_up": ("front_container", "toaster_left_slot"),
            "front_right_tilted_white_up": ("front_container", "toaster_right_slot"),
            "left_front_tilted_black_down": ("toaster_left_slot", "front_container"),
        }
    )
)


def _seat_walk_errors(
    cell: tuple[int, str], episode: int | None, profile: str
) -> list[str]:
    """Every transfer must pick the slice up where the placement left it.

    This is what lets a real trajectory be replayed unchanged after a
    placement is corrected: the corrections only move the slice the
    instruction never names.
    """

    where = cell if episode is None else (*cell, episode)
    try:
        left, right = PROFILE_SEATS[cast(InitialProfile, profile)]
    except KeyError:
        return [f"{where!r} uses profile {profile!r} with no seats"]
    seats: dict[str, str | None] = {"left": left, "right": right}
    errors: list[str] = []
    for index, step in enumerate(get_task(cell[1]).steps):
        if not isinstance(step, BreadTransfer):
            continue
        if seats[step.bread] != step.source:
            errors.append(
                f"{where!r} step {index} picks {step.bread} up at {step.source!r} "
                f"but the placement leaves it at {seats[step.bread]!r}"
            )
        occupant = [name for name, seat in seats.items() if seat == step.target]
        if occupant:
            errors.append(
                f"{where!r} step {index} places {step.bread} into {step.target!r}, "
                f"which already holds {occupant[0]}"
            )
        seats[step.bread] = step.target
    return errors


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

    covered = set(covered_layout_cases())
    cells = set(INITIAL_PROFILE_BY_CELL)
    for cell in sorted(covered - cells):
        errors.append(f"{cell!r} has no initial profile")
    for cell in sorted(cells - covered):
        errors.append(f"{cell!r} has an initial profile but is not covered")
    for cell, profile in INITIAL_PROFILE_BY_CELL.items():
        if profile not in INITIAL_PROFILES:
            errors.append(f"{cell!r} uses unknown initial profile {profile!r}")
    for cell, profile in sorted(INITIAL_PROFILE_BY_CELL.items()):
        errors.extend(_seat_walk_errors(cell, None, profile))

    for (layout_id, task_id, episode), profile in EPISODE_INITIAL_PROFILE.items():
        cell = (layout_id, task_id)
        if profile not in INITIAL_PROFILES:
            errors.append(f"{cell!r} ep{episode} uses unknown profile {profile!r}")
        if cell not in cells:
            errors.append(f"{cell!r} ep{episode} overrides a cell with no profile")
            continue
        if INITIAL_PROFILE_BY_CELL[cell] == profile:
            errors.append(f"{cell!r} ep{episode} repeats the cell profile")
        try:
            if layout_id_for_episode(episode) != layout_id:
                errors.append(f"{cell!r} ep{episode} is not an episode of that layout")
        except KeyError:
            errors.append(f"{cell!r} ep{episode} is outside toaster_v21")
    return errors


__all__ = [
    "BREAD_IDS",
    "EPISODE_INITIAL_PROFILE",
    "INITIAL_PROFILE_BY_CELL",
    "PROFILE_SEATS",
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
    "initial_profile_for",
    "primitive_from_dict",
    "validate_catalog",
]
