"""Strict explicit-layout loading for PBench v1."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .rules import ROUNDS, SUITE_ID, TASK_IDS, rule_for

LAYOUT_SCHEMA = "so101-pbench-layouts-v1"

_DESK_ASSETS = {
    "1-2": {
        "boxes": {
            "medium_red": ("medium", "red"),
            "small_yellow": ("small", "yellow"),
        },
        "blocks": {
            "red_cuboid": ("cuboid", "red"),
            "red_l_block": ("l_block", "red"),
            "blue_cuboid": ("cuboid", "blue"),
            "green_cuboid": ("cuboid", "green"),
        },
    },
    "1-3": {
        "boxes": {
            "small_red": ("small", "red"),
            "small_blue": ("small", "blue"),
        },
        "blocks": {
            "red_cube": ("cube", "red"),
            "yellow_cube": ("cube", "yellow"),
            "blue_cube": ("cube", "blue"),
        },
    },
}


def selected_trials(
    task_ids: Sequence[str] | None = None,
    rounds: Sequence[int] | None = None,
) -> tuple[tuple[str, int], ...]:
    selected_tasks = tuple(task_ids or TASK_IDS)
    selected_rounds = tuple(rounds or ROUNDS)
    unknown_tasks = sorted(set(selected_tasks) - set(TASK_IDS))
    unknown_rounds = sorted(set(selected_rounds) - set(ROUNDS))
    if unknown_tasks:
        raise ValueError(f"unknown PBench task ids: {unknown_tasks}")
    if unknown_rounds:
        raise ValueError(f"unknown PBench rounds: {unknown_rounds}")
    if len(selected_tasks) != len(set(selected_tasks)):
        raise ValueError("PBench task ids must be unique")
    if len(selected_rounds) != len(set(selected_rounds)):
        raise ValueError("PBench rounds must be unique")
    return tuple(
        (task_id, round_id)
        for task_id in TASK_IDS
        if task_id in selected_tasks
        for round_id in ROUNDS
        if round_id in selected_rounds
    )


def _mapping(value: object, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be an object")
    return value


def _exact(value: Mapping[str, Any], keys: set[str], context: str) -> None:
    if set(value) != keys:
        raise ValueError(
            f"{context} fields differ: missing={sorted(keys - set(value))}, "
            f"extra={sorted(set(value) - keys)}"
        )


def _numbers(value: object, length: int, context: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{context} must contain {length} finite numbers")
    try:
        result = tuple(float(item) for item in value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must contain {length} finite numbers") from error
    if len(result) != length or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{context} must contain {length} finite numbers")
    return result


def validate_pose(value: object, context: str) -> dict[str, list[float]]:
    raw = _mapping(value, context)
    _exact(raw, {"position_m", "quaternion_wxyz"}, context)
    position = _numbers(raw["position_m"], 3, f"{context}.position_m")
    quaternion = _numbers(raw["quaternion_wxyz"], 4, f"{context}.quaternion_wxyz")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"{context}.quaternion_wxyz must have unit length")
    return {"position_m": list(position), "quaternion_wxyz": list(quaternion)}


def yaw_from_pose(pose: Mapping[str, Any], context: str) -> float:
    """Return yaw and reject roll/pitch because the static assets are planar."""

    w, x, y, z = _numbers(pose["quaternion_wxyz"], 4, context)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    if abs(roll) > 1e-6 or abs(pitch) > 1e-6:
        raise ValueError(f"{context} supports yaw rotation only")
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _validate_named_assets(
    value: object,
    expected: Mapping[str, tuple[str, str]],
    *,
    kind_key: str,
    context: str,
    planar: bool,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a list")
    result = []
    for index, item in enumerate(value):
        raw = _mapping(item, f"{context}[{index}]")
        _exact(raw, {"id", kind_key, "color", "pose"}, f"{context}[{index}]")
        asset_id = str(raw["id"])
        result.append(
            {
                "id": asset_id,
                kind_key: str(raw[kind_key]),
                "color": str(raw["color"]),
                "pose": validate_pose(raw["pose"], f"{context}[{index}].pose"),
            }
        )
    by_id = {item["id"]: item for item in result}
    if len(by_id) != len(result) or set(by_id) != set(expected):
        raise ValueError(f"{context} ids must be exactly {sorted(expected)}")
    for asset_id, (expected_kind, expected_color) in expected.items():
        item = by_id[asset_id]
        if (item[kind_key], item["color"]) != (expected_kind, expected_color):
            raise ValueError(f"{context} identity mismatch for {asset_id}")
        if planar:
            yaw_from_pose(item["pose"], f"{context}.{asset_id}.pose")
    return result


def _validate_tic_tac_toe(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    _exact(value, {"board", "pieces"}, context)
    board = validate_pose(value["board"], f"{context}.board")
    yaw_from_pose(board, f"{context}.board")
    pieces_raw = value["pieces"]
    if not isinstance(pieces_raw, list) or not pieces_raw:
        raise ValueError(f"{context}.pieces must be a non-empty list")
    pieces = []
    for index, item in enumerate(pieces_raw):
        raw = _mapping(item, f"{context}.pieces[{index}]")
        _exact(
            raw, {"id", "color", "initial_cell", "pose"}, f"{context}.pieces[{index}]"
        )
        color = str(raw["color"])
        if color not in {"black", "white"}:
            raise ValueError("tic-tac-toe piece color must be black or white")
        initial_cell = raw["initial_cell"]
        if initial_cell is not None and (
            not isinstance(initial_cell, int)
            or isinstance(initial_cell, bool)
            or not 0 <= initial_cell < 9
        ):
            raise ValueError("tic-tac-toe initial_cell must be null or 0..8")
        pose = validate_pose(raw["pose"], f"{context}.pieces[{index}].pose")
        pieces.append(
            {
                "id": str(raw["id"]),
                "color": color,
                "initial_cell": initial_cell,
                "pose": pose,
            }
        )
    ids = [item["id"] for item in pieces]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{context}.pieces ids must be unique")
    return {"board": board, "pieces": pieces}


def _validate_desk(
    task_id: str, value: Mapping[str, Any], context: str
) -> dict[str, Any]:
    _exact(value, {"boxes", "blocks"}, context)
    expected = _DESK_ASSETS[task_id]
    return {
        "boxes": _validate_named_assets(
            value["boxes"],
            expected["boxes"],
            kind_key="size",
            context=f"{context}.boxes",
            planar=True,
        ),
        "blocks": _validate_named_assets(
            value["blocks"],
            expected["blocks"],
            kind_key="shape",
            context=f"{context}.blocks",
            planar=False,
        ),
    }


def _validate_toaster(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    _exact(value, {"toaster", "front_box", "rear_box", "breads", "mechanisms"}, context)
    result: dict[str, Any] = {}
    for field in ("toaster", "front_box", "rear_box"):
        pose = validate_pose(value[field], f"{context}.{field}")
        yaw_from_pose(pose, f"{context}.{field}")
        result[field] = pose
    breads_raw = value["breads"]
    if not isinstance(breads_raw, list) or len(breads_raw) != 2:
        raise ValueError(f"{context}.breads must contain exactly two slices")
    breads = []
    for index, item in enumerate(breads_raw):
        raw = _mapping(item, f"{context}.breads[{index}]")
        _exact(raw, {"id", "model_id", "pose"}, f"{context}.breads[{index}]")
        model_id = str(raw["model_id"])
        if model_id not in {"left", "right"}:
            raise ValueError("toaster bread model_id must be left or right")
        breads.append(
            {
                "id": str(raw["id"]),
                "model_id": model_id,
                "pose": validate_pose(raw["pose"], f"{context}.breads[{index}].pose"),
            }
        )
    if len({item["id"] for item in breads}) != 2 or {
        item["model_id"] for item in breads
    } != {"left", "right"}:
        raise ValueError("toaster bread ids and model_ids must be unique")
    mechanisms = _mapping(value["mechanisms"], f"{context}.mechanisms")
    _exact(mechanisms, {"switch", "slider"}, f"{context}.mechanisms")
    if mechanisms["switch"] not in {"black", "white"}:
        raise ValueError("toaster switch must be black or white")
    if mechanisms["slider"] not in {"up", "down"}:
        raise ValueError("toaster slider must be up or down")
    result["breads"] = breads
    result["mechanisms"] = dict(mechanisms)
    return result


def _validate_microwave(value: Mapping[str, Any], context: str) -> dict[str, Any]:
    _exact(value, {"microwave", "tiramisu", "mechanisms"}, context)
    microwave = validate_pose(value["microwave"], f"{context}.microwave")
    yaw_from_pose(microwave, f"{context}.microwave")
    mechanisms = _mapping(value["mechanisms"], f"{context}.mechanisms")
    _exact(
        mechanisms,
        {"door_angle_rad", "drawer_extension_m", "knob_angle_rad"},
        f"{context}.mechanisms",
    )
    normalized_mechanisms = {key: float(value) for key, value in mechanisms.items()}
    if not all(math.isfinite(item) for item in normalized_mechanisms.values()):
        raise ValueError(f"{context}.mechanisms must be finite")
    return {
        "microwave": microwave,
        "tiramisu": validate_pose(value["tiramisu"], f"{context}.tiramisu"),
        "mechanisms": normalized_mechanisms,
    }


def _reject_seed_fields(value: object, path: str = "layout") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if "seed" in str(key).lower():
                raise ValueError(
                    f"PBench explicit layouts cannot contain seed field {path}.{key}"
                )
            _reject_seed_fields(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_seed_fields(child, f"{path}[{index}]")


def validate_layouts(
    value: object,
    selected: Sequence[tuple[str, int]],
) -> dict[str, Any]:
    raw = _mapping(value, "PBench layouts")
    _exact(raw, {"schema", "suite_id", "trials"}, "PBench layouts")
    if raw["schema"] != LAYOUT_SCHEMA or raw["suite_id"] != SUITE_ID:
        raise ValueError(f"layout file must use {LAYOUT_SCHEMA} for {SUITE_ID}")
    _reject_seed_fields(raw)
    trials = _mapping(raw["trials"], "PBench layouts.trials")
    normalized: dict[str, dict[str, Any]] = {}
    missing = []
    for task_id, round_id in selected:
        task_layouts = trials.get(task_id)
        round_layout = (
            task_layouts.get(str(round_id))
            if isinstance(task_layouts, Mapping)
            else None
        )
        if round_layout is None:
            missing.append(f"{task_id}/round{round_id}")
            continue
        context = f"PBench layouts.trials.{task_id}.{round_id}"
        layout = _mapping(round_layout, context)
        if task_id == "1-1":
            validated = _validate_tic_tac_toe(layout, context)
        elif task_id in _DESK_ASSETS:
            validated = _validate_desk(task_id, layout, context)
        elif task_id.startswith("2-"):
            validated = _validate_toaster(layout, context)
        else:
            validated = _validate_microwave(layout, context)
        body_targets = {
            str(node["target"])
            for prompt in rule_for(task_id, round_id)["prompts"]
            for node in prompt["nodes"]
            if node["kind"] in {"grasp", "place", "remain_on_desk"}
            and not str(node["target"]).startswith("__bound_")
        }
        available = (
            {item["id"] for item in validated["pieces"]}
            if task_id == "1-1"
            else {
                item["id"]
                for item in validated.get("blocks", validated.get("breads", []))
            }
        )
        if task_id.startswith("3-"):
            available = {"tiramisu"}
        if not body_targets <= available:
            raise ValueError(
                f"{context} is missing scored objects {sorted(body_targets - available)}"
            )
        if task_id == "1-1":
            active_id = next(iter(body_targets))
            by_id = {item["id"]: item for item in validated["pieces"]}
            active = by_id[active_id]
            occupied = [
                item["initial_cell"]
                for item in validated["pieces"]
                if item["initial_cell"] is not None
            ]
            destination = next(
                int(node["destination"])
                for prompt in rule_for(task_id, round_id)["prompts"]
                for node in prompt["nodes"]
                if node["kind"] == "place"
            )
            if active["initial_cell"] is not None:
                raise ValueError(f"{context} active piece must have initial_cell=null")
            if active["color"] != active_id.removesuffix("_piece"):
                raise ValueError(f"{context} active piece color does not match its id")
            if len(occupied) != len(set(occupied)) or destination in occupied:
                raise ValueError(
                    f"{context} preplaced cells must be unique and leave the target empty"
                )
        if task_id.startswith("2-") and validated["mechanisms"] != {
            "switch": "white",
            "slider": "up",
        }:
            raise ValueError(f"{context} must start with white switch and slider up")
        if task_id.startswith("2-"):
            expected_breads = {
                "2-1": {"bread_front", "bread_left_slot"},
                "2-2": {"bread_left_slot", "bread_right_slot"},
                "2-3": {"bread_front", "bread_rear"},
            }[task_id]
            if available != expected_breads:
                raise ValueError(
                    f"{context} bread ids must be exactly {sorted(expected_breads)}"
                )
        if task_id.startswith("3-"):
            mechanisms = validated["mechanisms"]
            door_open = mechanisms["door_angle_rad"] >= math.radians(70.0)
            door_closed = mechanisms["door_angle_rad"] <= math.radians(5.0)
            drawer_closed = mechanisms["drawer_extension_m"] <= 0.010
            knob_left = mechanisms["knob_angle_rad"] <= math.radians(-80.0)
            expected_door = "open" if task_id == "3-3" else "closed"
            door_valid = door_open if task_id == "3-3" else door_closed
            if not drawer_closed or not knob_left or not door_valid:
                raise ValueError(
                    f"{context} must start with drawer closed, knob left, and door {expected_door}"
                )
        normalized.setdefault(task_id, {})[str(round_id)] = validated
    if missing:
        raise ValueError(
            f"layout file is incomplete for selected trials: {', '.join(missing)}"
        )
    return {"schema": LAYOUT_SCHEMA, "suite_id": SUITE_ID, "trials": normalized}


def load_layouts(path: Path, selected: Sequence[tuple[str, int]]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return validate_layouts(json.loads(path.read_text(encoding="utf-8")), selected)


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()


__all__ = [
    "LAYOUT_SCHEMA",
    "canonical_sha256",
    "load_layouts",
    "selected_trials",
    "validate_layouts",
    "validate_pose",
    "yaw_from_pose",
]
