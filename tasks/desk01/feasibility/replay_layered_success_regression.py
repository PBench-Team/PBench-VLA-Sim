"""Replay a historical desk01 plan under the layered success criteria."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.expert.executor import execute_episode_plan  # noqa: E402
from tasks.desk01.layout import SceneInstance  # noqa: E402
from tasks.desk01.planning import (  # noqa: E402
    EpisodePlan,
    GraspCandidate,
    JointWaypoint,
    ObjectPlan,
    PlacementCandidate,
)
from tasks.desk01.scene import get_scene, make_env  # noqa: E402


def _placement(raw: dict[str, Any]) -> PlacementCandidate:
    return PlacementCandidate(
        block_id=str(raw["block_id"]),
        target_box_id=str(raw["target_box_id"]),
        center_m=tuple(float(value) for value in raw["center_m"]),
        yaw_rad=float(raw["yaw_rad"]),
    )


def _grasp(raw: dict[str, Any]) -> GraspCandidate:
    return GraspCandidate(
        block_id=str(raw["block_id"]),
        shape=str(raw["shape"]),
        candidate_id=str(raw["candidate_id"]),
        local_point_m=tuple(float(value) for value in raw["local_point_m"]),
        local_pinch_axis=tuple(
            float(value) for value in raw["local_pinch_axis"]
        ),
        world_point_m=tuple(float(value) for value in raw["world_point_m"]),
        world_pinch_axis=tuple(
            float(value) for value in raw["world_pinch_axis"]
        ),
        required_opening_m=float(raw["required_opening_m"]),
    )


def _waypoint(raw: dict[str, Any]) -> JointWaypoint:
    return JointWaypoint(
        stage=str(raw["stage"]),
        qpos_rad=tuple(float(value) for value in raw["qpos_rad"]),
    )


def _object_plan(raw: dict[str, Any]) -> ObjectPlan:
    return ObjectPlan(
        block_id=str(raw["block_id"]),
        target_box_id=str(raw["target_box_id"]),
        grasp=_grasp(raw["grasp"]),
        placement=_placement(raw["placement"]),
        waypoints=tuple(_waypoint(item) for item in raw["waypoints"]),
        joint_path_length=float(raw["joint_path_length"]),
        grasp_success_probability=float(
            raw.get("grasp_success_probability", 0.5)
        ),
        grasp_reliability_attempts=int(
            raw.get("grasp_reliability_attempts", 0)
        ),
        grasp_reliability_source=str(
            raw.get("grasp_reliability_source", "historical")
        ),
    )


def _episode_plan(raw: dict[str, Any]) -> EpisodePlan:
    return EpisodePlan(
        object_plans=tuple(
            _object_plan(item) for item in raw["object_plans"]
        ),
        placement_targets={
            block_id: _placement(item)
            for block_id, item in raw["placement_targets"].items()
        },
        total_joint_path_length=float(raw["total_joint_path_length"]),
        explored_order_states=int(raw["explored_order_states"]),
        placement_option_index=int(raw.get("placement_option_index", 0)),
        estimated_grasp_success_probability=float(
            raw.get("estimated_grasp_success_probability", 1.0)
        ),
        final_waypoints=tuple(
            _waypoint(item) for item in raw.get("final_waypoints", ())
        ),
    )


def _trial_payload(row: dict[str, Any]) -> dict[str, Any]:
    trial = row.get("trial", row)
    return trial.get("prepared", trial)


def replay_row(path: Path, line_index: int) -> dict[str, Any]:
    rows = path.read_text().splitlines()
    if not 0 <= line_index < len(rows):
        raise IndexError(
            f"line index {line_index} outside 0..{len(rows) - 1}"
        )
    historical = json.loads(rows[line_index])
    payload = _trial_payload(historical)
    instance = SceneInstance.from_dict(payload["instance"])
    scene = get_scene(instance.scene_id)
    if instance.task_index is None:
        raise ValueError("historical instance has no task_index")
    targets = scene["tasks"][instance.task_index]["targets"]
    plan = _episode_plan(payload["plan"])
    env = make_env(instance)
    try:
        execution = execute_episode_plan(env, targets, plan)
    finally:
        env.close()
    return {
        "source": str(path),
        "line_index": line_index,
        "historical_success": historical.get("success"),
        "historical_reject_reason": historical.get("reject_reason"),
        "scene_id": instance.scene_id,
        "task_index": instance.task_index,
        "layout_seed": instance.layout_seed,
        "execution": execution.to_dict(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--line-index", type=int, required=True)
    parser.add_argument(
        "--expect",
        choices=("episode_success", "pre_release_loss"),
        required=True,
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = replay_row(args.input, args.line_index)
    execution = result["execution"]
    passed = (
        bool(execution["episode_success"])
        if args.expect == "episode_success"
        else bool(execution["pre_release_loss"])
    )
    result["expectation"] = args.expect
    result["regression_passed"] = passed
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    if not passed:
        raise SystemExit(f"regression failed: expected {args.expect}")


if __name__ == "__main__":
    main()
