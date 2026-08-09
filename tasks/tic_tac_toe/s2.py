"""S2 automatic validation and human-review evidence for tic-tac-toe v1."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import imageio
import imageio_ffmpeg
import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import (
    BOARD_EXTENT_M,
    BOARD_FLOOR_M,
    BOARD_WALL_HEIGHT_M,
    CELL_INNER_HALF_M,
    CUBE_EXTENT_M,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, TaskCameraRenderer
from tasks.tic_tac_toe.environment import TicTacToeEnv, make_env
from tasks.tic_tac_toe.expert.probe import (
    CELL_PLACE_PINCH_AXIS_DEG,
    CELL_TARGET_OFFSET_LOCAL_M,
    CENTERED_RETURN_BLOCKING_CELLS,
    CENTERED_RETURN_CELLS,
    PLACE_PINCH_AXIS_DEG,
    RELEASE_GRIPPER_PCT,
    RETURN_CLEARANCE_FIXED_PAD_Z_M,
    RETURN_CLEARANCE_MINIMUM_FRAMES,
    RETURN_HOME_MINIMUM_FRAMES,
    RETURN_MAX_JOINT_DELTA_PER_FRAME_RAD,
    RETURN_TRANSIT_FIXED_PAD_M,
    RETURN_TRANSIT_MINIMUM_FRAMES,
    execute_pick_place,
)
from tasks.tic_tac_toe.expert.quality import (
    MAXIMUM_GRIPPER_PENETRATION_M,
    MINIMUM_ACQUISITION_FORCE_N,
    MINIMUM_CONTACT_NORMAL_ALIGNMENT,
    MINIMUM_INITIAL_CONTACT_FORCE_N,
    PRE_RELEASE_LOSS_GAP_FRAMES,
)
from tasks.tic_tac_toe.layout import (
    CELL_SUCCESS_MARGIN_M,
    PLACED_PIECE_JITTER_M,
    V1_ACTIVE_CENTER_XY_M,
    V1_BOARD_CENTER_XY_M,
    board_to_world_xy,
    cell_world_center,
    instantiate_state,
    representative_state_for_cell,
    representative_states_by_stratum,
    state_by_id,
)
from tasks.tic_tac_toe.validation import DEFAULT_SETTLE_STEPS, validate_instance_physics

STATIC_VIDEO_FRAMES = 25
S2_LAYOUT_SEED_BASE = 42_000
NEGATIVE_STATE_ID = "white_n1_beeeeeeee"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _video_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _record_static_video(env: TicTacToeEnv, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    renderer = TaskCameraRenderer(env.model)
    writer = imageio.get_writer(path, fps=25, codec="libx264", quality=7)
    try:
        for _ in range(STATIC_VIDEO_FRAMES):
            images = renderer.render(env.data)
            writer.append_data(
                np.hstack(
                    [
                        images["wrist_camera"],
                        images["overhead_left_camera"],
                        images["overhead_right_camera"],
                    ]
                )
            )
    finally:
        writer.close()
        renderer.close()
    return STATIC_VIDEO_FRAMES


def _set_piece_pose(
    env: TicTacToeEnv,
    body_name: str,
    center_m: np.ndarray,
) -> None:
    joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_free"
    )
    qadr = int(env.model.jnt_qposadr[joint])
    dadr = int(env.model.jnt_dofadr[joint])
    env.data.qpos[qadr : qadr + 3] = np.asarray(center_m, dtype=float)
    env.data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    env.data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _negative_cases(output_dir: Path) -> list[dict[str, Any]]:
    spec = state_by_id(NEGATIVE_STATE_ID)
    cases: list[tuple[str, str]] = [
        ("wrong_empty_cell", "wrong_empty_cell"),
        ("occupied_cell", "occupied_cell"),
        ("cell_boundary", "cell_boundary_or_off_board"),
        ("old_piece_moved", "board_state_changed"),
    ]
    results = []
    for index, (case_name, expected_reason) in enumerate(cases):
        env = make_env(spec, layout_seed=S2_LAYOUT_SEED_BASE + 100 + index)
        try:
            for _ in range(50):
                mujoco.mj_step(env.model, env.data)
            active = env.instance.active_piece.name
            if case_name == "wrong_empty_cell":
                center = cell_world_center(env.instance.board, 1)
                center[2] -= 0.001
                _set_piece_pose(env, active, center)
            elif case_name == "occupied_cell":
                occupied = env.instance.placed_pieces[0]
                old_center = np.asarray(occupied.center_m, dtype=float)
                _set_piece_pose(
                    env,
                    active,
                    old_center + np.array([0.0, 0.0, CUBE_EXTENT_M - 0.001]),
                )
            elif case_name == "cell_boundary":
                boundary_xy = board_to_world_xy(
                    env.instance.board, np.array([-0.03275, 0.0])
                )
                _set_piece_pose(
                    env,
                    active,
                    np.array(
                        [
                            *boundary_xy,
                            BOARD_FLOOR_M + CUBE_EXTENT_M / 2.0 - 0.001,
                        ]
                    ),
                )
            else:
                active_center = cell_world_center(
                    env.instance.board, spec["optimal_cell"]
                )
                active_center[2] -= 0.001
                _set_piece_pose(
                    env,
                    active,
                    active_center,
                )
                old = env.instance.placed_pieces[0]
                old_center = cell_world_center(env.instance.board, 1)
                old_center[2] -= 0.001
                _set_piece_pose(
                    env,
                    old.name,
                    old_center,
                )
            evaluation = env.evaluate()
            video_path = output_dir / "videos" / "negative" / f"{case_name}.mp4"
            frames = _record_static_video(env, video_path)
            passed = bool(
                evaluation["failure_reason"] == expected_reason
                and not evaluation["task_success"]
                and (
                    evaluation["placement_success"]
                    if case_name == "wrong_empty_cell"
                    else not evaluation["placement_success"]
                )
            )
            results.append(
                {
                    "kind": "negative_case",
                    "case": case_name,
                    "passed": passed,
                    "expected_failure_reason": expected_reason,
                    "evaluation": evaluation,
                    "video": str(video_path.relative_to(output_dir)),
                    "video_frames": frames,
                }
            )
        finally:
            env.close()
    return results


def _reachability_checks(output_dir: Path) -> list[dict[str, Any]]:
    results = []
    for cell in range(9):
        spec = representative_state_for_cell(cell)
        attempts = []
        selected = None
        for grasp_axis in ("x", "y"):
            env = make_env(spec, layout_seed=S2_LAYOUT_SEED_BASE + cell)
            try:
                video_path = (
                    output_dir
                    / "videos"
                    / "reachability"
                    / f"cell_{cell}_{grasp_axis}.mp4"
                )
                result = execute_pick_place(
                    env,
                    grasp_axis=grasp_axis,
                    output_path=video_path,
                )
                result["video"] = str(video_path.relative_to(output_dir))
                attempts.append(result)
                if result["success"]:
                    selected = grasp_axis
                    break
            finally:
                env.close()
        passed = selected is not None
        results.append(
            {
                "kind": "cell_reachability",
                "cell": cell,
                "state_id": spec["state_id"],
                "bucket_id": spec["bucket_id"],
                "tactic": spec["tactic"],
                "passed": passed,
                "selected_grasp_axis": selected,
                "attempts": attempts,
            }
        )
    return results


def _y_candidate_check(output_dir: Path) -> dict[str, Any]:
    spec = representative_state_for_cell(4)
    env = make_env(spec, layout_seed=S2_LAYOUT_SEED_BASE + 999)
    try:
        video_path = output_dir / "videos" / "candidate" / "y_grasp_center.mp4"
        result = execute_pick_place(env, grasp_axis="y", output_path=video_path)
        result["video"] = str(video_path.relative_to(output_dir))
        return {
            "kind": "y_grasp_candidate",
            "passed": bool(result["success"]),
            "state_id": spec["state_id"],
            "result": result,
        }
    finally:
        env.close()


def _stratum_checks(
    output_dir: Path,
    *,
    settle_steps: int,
) -> list[dict[str, Any]]:
    results = []
    for index, spec in enumerate(representative_states_by_stratum()):
        seed = S2_LAYOUT_SEED_BASE + 1_000 + index
        instance = instantiate_state(spec, seed)
        physics = validate_instance_physics(instance, settle_steps=settle_steps)
        env = make_env(instance)
        try:
            for _ in range(settle_steps):
                mujoco.mj_step(env.model, env.data)
            video_path = (
                output_dir
                / "videos"
                / "strata"
                / f"{spec['bucket_id']}_{spec['tactic']}.mp4"
            )
            frames = _record_static_video(env, video_path)
        finally:
            env.close()
        results.append(
            {
                "kind": "stratum_initial_state",
                "state_id": spec["state_id"],
                "bucket_id": spec["bucket_id"],
                "tactic": spec["tactic"],
                "occupied_count": spec["occupied_count"],
                "layout_seed": seed,
                "passed": physics.passed,
                "physics": physics.to_dict(),
                "video": str(video_path.relative_to(output_dir)),
                "video_frames": frames,
            }
        )
    return results


def _config_snapshot(settle_steps: int) -> dict[str, Any]:
    return {
        "task": "tic_tac_toe",
        "scene_version": "v1_fixed",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "board": {
            "center_xy_m": list(V1_BOARD_CENTER_XY_M),
            "extent_m": BOARD_EXTENT_M,
            "floor_m": BOARD_FLOOR_M,
            "wall_height_m": BOARD_WALL_HEIGHT_M,
            "cell_inner_half_m": CELL_INNER_HALF_M,
        },
        "pieces": {
            "cube_extent_m": CUBE_EXTENT_M,
            "active_center_xy_m": list(V1_ACTIVE_CENTER_XY_M),
            "preplaced_jitter_each_axis_m": PLACED_PIECE_JITTER_M,
            "success_wall_margin_m": CELL_SUCCESS_MARGIN_M,
        },
        "expert": {
            "default_place_pinch_axis_deg": PLACE_PINCH_AXIS_DEG,
            "cell_place_pinch_axis_deg": CELL_PLACE_PINCH_AXIS_DEG,
            "cell_target_offset_local_m": CELL_TARGET_OFFSET_LOCAL_M,
            "release_gripper_pct": RELEASE_GRIPPER_PCT,
            "return_policy": {
                "default": "direct_after_vertical_retreat",
                "centered_clearance_cells": sorted(CENTERED_RETURN_CELLS),
                "centered_clearance_blocking_cells": sorted(
                    CENTERED_RETURN_BLOCKING_CELLS
                ),
                "centered_clearance_gripper": "close_at_transit_before_home_motion",
                "clearance_fixed_pad_z_m": RETURN_CLEARANCE_FIXED_PAD_Z_M,
                "transit_fixed_pad_m": list(RETURN_TRANSIT_FIXED_PAD_M),
                "maximum_joint_delta_per_frame_rad": (
                    RETURN_MAX_JOINT_DELTA_PER_FRAME_RAD
                ),
                "minimum_segment_frames": {
                    "clearance": RETURN_CLEARANCE_MINIMUM_FRAMES,
                    "transit": RETURN_TRANSIT_MINIMUM_FRAMES,
                    "home": RETURN_HOME_MINIMUM_FRAMES,
                },
            },
            "minimum_initial_contact_force_n": MINIMUM_INITIAL_CONTACT_FORCE_N,
            "minimum_acquisition_force_n": MINIMUM_ACQUISITION_FORCE_N,
            "minimum_contact_normal_alignment": MINIMUM_CONTACT_NORMAL_ALIGNMENT,
            "maximum_gripper_penetration_m": MAXIMUM_GRIPPER_PENETRATION_M,
            "pre_release_loss_gap_frames": PRE_RELEASE_LOSS_GAP_FRAMES,
        },
        "robot_initial_qpos_rad": ROBOT_INITIAL_QPOS_RAD.tolist(),
        "settle_steps": settle_steps,
        "layout_seed_base": S2_LAYOUT_SEED_BASE,
    }


def _video_index(output_dir: Path) -> list[dict[str, Any]]:
    result = []
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for path in sorted((output_dir / "videos").rglob("*.mp4")):
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        result.append(
            {
                "path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": _video_sha256(path),
                "decode_ok": decoded.returncode == 0,
                "decode_error": decoded.stderr.strip() or None,
            }
        )
    return result


def run_s2_validation(
    output_dir: Path,
    *,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"S2 output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _config_snapshot(settle_steps)
    _write_json(output_dir / "config_snapshot.json", config)

    results_path = output_dir / "s2_results.jsonl"
    strata = _stratum_checks(output_dir, settle_steps=settle_steps)
    for row in strata:
        _append_jsonl(results_path, row)
    reachability = _reachability_checks(output_dir)
    for row in reachability:
        _append_jsonl(results_path, row)
    y_candidate = _y_candidate_check(output_dir)
    _append_jsonl(results_path, y_candidate)
    negatives = _negative_cases(output_dir)
    for row in negatives:
        _append_jsonl(results_path, row)

    videos = _video_index(output_dir)
    _write_json(output_dir / "video_checksums.json", videos)
    automatic_passed = bool(
        len(strata) == 18
        and all(row["passed"] for row in strata)
        and len(reachability) == 9
        and all(row["passed"] for row in reachability)
        and y_candidate["passed"]
        and all(row["passed"] for row in negatives)
        and len(videos) >= 32
        and all(row["bytes"] > 0 and row["decode_ok"] for row in videos)
    )
    report = {
        "task": "tic_tac_toe",
        "stage": "S2_v1_scene_and_reachability",
        "automatic_checks_passed": automatic_passed,
        "manual_approval": {
            "required": True,
            "status": "pending",
            "next_stage": "v1_20_episode_pilot",
        },
        "next_stage_allowed": False,
        "counts": {
            "strata_passed": sum(row["passed"] for row in strata),
            "strata_total": len(strata),
            "cells_passed": sum(row["passed"] for row in reachability),
            "cells_total": len(reachability),
            "negative_cases_passed": sum(row["passed"] for row in negatives),
            "negative_cases_total": len(negatives),
            "videos": len(videos),
            "videos_decoded": sum(row["decode_ok"] for row in videos),
        },
        "failed_checks": [
            {"kind": row["kind"], "id": row.get("cell", row.get("case", row.get("state_id")))}
            for row in [*strata, *reachability, y_candidate, *negatives]
            if not row["passed"]
        ],
        "evidence": {
            "config_snapshot": "config_snapshot.json",
            "structured_log": "s2_results.jsonl",
            "video_index_and_checksums": "video_checksums.json",
        },
    }
    _write_json(output_dir / "validation_report.json", report)
    return report


__all__ = ["run_s2_validation"]
