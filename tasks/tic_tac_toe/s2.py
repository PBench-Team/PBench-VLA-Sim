"""Automatic scene, reachability, and success validation for tic-tac-toe."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio
import imageio_ffmpeg
import mujoco
import numpy as np

from tasks.assets.tic_tac_toe.model import (
    BOARD_FLOOR_M,
    CUBE_EXTENT_M,
    PieceInstance,
)
from tasks.common.cadence import BASE_CONTROL_HZ
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD, TaskCameraRenderer
from tasks.tic_tac_toe.environment import TicTacToeEnv, make_env
from tasks.tic_tac_toe.expert.planning import plan_instance, resolve_expert_plan
from tasks.tic_tac_toe.expert.probe import execute_pick_place
from tasks.tic_tac_toe.layout import (
    ACTIVE_YAW_RANGE_RAD,
    PIECE_CENTER_Z_ON_TABLE_M,
    SAMPLING_MODE,
    TicTacToeInstance,
    active_zone,
    active_zone_bounds,
    board_to_world_xy,
    cell_local_bounds,
    cell_world_center,
    instantiate_state,
    representative_state_for_cell,
    scene_config,
    scene_config_sha256,
    state_by_id,
)
from tasks.tic_tac_toe.split import (
    board_position,
    load_split_manifest,
    production_rows,
)
from tasks.tic_tac_toe.validation import DEFAULT_SETTLE_STEPS, validate_instance_physics

STATIC_VIDEO_FRAMES = BASE_CONTROL_HZ  # one second
NEGATIVE_STATE_ID = "white_n1_beeeeeeee"
TARGET_ZONES = ("left", "right")
TARGET_CELLS = tuple(range(9))
BOARD_POSITIONS = ("left_rear", "right_rear")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _planning_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "accepted": report.get("accepted"),
        "reason": report.get("reason"),
        "sampling_attempt": report.get("sampling_attempt"),
        "pick_feasible": report.get("pick_feasible"),
        "place_feasible": report.get("place_feasible"),
        "selected_candidates": report.get("selected_candidates", []),
        "rejected_sampling_attempts": report.get("rejected_sampling_attempts", []),
    }


def _validate_production_row(
    payload: tuple[int, dict[str, Any], int],
) -> dict[str, Any]:
    selection_index, schedule_row, settle_steps = payload
    try:
        resolved = resolve_expert_plan(
            schedule_row["state_id"],
            int(schedule_row["layout_seed"]),
        )
        reproduced = instantiate_state(
            schedule_row["state_id"],
            int(schedule_row["layout_seed"]),
            sampling_attempt=resolved.instance.sampling_attempt,
        )
        physics = validate_instance_physics(
            resolved.instance,
            settle_steps=settle_steps,
        )
        passed = bool(reproduced == resolved.instance and physics.passed)
        return {
            "kind": "production_static_layout",
            "selection_index": selection_index,
            **schedule_row,
            "passed": passed,
            "initial_state": resolved.instance.to_dict(),
            "planning": _planning_summary(resolved.planning_report),
            "physics": physics.to_dict(),
        }
    except Exception as error:
        return {
            "kind": "production_static_layout",
            "selection_index": selection_index,
            **schedule_row,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _validate_production_layouts(
    split_manifest: dict[str, Any],
    *,
    settle_steps: int,
    workers: int,
) -> list[dict[str, Any]]:
    payloads = [
        (selection_index, row, settle_steps)
        for selection_index, row in enumerate(production_rows(split_manifest))
    ]
    rows = []
    if workers == 1:
        for completed, payload in enumerate(payloads, start=1):
            row = _validate_production_row(payload)
            rows.append(row)
            print(
                f"static {completed:03d}/150 selection={row['selection_index']:03d} "
                f"passed={row['passed']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_validate_production_row, row) for row in payloads
            ]
            for completed, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                rows.append(row)
                print(
                    f"static {completed:03d}/150 "
                    f"selection={row['selection_index']:03d} "
                    f"passed={row['passed']}",
                    flush=True,
                )
    rows.sort(key=lambda row: int(row["selection_index"]))
    return rows


def _target_cases(split_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    schedule = production_rows(split_manifest)
    cases = []
    for cell in TARGET_CELLS:
        desired_board_position = BOARD_POSITIONS[cell % len(BOARD_POSITIONS)]
        selection_index, row = next(
            (selection_index, row)
            for selection_index, row in enumerate(schedule)
            if int(row["optimal_cell"]) == cell
            and board_position(int(row["layout_seed"])) == desired_board_position
        )
        state = state_by_id(row["state_id"])
        cases.append(
            {
                "case_id": f"target_cell_{cell}_{desired_board_position}",
                "kind": "target_cell_dynamic",
                "selection_index": selection_index,
                "state": state,
                "instance": instantiate_state(state, int(row["layout_seed"])),
                "synthetic_boundary": False,
            }
        )
    return cases


def _synthetic_instance(
    state: dict[str, Any],
    *,
    layout_seed: int,
    zone: str,
    yaw_rad: float,
    corner: str,
) -> TicTacToeInstance:
    base = instantiate_state(state, layout_seed)
    low, high = active_zone_bounds(zone, yaw_rad, base.board)
    inset = 0.0005
    if corner == "low":
        active_xy = low + inset
    elif corner == "high":
        active_xy = high - inset
    elif corner == "center":
        active_xy = (low + high) / 2.0
    else:
        raise ValueError(f"unsupported boundary corner {corner!r}")
    active = PieceInstance(
        name="active_piece",
        side=state["side_to_move"],
        center_m=(
            float(active_xy[0]),
            float(active_xy[1]),
            PIECE_CENTER_Z_ON_TABLE_M,
        ),
        yaw_rad=yaw_rad,
    )
    return replace(
        base,
        active_piece=active,
        active_zone=zone,
        yaw_mode="randomized",
        sampling_attempt=0,
    )


def _boundary_cases(split_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    cases = []
    randomized_yaws = (
        ACTIVE_YAW_RANGE_RAD[0],
        float(np.nextafter(ACTIVE_YAW_RANGE_RAD[1], -math.inf)),
    )
    for zone_index, zone in enumerate(TARGET_ZONES):
        for yaw_index, (yaw_rad, corner) in enumerate(
            zip(randomized_yaws, ("low", "high"), strict=True)
        ):
            cell = zone_index * 3 + yaw_index
            state = representative_state_for_cell(cell)
            seed = 83_001 + 20 * zone_index + 2 * yaw_index
            instance = _synthetic_instance(
                state,
                layout_seed=seed,
                zone=zone,
                yaw_rad=yaw_rad,
                corner=corner,
            )
            cases.append(
                {
                    "case_id": f"boundary_{zone}_{corner}_yaw_{yaw_index}",
                    "kind": "boundary_yaw_dynamic",
                    "state": state,
                    "instance": instance,
                    "synthetic_boundary": True,
                }
            )
        dense_matches = [
            (selection_index, row)
            for selection_index, row in enumerate(production_rows(split_manifest))
            if active_zone(row["state_id"], int(row["layout_seed"])) == zone
        ]
        selection_index, dense_row = max(
            dense_matches,
            key=lambda item: (int(item[1]["occupied_count"]), -item[0]),
        )
        state = state_by_id(dense_row["state_id"])
        cases.append(
            {
                "case_id": f"dense_n{dense_row['occupied_count']}_{zone}",
                "kind": "dense_dynamic",
                "selection_index": selection_index,
                "state": state,
                "instance": instantiate_state(state, int(dense_row["layout_seed"])),
                "synthetic_boundary": False,
            }
        )
    return cases


def _run_dynamic_case(case: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    case = dict(case)
    if case["synthetic_boundary"]:
        case["candidates"], case["planning"] = plan_instance(case["instance"])
    else:
        resolved = resolve_expert_plan(
            case["instance"].state_id, case["instance"].layout_seed
        )
        case.update(
            instance=resolved.instance,
            candidates=resolved.candidates,
            planning=resolved.planning_report,
        )
    attempts = []
    selected_rank = None
    for rank, candidate in enumerate(case["candidates"], start=1):
        env = make_env(case["instance"])
        try:
            video_path = (
                output_dir
                / "videos"
                / "dynamic"
                / f"{case['case_id']}_attempt_{rank}_preview.mp4"
            )
            result = execute_pick_place(
                env,
                candidate=candidate,
                output_path=video_path,
                save_individual_views=True,
            )
        finally:
            env.close()
        attempts.append(result)
        if result.get("success"):
            selected_rank = rank
            break
    instance = case["instance"]
    return {
        "kind": case["kind"],
        "case_id": case["case_id"],
        "state_id": case["state"]["state_id"],
        "optimal_cell": case["state"]["optimal_cell"],
        "occupied_count": case["state"]["occupied_count"],
        "active_zone": instance.active_zone,
        "yaw_mode": instance.yaw_mode,
        "active_yaw_rad": instance.active_yaw_rad,
        "synthetic_boundary": case["synthetic_boundary"],
        "initial_state": instance.to_dict(),
        "planning": _planning_summary(case["planning"]),
        "attempts": attempts,
        "selected_rank": selected_rank,
        "passed": selected_rank is not None,
    }


def _set_piece_pose(
    env: TicTacToeEnv,
    body_name: str,
    center_m: np.ndarray,
) -> None:
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_free")
    qadr = int(env.model.jnt_qposadr[joint])
    dadr = int(env.model.jnt_dofadr[joint])
    env.data.qpos[qadr : qadr + 3] = np.asarray(center_m, dtype=float)
    env.data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    env.data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _record_static_video(env: TicTacToeEnv, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    renderer = TaskCameraRenderer(env.model)
    writer = imageio.get_writer(
        path, fps=BASE_CONTROL_HZ, codec="libx264", quality=7
    )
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


def _negative_cases(output_dir: Path) -> list[dict[str, Any]]:
    spec = state_by_id(NEGATIVE_STATE_ID)
    cases = (
        ("margin_0p6mm", None),
        ("margin_0p4mm", "cell_boundary_or_off_board"),
        ("wrong_empty_cell", "wrong_empty_cell"),
        ("wrong_far_cell", "wrong_empty_cell"),
        ("cell_boundary", "cell_boundary_or_off_board"),
        ("off_board", "cell_boundary_or_off_board"),
    )
    results = []
    for index, (case_name, expected_reason) in enumerate(cases):
        env = make_env(spec, layout_seed=85_000 + 2 * index)
        try:
            for _ in range(50):
                mujoco.mj_step(env.model, env.data)
            active = env.instance.active_piece.name
            if case_name.startswith("margin_"):
                clearance = 0.0006 if case_name == "margin_0p6mm" else 0.0004
                _, high = cell_local_bounds(spec["optimal_cell"], margin_m=0.0)
                local = np.array([high[0] - CUBE_EXTENT_M / 2.0 - clearance, 0.0])
                xy = board_to_world_xy(env.instance.board, local)
                _set_piece_pose(
                    env,
                    active,
                    np.array(
                        [
                            *xy,
                            BOARD_FLOOR_M + CUBE_EXTENT_M / 2.0 - 0.001,
                        ]
                    ),
                )
            elif case_name == "wrong_empty_cell":
                center = cell_world_center(env.instance.board, 1)
                center[2] -= 0.001
                _set_piece_pose(env, active, center)
            elif case_name == "wrong_far_cell":
                wrong = 2 if spec["optimal_cell"] != 2 else 0
                center = cell_world_center(env.instance.board, wrong)
                center[2] -= 0.001
                _set_piece_pose(env, active, center)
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
                # The settled initial active pose is already outside the board
                # and respects the color-sided graspable region.
                pass
            evaluation = env.evaluate()
            video_path = output_dir / "videos" / "negative" / f"{case_name}.mp4"
            frames = _record_static_video(env, video_path)
            expected_success = case_name == "margin_0p6mm"
            passed = bool(
                evaluation["task_success"] is expected_success
                and evaluation["failure_reason"] == expected_reason
            )
            results.append(
                {
                    "kind": "success_boundary_case",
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
                "sha256": _file_sha256(path),
                "decode_ok": decoded.returncode == 0,
                "decode_error": decoded.stderr.strip() or None,
            }
        )
    return result


def run_s2_validation(
    output_dir: Path,
    *,
    split_manifest_path: Path,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
    workers: int = 4,
) -> dict[str, Any]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"S2 output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest = load_split_manifest(split_manifest_path)
    config = {
        "task": "tic_tac_toe",
        "sampling_mode": SAMPLING_MODE,
        "scene_config": scene_config(),
        "scene_config_sha256": scene_config_sha256(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "split_manifest": str(split_manifest_path),
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "settle_steps": settle_steps,
        "static_workers": workers,
        "robot_initial_qpos_rad": ROBOT_INITIAL_QPOS_RAD.tolist(),
        "dynamic_case_count": 15,
        "negative_case_count": 6,
    }
    _write_json(output_dir / "config_snapshot.json", config)

    results_path = output_dir / "s2_results.jsonl"
    static_rows = _validate_production_layouts(
        split_manifest,
        settle_steps=settle_steps,
        workers=workers,
    )
    for row in static_rows:
        _append_jsonl(results_path, row)

    dynamic_cases = [*_target_cases(split_manifest), *_boundary_cases(split_manifest)]
    dynamic_rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_dynamic_case, case, output_dir)
            for case in dynamic_cases
        ]
        for index, future in enumerate(futures, start=1):
            row = future.result()
            dynamic_rows.append(row)
            _append_jsonl(results_path, row)
            print(
                f"dynamic {index:02d}/15 case={row['case_id']} passed={row['passed']}",
                flush=True,
            )

    negative_rows = _negative_cases(output_dir)
    for row in negative_rows:
        _append_jsonl(results_path, row)
    videos = _video_index(output_dir)
    _write_json(output_dir / "video_checksums.json", videos)

    yaw_counts = {
        mode: sum(
            row.get("initial_state", {}).get("yaw_mode") == mode for row in static_rows
        )
        for mode in ("randomized",)
    }
    zone_counts = {
        zone: sum(
            row.get("initial_state", {}).get("active_zone") == zone
            for row in static_rows
        )
        for zone in TARGET_ZONES
    }
    board_position_counts = {
        position: sum(
            row.get("initial_state", {}).get("board_position") == position
            for row in static_rows
        )
        for position in BOARD_POSITIONS
    }
    automatic_passed = bool(
        len(static_rows) == 150
        and all(row["passed"] for row in static_rows)
        and yaw_counts == {"randomized": 150}
        and all(count > 0 for count in zone_counts.values())
        and board_position_counts == {"left_rear": 100, "right_rear": 50}
        and len(dynamic_rows) == 15
        and all(row["passed"] for row in dynamic_rows)
        and len(negative_rows) == 6
        and all(row["passed"] for row in negative_rows)
        and len(videos) >= 15 * 4 + 6
        and all(row["bytes"] > 0 and row["decode_ok"] for row in videos)
    )
    report = {
        "task": "tic_tac_toe",
        "stage": f"S2_{SAMPLING_MODE}_scene_and_reachability",
        "sampling_mode": SAMPLING_MODE,
        "scene_config_sha256": scene_config_sha256(),
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "automatic_checks_passed": automatic_passed,
        "manual_review_status": "not_required",
        "next_stage_allowed": automatic_passed,
        "counts": {
            "static_passed": sum(row["passed"] for row in static_rows),
            "static_total": len(static_rows),
            "dynamic_passed": sum(row["passed"] for row in dynamic_rows),
            "dynamic_total": len(dynamic_rows),
            "negative_passed": sum(row["passed"] for row in negative_rows),
            "negative_total": len(negative_rows),
            "yaw_modes": yaw_counts,
            "active_zones": zone_counts,
            "board_positions": board_position_counts,
            "videos": len(videos),
            "videos_decoded": sum(row["decode_ok"] for row in videos),
        },
        "failed_checks": [
            {
                "kind": row["kind"],
                "id": row.get("selection_index", row.get("case_id", row.get("case"))),
                "error": row.get("error"),
            }
            for row in [*static_rows, *dynamic_rows, *negative_rows]
            if not row["passed"]
        ],
        "video_index": videos,
        "evidence": {
            "config_snapshot": "config_snapshot.json",
            "structured_log": "s2_results.jsonl",
            "video_index_and_checksums": "video_checksums.json",
        },
    }
    _write_json(output_dir / "validation_report.json", report)
    return report


__all__ = ["run_s2_validation"]
