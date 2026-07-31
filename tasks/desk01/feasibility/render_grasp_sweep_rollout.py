"""Render one recorded grasp-sweep pose as a three-camera review video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import mujoco  # noqa: E402

from so101_nexus_core.visualization import (  # noqa: E402
    CameraView,
    compose_frame,
    save_frame_grid,
    save_video,
)
from tasks.common.scene_base import TaskCameraRenderer  # noqa: E402
from tasks.desk01.expert.executor import ExecutionConfig  # noqa: E402
from tasks.desk01.feasibility.probe_single_grasp_sweep import (  # noqa: E402
    _execute_pick_cycle,
    _load_calibration,
    _plan_pick_cycle_candidates,
    _reset_and_settle,
    make_single_block_env,
)


def _selected_row(
    path: Path,
    shape: str,
    cell: str,
    proposal_index: int,
) -> dict:
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            row.get("shape") == shape
            and row.get("cell") == cell
            and row.get("proposal_index") == proposal_index
        ):
            return row
    raise ValueError(
        f"no rollout for shape={shape}, cell={cell}, "
        f"proposal_index={proposal_index}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--candidate-profile",
        choices=("production", "expanded_v2"),
        default="expanded_v2",
    )
    parser.add_argument("--shape", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--proposal-index", type=int, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="plan the full expanded library used by all-candidate probes",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-every", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.capture_every <= 0:
        raise SystemExit("--capture-every must be positive")
    if args.rank <= 0:
        raise SystemExit("--rank must be positive")
    row = _selected_row(
        args.rollouts,
        args.shape,
        args.cell,
        args.proposal_index,
    )
    if not row.get("candidate_attempts"):
        raise SystemExit("selected rollout has no executable candidate")
    calibration = (
        None
        if args.calibration is None
        else _load_calibration(args.calibration)
    )
    if (
        args.candidate_profile == "expanded_v2"
        and calibration is None
        and not args.all_candidates
    ):
        raise SystemExit(
            "--calibration is required for promoted expanded_v2 candidates"
        )
    if len(row["candidate_attempts"]) < args.rank:
        raise SystemExit(
            f"selected rollout has no candidate at rank {args.rank}"
        )
    expected_candidate = row["candidate_attempts"][args.rank - 1][
        "candidate_id"
    ]
    center_xy = tuple(row["center_xy_m"])
    yaw = float(row["yaw_rad"])

    planning_env = make_single_block_env(args.shape, center_xy, yaw)
    try:
        _reset_and_settle(planning_env, settle_frames=25)
        plans, _ = _plan_pick_cycle_candidates(
            planning_env,
            profile=args.candidate_profile,
            cell=args.cell,
            calibration=calibration,
            allowed_candidate_ids=(
                None
                if args.all_candidates or calibration is None
                else set(
                    calibration["by_shape"][args.shape][
                        "promoted_candidate_ids"
                    ]
                )
            ),
            max_feasible_plans=None if args.all_candidates else args.rank,
        )
    finally:
        planning_env.close()
    if (
        len(plans) < args.rank
        or plans[args.rank - 1].grasp.candidate_id != expected_candidate
    ):
        actual = (
            None
            if len(plans) < args.rank
            else plans[args.rank - 1].grasp.candidate_id
        )
        raise RuntimeError(
            f"candidate mismatch: expected {expected_candidate}, got {actual}"
        )

    rollout_env = make_single_block_env(args.shape, center_xy, yaw)
    renderer = TaskCameraRenderer(rollout_env.model)
    frames = []
    capture_index = 0

    def capture(data: mujoco.MjData, stage: str) -> None:
        nonlocal capture_index
        capture_index += 1
        if capture_index % args.capture_every:
            return
        images = renderer.render(data)
        frames.append(
            compose_frame(
                [
                    CameraView(f"wrist | {stage}", images["wrist_camera"]),
                    CameraView("left_rear", images["overhead_left_camera"]),
                    CameraView("right_rear", images["overhead_right_camera"]),
                ],
                tile_w=324,
                tile_h=240,
            )
        )

    try:
        result = _execute_pick_cycle(
            rollout_env,
            plans[args.rank - 1],
            settle_frames=25,
            close_squeeze_pct=ExecutionConfig.close_squeeze_pct,
            frame_callback=capture,
        )
    finally:
        renderer.close()
        rollout_env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_video(frames, str(args.output), fps=25)
    save_frame_grid(
        frames,
        str(args.output.with_suffix(".contact_sheet.png")),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_rollout": str(args.rollouts),
                "shape": args.shape,
                "cell": args.cell,
                "proposal_index": args.proposal_index,
                "rank": args.rank,
                "expected_candidate": expected_candidate,
                "frame_count": len(frames),
                "result": result,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "frames": len(frames),
                "candidate": expected_candidate,
                "retention_success": result["retention_success"],
                "failure_stage": result["failure_stage"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
