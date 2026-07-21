"""Collect simple SO101 MuJoCo PickLift demonstrations."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

if platform.system() == "Darwin" and os.environ.get("MUJOCO_GL") == "egl":
    del os.environ["MUJOCO_GL"]

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import picklift_collection as _picklift_collection  # noqa: E402

OVERHEAD_KEY = _picklift_collection.OVERHEAD_KEY
WRIST_KEY = _picklift_collection.WRIST_KEY
ENABLED_GRASP_MODE_NAMES = _picklift_collection.ENABLED_GRASP_MODE_NAMES
GripperRange = _picklift_collection.GripperRange
GraspMode = _picklift_collection.GraspMode
LeRobotV20Writer = _picklift_collection.LeRobotV20Writer
ObjectPlacement = _picklift_collection.ObjectPlacement
PickLiftScriptedExpert = _picklift_collection.PickLiftScriptedExpert
RobotTrialConfig = _picklift_collection.RobotTrialConfig
StepRecord = _picklift_collection.StepRecord
TrialSpec = _picklift_collection.TrialSpec
collect_one_attempt = _picklift_collection.collect_one_attempt
grasp_mode_by_name = _picklift_collection.grasp_mode_by_name
gripper_percent_to_rad = _picklift_collection.gripper_percent_to_rad
gripper_rad_to_percent = _picklift_collection.gripper_rad_to_percent
make_env = _picklift_collection.make_env
qpos_rad_to_dataset_units = _picklift_collection.qpos_rad_to_dataset_units
sample_grasp_mode_name = _picklift_collection.sample_grasp_mode_name
sample_uniform = _picklift_collection.sample_uniform

__all__ = [
    "OVERHEAD_KEY",
    "WRIST_KEY",
    "ENABLED_GRASP_MODE_NAMES",
    "GripperRange",
    "GraspMode",
    "LeRobotV20Writer",
    "ObjectPlacement",
    "PickLiftScriptedExpert",
    "RobotTrialConfig",
    "StepRecord",
    "TrialSpec",
    "collect_one_attempt",
    "grasp_mode_by_name",
    "gripper_percent_to_rad",
    "gripper_rad_to_percent",
    "make_env",
    "qpos_rad_to_dataset_units",
    "sample_grasp_mode_name",
    "sample_uniform",
]

RANGE_ARG_PAIRS = (
    ("wrist-roll-rad", "wrist_roll_rad_min", "wrist_roll_rad_max"),
    (
        "open-gripper-percent",
        "open_gripper_percent_min",
        "open_gripper_percent_max",
    ),
    (
        "closed-gripper-percent",
        "closed_gripper_percent_min",
        "closed_gripper_percent_max",
    ),
    ("grasp-z-offset", "grasp_z_offset_min", "grasp_z_offset_max"),
    ("approach-z-offset", "approach_z_offset_min", "approach_z_offset_max"),
    ("lift-z-offset", "lift_z_offset_min", "lift_z_offset_max"),
)
NONNEGATIVE_ARG_NAMES = (
    "robot_init_qpos_noise",
    "contact_stop_force_threshold",
    "contact_stop_squeeze_percent",
)
POSITIVE_ARG_NAMES = ("episodes", "max_steps", "fps")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect PickLift cube demonstrations.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--debug-live-episodes", type=int, default=3)
    parser.add_argument("--spawn-min-radius", type=float, default=0.08)
    parser.add_argument("--spawn-max-radius", type=float, default=0.18)
    parser.add_argument("--spawn-angle-half-range-deg", type=float, default=120.0)
    parser.add_argument("--camera-view-mode", type=str, default="front",
                        choices=["front", "overhead"],
                        help="Third-person camera view mode: 'front' (facing the robot) or 'overhead' (top-down)")
    parser.add_argument("--robot-init-qpos-noise", type=float, default=0.0)
    parser.add_argument("--wrist-roll-rad-min", type=float, default=2.04)
    parser.add_argument("--wrist-roll-rad-max", type=float, default=2.24)
    parser.add_argument("--open-gripper-percent-min", type=float, default=35.0)
    parser.add_argument("--open-gripper-percent-max", type=float, default=45.0)
    parser.add_argument("--closed-gripper-percent-min", type=float, default=10.0)
    parser.add_argument("--closed-gripper-percent-max", type=float, default=10.0)
    parser.add_argument("--disable-contact-stop", action="store_true")
    parser.add_argument("--contact-stop-force-threshold", type=float, default=0.5)
    parser.add_argument("--contact-stop-squeeze-percent", type=float, default=0.0)
    parser.add_argument("--grasp-z-offset-min", type=float, default=-0.004)
    parser.add_argument("--grasp-z-offset-max", type=float, default=0.004)
    parser.add_argument("--approach-z-offset-min", type=float, default=0.070)
    parser.add_argument("--approach-z-offset-max", type=float, default=0.090)
    parser.add_argument("--lift-z-offset-min", type=float, default=0.100)
    parser.add_argument("--lift-z-offset-max", type=float, default=0.130)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/picklift_cube_lerobot_v2"),
    )
    parser.add_argument(
        "--save-failed-episodes",
        action="store_true",
        help="Save failed rollouts as a separate LeRobot dataset.",
    )
    parser.add_argument(
        "--failure-output-dir",
        type=Path,
        default=Path("datasets-failure/picklift_cube_lerobot_v2"),
        help="Output directory used with --save-failed-episodes.",
    )
    parser.add_argument("--no-preview-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--strict-physics",
        action="store_true",
        help="Disable assisted grasp. Current default cube physics may not produce successes.",
    )
    return parser.parse_args()


def validate_macos_viewer_invocation(args: argparse.Namespace) -> None:
    if (
        args.debug_live_episodes > 0
        and platform.system() == "Darwin"
        and "MJPYTHON_BIN" not in os.environ
    ):
        raise SystemExit(
            "MuJoCo viewer on macOS must be launched with mjpython when "
            "--debug-live-episodes > 0.\n"
            "Run:\n"
            "  uv run --package so101-nexus-mujoco mjpython "
            "data_collection/collect_picklift_dataset.py"
        )


def validate_args(args: argparse.Namespace) -> None:
    for name in POSITIVE_ARG_NAMES:
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.max_attempts < args.episodes:
        raise SystemExit("--max-attempts must be >= --episodes")
    if args.spawn_min_radius < 0:
        raise SystemExit("--spawn-min-radius must be >= 0")
    if args.spawn_max_radius <= args.spawn_min_radius:
        raise SystemExit("--spawn-max-radius must be > --spawn-min-radius")
    if not 0.0 <= args.spawn_angle_half_range_deg <= 180.0:
        raise SystemExit("--spawn-angle-half-range-deg must be in [0, 180]")
    for option_name, min_attr, max_attr in RANGE_ARG_PAIRS:
        if getattr(args, max_attr) < getattr(args, min_attr):
            raise SystemExit(f"--{option_name}-max must be >= --{option_name}-min")
    for name in NONNEGATIVE_ARG_NAMES:
        if getattr(args, name) < 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be >= 0")
    if args.save_failed_episodes:
        output_dir = args.output_dir.resolve()
        failure_output_dir = args.failure_output_dir.resolve()
        if (
            output_dir == failure_output_dir
            or output_dir in failure_output_dir.parents
            or failure_output_dir in output_dir.parents
        ):
            raise SystemExit(
                "--failure-output-dir must be separate from --output-dir "
                "and neither directory may contain the other"
            )
    validate_macos_viewer_invocation(args)


def _collect_kwargs(
    args: argparse.Namespace,
    *,
    seed: int,
    live: bool,
) -> dict[str, float | int | bool | dict]:
    env_kwargs = {
        "spawn_min_radius": args.spawn_min_radius,
        "spawn_max_radius": args.spawn_max_radius,
        "spawn_angle_half_range_deg": args.spawn_angle_half_range_deg,
        "camera_view_mode": args.camera_view_mode,
        "robot_init_qpos_noise": args.robot_init_qpos_noise,
    }
    sampling_kwargs = {
        "assisted_grasp": not args.strict_physics,
        "robot_init_qpos_noise": args.robot_init_qpos_noise,
        "wrist_roll_rad_min": args.wrist_roll_rad_min,
        "wrist_roll_rad_max": args.wrist_roll_rad_max,
        "open_gripper_percent_min": args.open_gripper_percent_min,
        "open_gripper_percent_max": args.open_gripper_percent_max,
        "closed_gripper_percent_min": args.closed_gripper_percent_min,
        "closed_gripper_percent_max": args.closed_gripper_percent_max,
        "contact_stop_enabled": not args.disable_contact_stop,
        "contact_stop_force_threshold": args.contact_stop_force_threshold,
        "contact_stop_squeeze_percent": args.contact_stop_squeeze_percent,
        "grasp_z_offset_min": args.grasp_z_offset_min,
        "grasp_z_offset_max": args.grasp_z_offset_max,
        "approach_z_offset_min": args.approach_z_offset_min,
        "approach_z_offset_max": args.approach_z_offset_max,
        "lift_z_offset_min": args.lift_z_offset_min,
        "lift_z_offset_max": args.lift_z_offset_max,
    }
    return {
        "seed": seed,
        "max_steps": args.max_steps,
        "live": live,
        "env_kwargs": env_kwargs,
        "sampling_kwargs": sampling_kwargs,
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    writer = LeRobotV20Writer(args.output_dir, fps=args.fps, overwrite=args.overwrite)
    failure_writer = None
    if args.save_failed_episodes:
        failure_writer = LeRobotV20Writer(
            args.failure_output_dir,
            fps=args.fps,
            overwrite=args.overwrite,
        )

    successes = 0
    failures = 0
    attempts = 0
    while successes < args.episodes and attempts < args.max_attempts:
        seed = args.seed + attempts
        live = successes < args.debug_live_episodes
        ok, records, trial = collect_one_attempt(**_collect_kwargs(args, seed=seed, live=live))
        attempts += 1

        if not ok:
            writer.write_trial_result(
                attempt_index=attempts,
                trial=trial,
                success=False,
                frame_count=len(records),
                reject_reason="rollout_failed",
                records=records,
            )
            if failure_writer is not None:
                failure_writer.write_trial_result(
                    attempt_index=attempts,
                    episode_index=failures,
                    trial=trial,
                    success=False,
                    frame_count=len(records),
                    reject_reason="rollout_failed",
                    records=records,
                )
                failure_writer.write_episode(
                    episode_index=failures,
                    records=records,
                    save_preview=not args.no_preview_videos,
                    task=trial.task_description,
                )
                print(
                    "saved failure "
                    f"episode={failures:06d} attempt={attempts} seed={seed} "
                    f"frames={len(records)}"
                )
                failures += 1
            else:
                print(f"discard attempt={attempts} seed={seed} frames={len(records)}")
            continue

        writer.write_trial_result(
            attempt_index=attempts,
            episode_index=successes,
            trial=trial,
            success=True,
            frame_count=len(records),
            records=records,
        )
        writer.write_episode(
            episode_index=successes,
            records=records,
            save_preview=not args.no_preview_videos,
            task=trial.task_description,
        )
        print(
            "saved "
            f"episode={successes:06d} attempt={attempts} seed={seed} frames={len(records)} "
            f"assisted={not args.strict_physics}"
        )
        successes += 1

    writer.write_metadata(total_episodes=successes)
    if failure_writer is not None and failures > 0:
        failure_writer.write_metadata(total_episodes=failures)
    if successes < args.episodes:
        raise SystemExit(
            f"Only collected {successes}/{args.episodes} successful episodes "
            f"after {attempts} attempts."
        )
    print(f"done: wrote {successes} successful episodes to {args.output_dir}")
    if failure_writer is not None:
        print(f"done: wrote {failures} failed episodes to {args.failure_output_dir}")


if __name__ == "__main__":
    main()
