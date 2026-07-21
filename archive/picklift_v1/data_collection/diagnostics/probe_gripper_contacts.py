"""Measure strict-physics PickLift contact quality across deterministic seeds."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

import so101_nexus_mujoco  # noqa: F401 - registers MuJoCo env IDs
from so101_nexus_core import CubeObject, JointPositions, PickConfig, RobotConfig

_DATA_COLLECTION_ROOT = Path(__file__).resolve().parents[1]
if str(_DATA_COLLECTION_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATA_COLLECTION_ROOT))

from picklift_collection import PickLiftScriptedExpert, RobotTrialConfig  # noqa: E402
from picklift_collection.config import REST_QPOS_RAD  # noqa: E402


@dataclass(frozen=True)
class TrialMetrics:
    seed: int
    success: bool
    contact_stop_triggered: bool
    penetration_mm: float
    max_normal_force_n: float
    close_xy_shift_mm: float
    grasp_frames: int
    invalid_grasp_frames: int
    non_grasp_contacts: tuple[str, ...]


def _make_env(*, force_limit: float) -> gym.Env:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        obs_mode="state",
        observations=[JointPositions()],
        robot=RobotConfig(grasp_force_threshold=1.0),
        robot_init_qpos_noise=0.1,
        reset_settle_frames=2,
        spawn_min_radius=0.08,
        spawn_max_radius=0.18,
        spawn_angle_half_range_deg=120.0,
        lift_threshold=0.04,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
        robot_init_qpos_noise=0.1,
    )
    model = env.unwrapped.model
    actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    model.actuator_forcerange[actuator_id] = [-force_limit, force_limit]
    return env


def _sample_robot(seed: int) -> RobotTrialConfig:
    return RobotTrialConfig.sample(
        np.random.default_rng(seed),
        assisted_grasp=False,
        robot_init_qpos_noise=0.1,
        wrist_roll_rad_min=-1.67,
        wrist_roll_rad_max=-1.47,
        open_gripper_percent_min=40.0,
        open_gripper_percent_max=55.0,
        closed_gripper_percent_min=10.0,
        closed_gripper_percent_max=10.0,
        grasp_z_offset_min=-0.004,
        grasp_z_offset_max=0.004,
        approach_z_offset_min=0.070,
        approach_z_offset_max=0.090,
        lift_z_offset_min=0.100,
        lift_z_offset_max=0.130,
        contact_stop_enabled=True,
        contact_stop_force_threshold=0.5,
        contact_stop_squeeze_percent=0.0,
    )


def _geom_label(model: mujoco.MjModel, geom_id: int) -> str:
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    body_id = int(model.geom_bodyid[geom_id])
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    return f"{body_name}/{geom_name or '<unnamed>'}"


def _contact_snapshot(env: gym.Env) -> tuple[float, float, set[str], set[str]]:
    unwrapped = env.unwrapped
    finger_sides: set[str] = set()
    non_grasp_contacts: set[str] = set()
    min_distance = 0.0
    max_force = 0.0
    force = np.zeros(6, dtype=np.float64)
    fixed_geoms = unwrapped._gripper_geom_ids
    moving_geoms = unwrapped._jaw_geom_ids

    for contact_index in range(unwrapped.data.ncon):
        contact = unwrapped.data.contact[contact_index]
        if unwrapped._obj_geom_id not in (contact.geom1, contact.geom2):
            continue
        other = int(contact.geom2 if contact.geom1 == unwrapped._obj_geom_id else contact.geom1)
        body_id = int(unwrapped.model.geom_bodyid[other])
        body_name = mujoco.mj_id2name(
            unwrapped.model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
        )
        if other in fixed_geoms or other in moving_geoms:
            min_distance = min(min_distance, float(contact.dist))
            mujoco.mj_contactForce(unwrapped.model, unwrapped.data, contact_index, force)
            normal_force = abs(float(force[0]))
            max_force = max(max_force, normal_force)
            if normal_force >= unwrapped.config.robot.grasp_force_threshold:
                finger_sides.add("static" if other in fixed_geoms else "moving")
            continue

        if body_name in {"gripper", "moving_jaw_so101_v1"}:
            non_grasp_contacts.add(_geom_label(unwrapped.model, other))
    return min_distance, max_force, finger_sides, non_grasp_contacts


def run_trial(seed: int, *, max_steps: int, force_limit: float) -> TrialMetrics:
    env = _make_env(force_limit=force_limit)
    robot = _sample_robot(seed)
    expert = PickLiftScriptedExpert(max_steps=max_steps, robot=robot)
    try:
        env.reset(seed=seed)
        if float(env.unwrapped._get_tcp_pose()[2]) < 0.02:
            env.reset(seed=seed, options={"init_qpos": REST_QPOS_RAD})
        expert.reset(env)

        penetration = 0.0
        max_force = 0.0
        grasp_frames = 0
        invalid_grasp_frames = 0
        non_grasp_contacts: set[str] = set()
        close_start: np.ndarray | None = None
        close_end: np.ndarray | None = None
        success = False
        total_steps = min(max_steps, sum(rule.duration for rule in expert.motion_rules))

        for step_index in range(total_steps):
            stage, action = expert.action_for_step(step_index)
            action = np.clip(action, env.action_space.low, env.action_space.high).astype(np.float32)
            _, _, _, _, info = env.step(action)
            distance, force, finger_sides, frame_non_grasp = _contact_snapshot(env)
            penetration = max(penetration, -distance)
            max_force = max(max_force, force)
            non_grasp_contacts.update(frame_non_grasp)

            if stage == "close_gripper":
                current_pos = env.unwrapped._get_target_reference_pos().copy()
                if close_start is None:
                    close_start = current_pos
                close_end = current_pos

            if float(info.get("is_grasped", 0.0)) > 0.5:
                grasp_frames += 1
                if finger_sides != {"static", "moving"} or frame_non_grasp:
                    invalid_grasp_frames += 1

            expert.update_contact_stop(env, stage)
            success = success or bool(info.get("success", False))

        close_xy_shift = 0.0
        if close_start is not None and close_end is not None:
            close_xy_shift = float(np.linalg.norm((close_end - close_start)[:2]) * 1000.0)
        return TrialMetrics(
            seed=seed,
            success=success,
            contact_stop_triggered=expert._latched_gripper_rad is not None,
            penetration_mm=penetration * 1000.0,
            max_normal_force_n=max_force,
            close_xy_shift_mm=close_xy_shift,
            grasp_frames=grasp_frames,
            invalid_grasp_frames=invalid_grasp_frames,
            non_grasp_contacts=tuple(sorted(non_grasp_contacts)),
        )
    finally:
        env.close()


def summarize(results: list[TrialMetrics], *, force_limit: float) -> dict[str, Any]:
    penetrations = np.asarray([result.penetration_mm for result in results], dtype=np.float64)
    forces = np.asarray([result.max_normal_force_n for result in results], dtype=np.float64)
    shifts = np.asarray([result.close_xy_shift_mm for result in results], dtype=np.float64)
    invalid_grasp_frames = sum(result.invalid_grasp_frames for result in results)
    non_grasp_trials = sum(bool(result.non_grasp_contacts) for result in results)
    trial_count = len(results)
    return {
        "seeds": trial_count,
        "gripper_force_limit_nm": force_limit,
        "success_rate": sum(result.success for result in results) / trial_count,
        "contact_stop_rate": (
            sum(result.contact_stop_triggered for result in results) / trial_count
        ),
        "penetration_mm": {
            "median": float(np.median(penetrations)),
            "p95": float(np.percentile(penetrations, 95)),
            "max": float(np.max(penetrations)),
        },
        "normal_force_n": {
            "median": float(np.median(forces)),
            "p95": float(np.percentile(forces, 95)),
            "max": float(np.max(forces)),
        },
        "close_xy_shift_mm": {
            "median": float(np.median(shifts)),
            "p95": float(np.percentile(shifts, 95)),
            "max": float(np.max(shifts)),
        },
        "grasp_frames": sum(result.grasp_frames for result in results),
        "invalid_grasp_frames": invalid_grasp_frames,
        "non_grasp_contact_trials": non_grasp_trials,
    }


_ACCEPTANCE_LIMITS: dict[str, dict[str, float]] = {
    "upstream-regression": {
        "min_success_rate": 0.65,
        "min_contact_stop_rate": 0.60,
        "max_penetration_median_mm": 4.0,
        "max_penetration_p95_mm": 7.0,
        "max_penetration_mm": 8.0,
        "max_normal_force_p95_n": 15.0,
    },
    "strict-planar": {
        "min_success_rate": 0.0,
        "min_contact_stop_rate": 0.95,
        "max_penetration_median_mm": 0.5,
        "max_penetration_p95_mm": 1.0,
        "max_penetration_mm": 2.0,
        "max_normal_force_p95_n": 10.0,
    },
}


def acceptance_failures(
    summary: dict[str, Any],
    *,
    profile: str = "upstream-regression",
) -> list[str]:
    """Return physics failures for an explicit contact-model profile."""
    try:
        limits = _ACCEPTANCE_LIMITS[profile]
    except KeyError as exc:
        raise ValueError(f"unknown acceptance profile: {profile}") from exc

    failures: list[str] = []
    if summary["success_rate"] < limits["min_success_rate"]:
        failures.append(f"success rate is below {limits['min_success_rate']:.0%}")
    if summary["contact_stop_rate"] < limits["min_contact_stop_rate"]:
        failures.append(
            "contact-stop rate is below "
            f"{limits['min_contact_stop_rate']:.0%}"
        )
    penetration = summary["penetration_mm"]
    if penetration["median"] > limits["max_penetration_median_mm"]:
        failures.append(
            "median penetration exceeds "
            f"{limits['max_penetration_median_mm']} mm"
        )
    if penetration["p95"] > limits["max_penetration_p95_mm"]:
        failures.append(
            "P95 penetration exceeds "
            f"{limits['max_penetration_p95_mm']} mm"
        )
    if penetration["max"] > limits["max_penetration_mm"]:
        failures.append(
            f"maximum penetration exceeds {limits['max_penetration_mm']} mm"
        )
    if summary["normal_force_n"]["p95"] > limits["max_normal_force_p95_n"]:
        failures.append(
            "P95 normal force exceeds "
            f"{limits['max_normal_force_p95_n']} N"
        )
    if summary["invalid_grasp_frames"]:
        failures.append("a reported grasp was not a clean two-finger contact")
    if summary["non_grasp_contact_trials"]:
        failures.append("cube contacted a non-grasp gripper geom")
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--gripper-force-limit", type=float, default=2.94)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--acceptance-profile",
        choices=tuple(_ACCEPTANCE_LIMITS),
        default="upstream-regression",
        help=(
            "Physics guardrail used by --check. upstream-regression protects the "
            "ported Menagerie baseline; strict-planar retains the superseded "
            "sub-millimetre target for comparison."
        ),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.seeds <= 0 or args.max_steps <= 0 or args.gripper_force_limit <= 0:
        parser.error("seeds, max-steps, and gripper-force-limit must be positive")
    return args


def main() -> int:
    args = parse_args()
    results = [
        run_trial(
            seed,
            max_steps=args.max_steps,
            force_limit=args.gripper_force_limit,
        )
        for seed in range(args.start_seed, args.start_seed + args.seeds)
    ]
    summary = summarize(results, force_limit=args.gripper_force_limit)
    failures = acceptance_failures(summary, profile=args.acceptance_profile)
    payload = {
        "acceptance_profile": args.acceptance_profile,
        "summary": summary,
        "acceptance_failures": failures,
        "trials": [asdict(result) for result in results],
    }
    if args.verbose:
        for result in results:
            print(json.dumps(asdict(result), sort_keys=True))
    print(
        json.dumps(
            {
                "acceptance_profile": args.acceptance_profile,
                "summary": summary,
                "acceptance_failures": failures,
            },
            indent=2,
        )
    )
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return int(args.check and bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
