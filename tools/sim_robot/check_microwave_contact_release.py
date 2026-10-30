"""Reproduce microwave surface-contact release without a policy or GPU.

The archived terminal states contain positions only.  Results from this tool are
withdrawal and directional-load experiments, not replays of the original stalls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from so101_sim_robot.pbench.scenes import _set_free_body_pose, make_scene
from so101_sim_robot.pbench.scoring import auto_home
from tasks.common.arm import Arm
from tasks.common.cadence import (
    BASE_CONTROL_HZ,
    PHYSICS_STEPS_PER_SECOND,
    physics_steps,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.microwave.environment import make_env

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = ROOT / "tests/fixtures/pbench/microwave_contact_release.json"
DEFAULT_OUTPUT = ROOT / "artifacts/contact_release/microwave_surface_release.json"
ROBOT_PREFIXES = ("fixed_jaw", "moving_jaw", "camera_")
MECHANISM_JOINTS = {
    "door_angle_rad": "microwave_right_door_joint",
    "drawer_extension_m": "microwave_drawer_joint",
    "knob_angle_rad": "microwave_lever_joint",
}


def _geom_name(model: mujoco.MjModel, geom: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or ""


class ContactSampler:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.samples = 0
        self.contact_frames = 0
        self.max_depth_m = 0.0
        self.max_normal_n = 0.0
        self.max_tangent_n = 0.0
        self.max_moment_nm = 0.0
        self.max_tangent_ratio: float | None = None
        self.peak: dict[str, Any] | None = None

    def capture(self, data: mujoco.MjData) -> None:
        self.samples += 1
        found = False
        for index, contact in enumerate(data.contact):
            names = (
                _geom_name(self.model, contact.geom1),
                _geom_name(self.model, contact.geom2),
            )
            if not any(name.startswith(ROBOT_PREFIXES) for name in names):
                continue
            if not any(name.startswith("microwave_") for name in names):
                continue
            found = True
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, index, wrench)
            normal = abs(float(wrench[0]))
            tangent = float(np.linalg.norm(wrench[1:3]))
            moment = float(np.linalg.norm(wrench[3:]))
            friction = float(contact.friction[0])
            ratio = (
                tangent / max(friction * normal, 1e-12) if friction > 1e-12 else None
            )
            depth = max(0.0, -float(contact.dist))
            self.max_depth_m = max(self.max_depth_m, depth)
            self.max_normal_n = max(self.max_normal_n, normal)
            self.max_tangent_n = max(self.max_tangent_n, tangent)
            self.max_moment_nm = max(self.max_moment_nm, moment)
            if ratio is not None and (
                self.max_tangent_ratio is None or ratio >= self.max_tangent_ratio
            ):
                self.max_tangent_ratio = ratio
                self.peak = {
                    "geoms": list(names),
                    "dim": int(contact.dim),
                    "depth_m": depth,
                    "normal_n": normal,
                    "tangent_n": tangent,
                    "moment_nm": moment,
                    "mu_tangent_ratio": ratio,
                }
        self.contact_frames += int(found)

    def result(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "contact_frames": self.contact_frames,
            "max_depth_m": self.max_depth_m,
            "max_normal_n": self.max_normal_n,
            "max_tangent_n": self.max_tangent_n,
            "max_moment_nm": self.max_moment_nm,
            "max_mu_tangent_ratio": self.max_tangent_ratio,
            "peak_ratio_contact": self.peak,
        }


def _apply_mode(model: mujoco.MjModel, mode: str) -> None:
    if mode == "candidate":
        return
    if mode == "candidate_frictionless":
        # Non-production lower bound: even zero sliding friction cannot remove
        # geometric constraints created by simultaneous gripper contacts.
        model.pair_friction[:, :2] = 0.0
        return
    if mode == "dimension_only":
        model.pair_solref[:] = [0.01, 1.0]
        return
    if mode == "legacy_noslip5":
        model.pair_dim[:] = 6
        model.pair_solref[:] = [0.01, 1.0]
        return
    if mode == "legacy_noslip0":
        model.pair_dim[:] = 6
        model.pair_solref[:] = [0.01, 1.0]
        model.opt.noslip_iterations = 0
        return
    raise ValueError(f"unknown mode {mode!r}")


def _restore_terminal(case: dict[str, Any], mode: str, perturbation=None):
    scene = make_scene(case["task_id"], case["initial_layout"])
    state = case["terminal_state"]
    scene.data.qpos[scene.arm.qadr] = state["robot_qpos_rad"]
    if perturbation is not None:
        joint, delta = perturbation
        scene.data.qpos[scene.arm.qadr[int(joint)]] += float(delta)
    _set_free_body_pose(scene.env, "tiramisu", state["tiramisu"])
    for key, name in MECHANISM_JOINTS.items():
        scene.data.qpos[scene.model.joint(name).qposadr[0]] = state["mechanisms"][key]
    scene.data.qvel[:] = 0.0
    scene.data.ctrl[scene.arm.aids] = scene.arm.qpos()
    _apply_mode(scene.model, mode)
    mujoco.mj_forward(scene.model, scene.data)
    return scene


def _withdrawal(case: dict[str, Any], mode: str, perturbation=None) -> dict[str, Any]:
    scene = _restore_terminal(case, mode, perturbation)
    try:
        sampler = ContactSampler(scene.model)
        sampler.capture(scene.data)

        def step(substeps: int) -> None:
            for _ in range(substeps):
                mujoco.mj_step(scene.model, scene.data)
                sampler.capture(scene.data)

        result = auto_home(
            scene,
            ROBOT_INITIAL_QPOS_RAD,
            np.full(6, 0.04),
            control_hz=50,
            step=step,
        )
        return {
            "case": case["id"],
            "mode": mode,
            "perturbation": perturbation,
            "success": bool(result["success"]),
            "final_max_home_error_rad": float(
                np.max(np.abs(scene.arm.qpos() - ROBOT_INITIAL_QPOS_RAD))
            ),
            "interpolation_frames": int(result["interpolation_frames"]),
            "follow_frames": int(result["follow_frames"]),
            "contact": sampler.result(),
        }
    finally:
        scene.close()


def _handle_scene(reference: dict[str, Any], mode: str):
    env = make_env()
    arm = Arm(env.model, env.data)
    env.data.qpos[arm.qadr] = reference["robot_qpos_rad"]
    env.data.ctrl[arm.aids] = reference["robot_ctrl_rad"]
    door = env.model.joint("microwave_right_door_joint")
    env.data.qpos[door.qposadr[0]] = reference["door_angle_rad"]
    env.data.qvel[:] = 0.0
    _apply_mode(env.model, mode)
    mujoco.mj_forward(env.model, env.data)
    return env, arm


def _load_probe(fixture: dict[str, Any], probe: str, mode: str) -> dict[str, Any]:
    if probe == "handle_down":
        reference = fixture["handle_down_reference"]
        env, arm = _handle_scene(reference, mode)
        direction = np.asarray(reference["load_direction_world"], dtype=float)
    else:
        case = next(
            row for row in fixture["terminal_cases"] if row["id"] == "3-3_round3"
        )
        scene = _restore_terminal(case, mode)
        env, arm = scene.env, scene.arm
        direction = np.asarray(case["load_direction_world"], dtype=float)
    try:
        sampler = ContactSampler(env.model)
        sampler.capture(env.data)
        start = arm.tcp_pos()

        # Arm.jog computes each small joint increment from the measured pose.
        # Replace only its stepping hook so contacts are sampled every 1 ms
        # physics substep instead of once after each 33 ms control frame.
        def sampled_step_frames(frames: int) -> None:
            for _ in range(frames):
                for _ in range(physics_steps(arm.control_tick_index)):
                    mujoco.mj_step(env.model, env.data)
                    sampler.capture(env.data)
                arm.control_tick_index += 1

        arm.step_frames = sampled_step_frames
        # 1 mm per 60 ms, in two-tick steps.
        arm.jog(direction, 0.030, step_m=0.001 / 0.060 * 2 / BASE_CONTROL_HZ, frames=2)
        after_jog = arm.tcp_pos()
        # Hold the final actuator target for five seconds.  This distinguishes
        # a transiently slow release from a contact that stays constrained.
        for _ in range(5 * PHYSICS_STEPS_PER_SECOND):
            mujoco.mj_step(env.model, env.data)
            sampler.capture(env.data)
        after_hold = arm.tcp_pos()
        return {
            "probe": probe,
            "mode": mode,
            "probe_kind": "incremental Cartesian jog followed by fixed-target hold",
            "sampling": "initial state and every 1 ms physics substep",
            "nominal_jog_delta_m": (0.030 * direction).tolist(),
            "actual_delta_after_jog_m": (after_jog - start).tolist(),
            "actual_delta_after_hold_m": (after_hold - start).tolist(),
            "nominal_endpoint_residual_after_jog_m": float(
                np.linalg.norm(after_jog - start - 0.030 * direction)
            ),
            "nominal_endpoint_residual_after_hold_m": float(
                np.linalg.norm(after_hold - start - 0.030 * direction)
            ),
            "contact": sampler.result(),
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-perturbations", action="store_true")
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())

    withdrawals = [
        _withdrawal(case, mode)
        for case in fixture["terminal_cases"]
        for mode in (
            "legacy_noslip5",
            "legacy_noslip0",
            "dimension_only",
            "candidate",
        )
    ]
    perturbations = []
    if not args.skip_perturbations:
        perturbations = [
            _withdrawal(case, "candidate", [joint, sign * 0.002])
            for case in fixture["terminal_cases"]
            for joint in range(1, 6)
            for sign in (-1.0, 1.0)
        ]
    load_probes = [
        _load_probe(fixture, probe, mode)
        for probe in ("handle_down", "upper_lip_up")
        for mode in ("legacy_noslip5", "candidate", "candidate_frictionless")
    ]
    output = {
        "fixture": str(args.fixture),
        "limitations": fixture["limitations"],
        "interpretation": [
            "Withdrawal success does not prove the unrecorded policy stall is fixed.",
            "Directional probes are incremental Cartesian position commands and a five-second hold, not imposed-force experiments.",
            "A small visible contact patch does not guarantee Coulomb slip; the load must exceed mu times the normal force and the handle can mechanically interlock with several gripper geoms.",
            "The frictionless probe is a non-production lower bound: residual constraint with pair sliding friction set to zero indicates multi-contact geometry or actuator kinematics, not sliding friction alone.",
            "The 3-3 snapshot begins with up to about 2.8 mm penetration, so its initial transient force is not a gentle-contact measurement.",
        ],
        "withdrawals": withdrawals,
        "candidate_perturbations": perturbations,
        "load_probes": load_probes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
