"""Replay a real toaster stall state against the current contact physics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from so101_sim_robot.pbench.scenes import make_scene
from tasks.common.scene_base import ROBOT_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = ROOT / "tests/fixtures/pbench/toaster_contact_stall.json"
DEFAULT_OUTPUT = (
    ROOT / "artifacts/contact_release/toaster_remote_audit/causal_hold_comparison.json"
)


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""


def _robot_addresses(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    joints = [model.joint(name) for name in ROBOT_JOINT_NAMES]
    qadr = np.asarray([int(joint.qposadr[0]) for joint in joints])
    aids = np.asarray([model.actuator(name).id for name in ROBOT_JOINT_NAMES])
    return qadr, aids


def _initial_contacts(model: mujoco.MjModel, fixture: dict[str, Any]) -> list[dict]:
    """Inspect the snapshot without changing the warmstart used by the replay."""

    data = mujoco.MjData(model)
    mujoco.mj_setState(
        model,
        data,
        np.asarray(fixture["state_before"]),
        int(fixture["state_spec"]),
    )
    mujoco.mj_forward(model, data)
    result = []
    for contact in data.contact:
        names = [_geom_name(model, int(contact.geom1)), _geom_name(model, int(contact.geom2))]
        if not any(name.startswith(("fixed_jaw", "moving_jaw")) for name in names):
            continue
        if not any(name.startswith("toaster_top_cover_") for name in names):
            continue
        result.append(
            {
                "geoms": names,
                "dim": int(contact.dim),
                "depth_m": max(0.0, -float(contact.dist)),
            }
        )
    return result


def hold_snapshot(
    model: mujoco.MjModel,
    fixture: dict[str, Any],
    *,
    physics_steps: int | None = None,
) -> dict[str, Any]:
    """Restore the complete integration state and hold its recorded command."""

    state = np.asarray(fixture["state_before"], dtype=np.float64)
    spec = int(fixture["state_spec"])
    expected_size = mujoco.mj_stateSize(model, spec)
    if state.shape != (expected_size,):
        raise ValueError(
            f"fixture state has shape {state.shape}, model expects {(expected_size,)}"
        )
    qadr, aids = _robot_addresses(model)
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, spec)
    data.ctrl[aids] = fixture["command_rad"]
    initial = data.qpos[qadr].copy()
    steps = int(physics_steps or fixture["hold_physics_steps"])
    max_depth = 0.0
    peak_normal = 0.0
    contact_frames = 0
    for _ in range(steps):
        mujoco.mj_step(model, data)
        found = False
        for index, contact in enumerate(data.contact):
            names = (
                _geom_name(model, int(contact.geom1)),
                _geom_name(model, int(contact.geom2)),
            )
            if not any(name.startswith(("fixed_jaw", "moving_jaw")) for name in names):
                continue
            if not any(name.startswith("toaster_top_cover_") for name in names):
                continue
            found = True
            max_depth = max(max_depth, max(0.0, -float(contact.dist)))
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, wrench)
            peak_normal = max(peak_normal, abs(float(wrench[0])))
        contact_frames += int(found)
    final = data.qpos[qadr].copy()
    motion = np.abs(final - initial)
    error = np.abs(data.ctrl[aids] - final)
    return {
        "physics_steps": steps,
        "duration_s": steps * float(model.opt.timestep),
        "initial_contacts": _initial_contacts(model, fixture),
        "initial_qpos_rad": initial.tolist(),
        "final_qpos_rad": final.tolist(),
        "absolute_motion_rad": motion.tolist(),
        "max_arm_motion_rad": float(np.max(motion[:5])),
        "final_command_error_rad": error.tolist(),
        "max_arm_command_error_rad": float(np.max(error[:5])),
        "top_cover_contact_frames": contact_frames,
        "max_top_cover_depth_m": max_depth,
        "peak_top_cover_normal_n": peak_normal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    if fixture["mujoco_version"] != mujoco.__version__:
        raise ValueError(
            "fixture requires MuJoCo "
            f"{fixture['mujoco_version']}, running {mujoco.__version__}"
        )

    scene = make_scene("2-1", fixture["layout"])
    try:
        runs = {"v5_local_top_cover_3d": hold_snapshot(scene.model, fixture)}
        limits = fixture["acceptance"]
        passed = bool(
            runs["v5_local_top_cover_3d"]["max_arm_motion_rad"]
            >= limits["v5_min_arm_motion_rad"]
        )
        output = {
            "fixture": str(args.fixture),
            "source": fixture["source"],
            "interpretation": (
                "Causal fixed-command replay from a real policy-phase integration state, "
                "including velocity and solver warmstart. It verifies local contact release, "
                "not closed-loop task success."
            ),
            "acceptance": limits,
            "runs": runs,
            "passed": passed,
        }
    finally:
        scene.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "passed": passed}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
