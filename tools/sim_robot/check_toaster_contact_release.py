"""Replay a real toaster stall state against legacy and current contact physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from so101_sim_robot.pbench.scenes import make_scene
from tasks.common.scene_base import ROBOT_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = ROOT / "tests/fixtures/pbench/toaster_contact_stall.json"
DEFAULT_LEGACY_MODEL = (
    ROOT
    / "artifacts/contact_release/toaster_remote_audit/instrumented/physics"
    / "2-1_round2/model.mjb"
)
DEFAULT_BASELINE_ARRAYS = (
    ROOT / "artifacts/contact_release/toaster_remote_audit/local_baseline_arrays.npz"
)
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


def _arrays_equal(first: np.ndarray, second: np.ndarray) -> bool:
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if np.issubdtype(first.dtype, np.inexact):
        return bool(np.array_equal(first, second, equal_nan=True))
    return bool(np.array_equal(first, second))


def audit_model_arrays(model: mujoco.MjModel, path: Path) -> dict[str, Any]:
    """Compare the candidate with arrays exported from the no-pair baseline."""

    expected_metadata = {"_sizes", "names_map", "name_pairadr"}
    changed = []
    unexpected = []
    with np.load(path, allow_pickle=False) as baseline:
        for name in baseline.files:
            if not hasattr(model, name):
                unexpected.append(name)
                continue
            current = np.asarray(getattr(model, name))
            if _arrays_equal(current, baseline[name]):
                continue
            changed.append(name)
            if not (name.startswith("pair_") or name in expected_metadata or (
                name.startswith("name_") and name.endswith("adr")
            )):
                unexpected.append(name)
    return {
        "baseline": str(path),
        "changed_arrays": changed,
        "unexpected_changed_arrays": unexpected,
        "passed": not unexpected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--legacy-model", type=Path, default=DEFAULT_LEGACY_MODEL)
    parser.add_argument("--baseline-arrays", type=Path, default=DEFAULT_BASELINE_ARRAYS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    if fixture["mujoco_version"] != mujoco.__version__:
        raise ValueError(
            "fixture requires MuJoCo "
            f"{fixture['mujoco_version']}, running {mujoco.__version__}"
        )

    digest = hashlib.sha256(args.legacy_model.read_bytes()).hexdigest()
    if digest != fixture["source_model_sha256"]:
        raise ValueError("legacy model checksum does not match the fixture source")
    legacy = mujoco.MjModel.from_binary_path(str(args.legacy_model))
    scene = make_scene("2-1", fixture["layout"])
    try:
        legacy_geoms = [_geom_name(legacy, index) for index in range(legacy.ngeom)]
        current_geoms = [_geom_name(scene.model, index) for index in range(scene.model.ngeom)]
        if legacy_geoms != current_geoms:
            raise ValueError("candidate geom order differs from the recorded model")
        runs = {
            "legacy_noslip6d": hold_snapshot(legacy, fixture),
            "v5_local_top_cover_3d": hold_snapshot(scene.model, fixture),
        }
        limits = fixture["acceptance"]
        motion_passed = bool(
            runs["legacy_noslip6d"]["max_arm_motion_rad"]
            <= limits["legacy_max_arm_motion_rad"]
            and runs["v5_local_top_cover_3d"]["max_arm_motion_rad"]
            >= limits["v5_min_arm_motion_rad"]
        )
        model_array_audit = (
            audit_model_arrays(scene.model, args.baseline_arrays)
            if args.baseline_arrays.is_file()
            else None
        )
        passed = motion_passed and (
            model_array_audit is None or model_array_audit["passed"]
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
            "model_array_audit": model_array_audit,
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
