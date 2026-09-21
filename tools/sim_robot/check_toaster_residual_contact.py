"""Probe residual top-cover obstruction in a recorded v5 toaster rollout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tasks.common.scene_base import ROBOT_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE_DIR = (
    ROOT / "artifacts/contact_release/toaster_remote_audit/candidate/physics/2-1_round2"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/contact_release/toaster_remote_audit/residual_contact_probe.json"
)


def _name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""


def _is_top_cover_contact(model: mujoco.MjModel, contact) -> bool:
    names = (_name(model, int(contact.geom1)), _name(model, int(contact.geom2)))
    return any(name.startswith(("fixed_jaw", "moving_jaw")) for name in names) and any(
        name.startswith("toaster_top_cover_") for name in names
    )


class ContactSummary:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.samples = 0
        self.contact_samples = 0
        self.max_depth_m = 0.0
        self.max_normal_n = 0.0
        self.max_tangent_n = 0.0
        self.max_moment_nm = 0.0
        self.max_mu_tangent_ratio: float | None = None

    def capture(self, data: mujoco.MjData) -> None:
        self.samples += 1
        found = False
        for index, contact in enumerate(data.contact):
            if not _is_top_cover_contact(self.model, contact):
                continue
            found = True
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, index, wrench)
            normal = abs(float(wrench[0]))
            tangent = float(np.linalg.norm(wrench[1:3]))
            moment = float(np.linalg.norm(wrench[3:]))
            ratio = tangent / max(float(contact.friction[0]) * normal, 1e-12)
            self.max_depth_m = max(self.max_depth_m, max(0.0, -float(contact.dist)))
            self.max_normal_n = max(self.max_normal_n, normal)
            self.max_tangent_n = max(self.max_tangent_n, tangent)
            self.max_moment_nm = max(self.max_moment_nm, moment)
            self.max_mu_tangent_ratio = max(self.max_mu_tangent_ratio or 0.0, ratio)
        self.contact_samples += int(found)

    def result(self) -> dict[str, Any]:
        return {
            "physics_samples": self.samples,
            "top_cover_contact_samples": self.contact_samples,
            "max_depth_m": self.max_depth_m,
            "max_normal_n": self.max_normal_n,
            "max_tangent_n": self.max_tangent_n,
            "max_moment_nm": self.max_moment_nm,
            "max_mu_tangent_ratio": self.max_mu_tangent_ratio,
        }


def _addresses(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    qadr = np.asarray(
        [int(model.joint(name).qposadr[0]) for name in ROBOT_JOINT_NAMES]
    )
    aids = np.asarray([model.actuator(name).id for name in ROBOT_JOINT_NAMES])
    return qadr, aids


def _apply_mode(model: mujoco.MjModel, mode: str) -> None:
    if mode == "production":
        return
    if mode == "frictionless":
        model.pair_friction[:, :2] = 0.0
        return
    if mode == "normal_only":
        model.pair_dim[:] = 1
        return
    if mode == "short_solref":
        model.pair_solref[:] = [0.005, 1.0]
        return
    if mode == "moving_jaw_legacy6d":
        for pair in range(model.npair):
            names = (
                _name(model, int(model.pair_geom1[pair])),
                _name(model, int(model.pair_geom2[pair])),
            )
            if any(name.startswith("moving_jaw") for name in names):
                model.pair_dim[pair] = 6
        return
    raise ValueError(f"unknown mode {mode!r}")


def _run(
    model_path: Path,
    trace: Any,
    index: int,
    mode: str,
    commands: np.ndarray,
    step_counts: np.ndarray,
    exact_expected: np.ndarray | None = None,
) -> dict[str, Any]:
    model = mujoco.MjModel.from_binary_path(str(model_path))
    _apply_mode(model, mode)
    data = mujoco.MjData(model)
    spec = int(json.loads(str(trace["metadata"]))["state_spec"])
    mujoco.mj_setState(model, data, trace["state_before"][index], spec)
    qadr, aids = _addresses(model)
    initial = data.qpos[qadr].copy()
    positions = []
    errors = []
    contacts = ContactSummary(model)
    exact = True
    for offset, (command, steps) in enumerate(zip(commands, step_counts, strict=True)):
        data.ctrl[aids] = command
        for _ in range(int(steps)):
            mujoco.mj_step(model, data)
            contacts.capture(data)
        positions.append(data.qpos[qadr].copy())
        errors.append(float(np.max(np.abs(data.ctrl[aids][:5] - data.qpos[qadr][:5]))))
        if exact_expected is not None:
            actual = np.empty(mujoco.mj_stateSize(model, spec))
            mujoco.mj_getState(model, data, actual, spec)
            exact &= bool(np.array_equal(actual, exact_expected[offset]))
    positions_array = np.asarray(positions)
    error_array = np.asarray(errors)
    return {
        "mode": mode,
        "control_frames": len(commands),
        "duration_s": float(np.sum(step_counts) * model.opt.timestep),
        "exact_recorded_replay": exact if exact_expected is not None else None,
        "joint_range_rad": np.ptp(
            np.vstack((initial[None, :], positions_array)), axis=0
        ).tolist(),
        "final_motion_rad": np.abs(positions_array[-1] - initial).tolist(),
        "max_joint_range_rad": float(
            np.max(np.ptp(np.vstack((initial[None, :], positions_array)), axis=0)[:5])
        ),
        "tracking_error_median_rad": float(np.median(error_array)),
        "tracking_error_p95_rad": float(np.quantile(error_array, 0.95)),
        "tracking_error_fraction_below_0_02": float(np.mean(error_array < 0.02)),
        "contact": contacts.result(),
    }


def _probe_index(
    model_path: Path,
    trace: Any,
    index: int,
    frames: int,
    hold_physics_steps: int,
) -> dict[str, Any]:
    modes = (
        "production",
        "frictionless",
        "normal_only",
        "short_solref",
        "moving_jaw_legacy6d",
    )
    original_commands = trace["command"][index : index + frames]
    original_steps = trace["steps"][index : index + frames]
    expected = trace["state_after"][index : index + frames]
    fixed_commands = np.repeat(trace["command"][index][None, :], frames, axis=0)
    base_steps = hold_physics_steps // frames
    remainder = hold_physics_steps % frames
    fixed_steps = np.full(frames, base_steps, dtype=np.int64)
    fixed_steps[:remainder] += 1
    return {
        "index": index,
        "frame": int(trace["frame"][index]),
        "original_commands": [
            _run(
                model_path,
                trace,
                index,
                mode,
                original_commands,
                original_steps,
                expected if mode == "production" else None,
            )
            for mode in modes
        ],
        "fixed_command_hold": [
            _run(
                model_path,
                trace,
                index,
                mode,
                fixed_commands,
                fixed_steps,
            )
            for mode in modes
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    parser.add_argument("--indexes", type=int, nargs="+", default=(6000, 6500))
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--hold-physics-steps", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    model_path = args.trace_dir / "model.mjb"
    with np.load(args.trace_dir / "trace.npz", allow_pickle=False) as trace:
        metadata = json.loads(str(trace["metadata"]))
        if metadata["mujoco_version"] != mujoco.__version__:
            raise ValueError("trace MuJoCo version differs from the running version")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
            raise ValueError("recorded model checksum differs from trace metadata")
        probes = [
            _probe_index(
                model_path,
                trace,
                index,
                args.frames,
                args.hold_physics_steps,
            )
            for index in args.indexes
        ]
    output = {
        "trace_dir": str(args.trace_dir),
        "interpretation": (
            "Same-state diagnostics of residual v5 top-cover contact. Frictionless "
            "and normal-only modes are diagnostic bounds, not production settings."
        ),
        "probes": probes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
