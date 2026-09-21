"""Read-only control-step recording; no forward/step calls on the live data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def contact_stalls(arrays: dict, timestep: float) -> list[dict]:
    """Find one-second windows of low motion, tracking error and loaded contact."""
    if "qpos" not in arrays:
        return []
    intervals: list[dict] = []
    start = 0
    active = None
    elapsed = np.cumsum(arrays["steps"] * timestep)
    for end in range(len(elapsed)):
        while start < end and (
            arrays["prompt"][start] != arrays["prompt"][end]
            or arrays["phase"][start] != arrays["phase"][end]
            or elapsed[end] - elapsed[start] > 1.0 + 1e-9
        ):
            start += 1
        window = slice(start, end + 1)
        candidate = (
            elapsed[end] - elapsed[start] >= 0.98
            and np.max(np.ptp(arrays["qpos"][window, :5], axis=0)) < 0.01
            and np.mean(
                np.max(
                    np.abs(arrays["command"][window, :5] - arrays["qpos"][window, :5]),
                    axis=1,
                )
                > 0.05
            )
            >= 0.9
            and np.mean(arrays["peak_contact_normal_n"][window] > 1.0) >= 0.9
        )
        if candidate:
            if active is None:
                active = {
                    "prompt": str(arrays["prompt"][end]),
                    "phase": str(arrays["phase"][end]),
                    "start_frame": int(arrays["frame"][start]),
                }
                intervals.append(active)
            active["end_frame"] = int(arrays["frame"][end])
        else:
            active = None
    return intervals


class PhysicsTrace:
    """Store each step's input state and output, including warmstart and controls.

    Contact diagnostics describe the last physics substep, not maxima over all
    substeps. A stall candidate is diagnostic evidence, never a recovery trigger.
    """

    def __init__(self, model, arm, directory: Path):
        self.model, self.arm, self.directory = model, arm, directory
        directory.mkdir(parents=True, exist_ok=True)
        self.model_path = directory / "model.mjb"
        mujoco.mj_saveModel(model, str(self.model_path))
        self.rows: list[dict] = []
        self.contacts: list[list[float]] = []
        self.pending = None
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        bodies = {base} if base >= 0 else set()
        for body in range(1, model.nbody):
            if int(model.body_parentid[body]) in bodies:
                bodies.add(body)
        self.robot_geoms = np.isin(model.geom_bodyid, list(bodies))

    def _state(self, data):
        state = np.empty(mujoco.mj_stateSize(self.model, STATE_SPEC))
        mujoco.mj_getState(self.model, data, state, STATE_SPEC)
        return state

    def begin(
        self, data, *, frame: int, prompt: str, phase: str, steps: int, raw_action=None
    ):
        if self.pending is not None:
            raise RuntimeError("physics trace step has not finished")
        self.pending = {
            "state_before": self._state(data),
            "frame": frame,
            "prompt": prompt,
            "phase": phase,
            "steps": steps,
            # Fixed width also accommodates EEF position/quaternion/gripper.
            "raw_action": np.full(8, np.nan),
        }
        if raw_action is not None:
            raw = np.asarray(raw_action).reshape(-1)
            self.pending["raw_action"][: len(raw)] = raw

    def end(self, data):
        if self.pending is None:
            raise RuntimeError("physics trace step has not started")
        row, self.pending = self.pending, None
        row.update(
            state_after=self._state(data),
            qpos=data.qpos[self.arm.qadr].copy(),
            qvel=data.qvel[self.arm.dadr].copy(),
            command=data.ctrl[self.arm.aids].copy(),
            actuator_force=data.actuator_force[self.arm.aids].copy(),
        )
        peak = 0.0
        for index, contact in enumerate(data.contact):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if not (self.robot_geoms[g1] or self.robot_geoms[g2]):
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, index, wrench)
            peak = max(peak, abs(float(wrench[0])))
            self.contacts.append(
                [
                    len(self.rows),
                    g1,
                    g2,
                    float(contact.dist),
                    *contact.pos.tolist(),
                    *wrench.tolist(),
                ]
            )
        row["peak_contact_normal_n"] = peak
        self.rows.append(row)

    def close(self) -> dict:
        metadata = {
            "schema": "so101-physics-trace-v1",
            "mujoco_version": mujoco.__version__,
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "state_spec": int(STATE_SPEC),
            "noslip_iterations": int(self.model.opt.noslip_iterations),
            "timestep_s": float(self.model.opt.timestep),
            "geom_names": [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
                for i in range(self.model.ngeom)
            ],
            "contact_columns": [
                "row",
                "geom1",
                "geom2",
                "distance_m",
                "x",
                "y",
                "z",
                "normal_n",
                "tangent1_n",
                "tangent2_n",
                "torsion_nm",
                "rolling1_nm",
                "rolling2_nm",
            ],
            "incomplete_step": self.pending is not None,
        }
        arrays = (
            {key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]}
            if self.rows
            else {}
        )
        arrays["contacts"] = np.asarray(self.contacts, dtype=float).reshape(-1, 13)
        arrays["metadata"] = np.asarray(json.dumps(metadata))
        temporary = self.directory / "trace.tmp.npz"
        np.savez_compressed(temporary, **arrays)
        temporary.replace(self.directory / "trace.npz")
        return {
            "schema": metadata["schema"],
            "steps": len(self.rows),
            "incomplete_step": metadata["incomplete_step"],
            "contact_stall_candidates": contact_stalls(
                arrays, float(self.model.opt.timestep)
            ),
        }


def replay_step(directory: Path, index: int) -> dict:
    """Replay one recorded transition without a policy or graphics device."""
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        metadata = json.loads(str(trace["metadata"]))
        if metadata["schema"] != "so101-physics-trace-v1":
            raise ValueError("unsupported physics trace schema")
        if metadata["mujoco_version"] != mujoco.__version__:
            raise ValueError("physics replay requires the recorded MuJoCo version")
        model_path = directory / "model.mjb"
        if (
            hashlib.sha256(model_path.read_bytes()).hexdigest()
            != metadata["model_sha256"]
        ):
            raise ValueError("physics trace model checksum differs")
        model = mujoco.MjModel.from_binary_path(str(model_path))
        data = mujoco.MjData(model)
        spec = metadata["state_spec"]
        mujoco.mj_setState(model, data, trace["state_before"][index], spec)
        for _ in range(int(trace["steps"][index])):
            mujoco.mj_step(model, data)
        actual = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, actual, spec)
        expected = trace["state_after"][index]
        return {
            "index": index,
            "frame": int(trace["frame"][index]),
            "exact": bool(np.array_equal(actual, expected)),
            "max_state_error": float(np.max(np.abs(actual - expected))),
        }
