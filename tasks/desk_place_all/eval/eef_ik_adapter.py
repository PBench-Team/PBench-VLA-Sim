"""EEF action adapter and offline replay gate for desk_place_all evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.eef_pose import EefPoseHelper, euler_to_mat  # noqa: E402
from tasks.common.expert_lib import Arm  # noqa: E402
from tasks.common.recorder import ACTION_KEY, EEF_ACTION_KEY, STATE_KEY  # noqa: E402
from tasks.desk_place_all.scene import SceneSpec, make_env  # noqa: E402

IK_FAIL_RESID_M = 0.005
IK_DIVERGENCE_STREAK = 16


def _rotation_angle_error(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64).reshape(3, 3).T @ np.asarray(
        b,
        dtype=np.float64,
    ).reshape(3, 3)
    cos_angle = np.clip((float(np.trace(delta)) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_angle))


@dataclass
class EefIkStats:
    residuals_m: list[float] = field(default_factory=list)
    failure_count: int = 0
    divergence: bool = False
    max_failure_streak: int = 0
    _failure_streak: int = 0

    def add(self, residual_m: float, failed: bool) -> None:
        self.residuals_m.append(float(residual_m))
        if failed:
            self.failure_count += 1
            self._failure_streak += 1
        else:
            self._failure_streak = 0
        self.max_failure_streak = max(self.max_failure_streak, self._failure_streak)
        self.divergence |= self._failure_streak >= IK_DIVERGENCE_STREAK

    @property
    def mean(self) -> float:
        return float(np.mean(self.residuals_m)) if self.residuals_m else 0.0

    @property
    def p99(self) -> float:
        return float(np.percentile(self.residuals_m, 99)) if self.residuals_m else 0.0


class EefIkAdapter:
    """Convert absolute base-frame EEF poses to 6-D joint commands."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, arm: Arm) -> None:
        self.model = model
        self.data = data
        self.arm = arm
        self.pose_helper = EefPoseHelper(model, arm)
        self.stats = EefIkStats()
        self.last_valid_qpos = np.clip(data.ctrl[arm.aids].copy(), arm.lo, arm.hi)
        self._pad_axis_local = self._measure_pad_axis_local()

    def reset(self) -> None:
        self.stats = EefIkStats()
        self.last_valid_qpos = np.clip(self.data.ctrl[self.arm.aids].copy(), self.arm.lo, self.arm.hi)

    def _measure_pad_axis_local(self) -> np.ndarray:
        pad_world = self.arm.pad_axis()
        tcp_rotation = self.data.site_xmat[self.arm.tcp].reshape(3, 3)
        return tcp_rotation.T @ pad_world

    def _roll_candidates(
        self,
        target_rotation_world: np.ndarray,
        start_q: np.ndarray,
    ) -> list[float]:
        pad_axis = target_rotation_world @ self._pad_axis_local
        pad_roll, _score = self.arm.roll_for_axis(pad_axis, start_q)
        raw = [
            float(start_q[4]),
            float(pad_roll),
            float(start_q[4] - 0.20),
            float(start_q[4] + 0.20),
            float(start_q[4] - 0.45),
            float(start_q[4] + 0.45),
        ]
        candidates: list[float] = []
        for roll in raw:
            clipped = float(np.clip(roll, self.arm.lo[4], self.arm.hi[4]))
            if not any(abs(clipped - existing) < 1e-5 for existing in candidates):
                candidates.append(clipped)
        return candidates

    def command_from_eef(self, eef_action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Return clipped joint command, IK residual, and failure flag."""
        eef = np.asarray(eef_action, dtype=np.float64).reshape(7)
        target_world = self.pose_helper.base_position_to_world(self.data, eef[:3])
        target_rotation_base = euler_to_mat(eef[3:6])
        target_rotation_world = self.pose_helper.base_rotation_to_world(
            self.data,
            target_rotation_base,
        )
        approach = target_rotation_world @ self.arm.approach_axis_local()
        start_q = self.last_valid_qpos[:5]

        best: tuple[float, float, np.ndarray] | None = None
        for roll in self._roll_candidates(target_rotation_world, start_q):
            q_arm, _solver_resid = self.arm.solve_ik(
                target_world,
                np.array([*start_q[:4], roll]),
                roll,
                approach=approach,
            )
            q_arm[4] = np.clip(roll, self.arm.lo[4], self.arm.hi[4])
            candidate = np.clip(np.array([*q_arm, eef[6]]), self.arm.lo, self.arm.hi)
            actual_pose = self.pose_helper.pose_from_joints(self.data, candidate)
            pos_resid = float(np.linalg.norm(actual_pose[:3] - eef[:3]))
            rot_resid = _rotation_angle_error(euler_to_mat(actual_pose[3:6]), target_rotation_base)
            joint_delta = float(np.linalg.norm(candidate[:5] - start_q))
            score = pos_resid + 0.02 * rot_resid + 0.001 * joint_delta
            if best is None or score < best[0]:
                best = (score, pos_resid, candidate)

        assert best is not None
        _score, resid, candidate = best
        failed = bool(resid > IK_FAIL_RESID_M)
        self.stats.add(resid, failed)
        if failed:
            return self.last_valid_qpos.copy(), resid, True
        self.last_valid_qpos = candidate
        return candidate.copy(), resid, False


def _scene_from_trial(trial: dict) -> SceneSpec:
    scene = trial["scene"]
    return SceneSpec(
        box_kind=scene["box_kind"],
        box_center=tuple(scene["box_center_m"]),
        box_color=scene["box_color"],
        shapes=tuple(scene["shapes"]),
        block_colors=tuple(scene["block_colors"]),
        block_centers=tuple(tuple(center) for center in scene["block_centers_m"]),
    )


def _successful_trials(dataset: Path) -> list[dict]:
    trials = []
    trials_path = dataset / "meta" / "trials.jsonl"
    with trials_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("success") and row.get("episode_index") is not None:
                trials.append(row)
    trials.sort(key=lambda row: int(row["episode_index"]))
    return trials


def _vector_column(path: Path, column: str) -> np.ndarray:
    table = pq.read_table(path, columns=[column])
    return np.asarray(table[column].to_pylist(), dtype=np.float32)


def replay_dataset(dataset: Path, max_episodes: int) -> dict:
    trials = _successful_trials(dataset)[:max_episodes]
    if not trials:
        raise RuntimeError(f"no successful trials found in {dataset}")

    tcp_position_errors = []
    arm_joint_errors = []
    gripper_errors = []
    ik_failures = 0
    total_frames = 0
    for trial_row in trials:
        episode_index = int(trial_row["episode_index"])
        env = make_env(scene_spec=_scene_from_trial(trial_row["trial"]))
        try:
            arm = Arm(env.model, env.data)
            if trial_row["trial"].get("initial_qpos_rad"):
                initial = np.asarray(trial_row["trial"]["initial_qpos_rad"], dtype=np.float64)
                arm.init_rest(settle=0, pose=initial)
            adapter = EefIkAdapter(env.model, env.data, arm)
            parquet = dataset / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
            eef_actions = _vector_column(parquet, EEF_ACTION_KEY)
            joint_actions = _vector_column(parquet, ACTION_KEY)
            states = _vector_column(parquet, STATE_KEY)
            for state, eef_action, joint_action in zip(
                states,
                eef_actions,
                joint_actions,
                strict=True,
            ):
                env.data.qpos[arm.qadr] = state
                env.data.ctrl[arm.aids] = np.clip(state, arm.lo, arm.hi)
                mujoco.mj_forward(env.model, env.data)
                adapter.last_valid_qpos = np.clip(state, arm.lo, arm.hi)
                command, _resid, failed = adapter.command_from_eef(eef_action)
                ik_failures += int(failed)
                expected_pose = adapter.pose_helper.pose_from_joints(env.data, joint_action)
                actual_pose = adapter.pose_helper.pose_from_joints(env.data, command)
                tcp_position_errors.append(float(np.linalg.norm(actual_pose[:3] - expected_pose[:3])))
                arm_joint_errors.append(
                    float(np.max(np.abs(command[:5] - np.asarray(joint_action[:5]))))
                )
                gripper_errors.append(float(abs(command[5] - joint_action[5])))
                total_frames += 1
        finally:
            env.close()

    report = {
        "dataset": str(dataset),
        "episodes": len(trials),
        "frames": total_frames,
        "tcp_position_error_p99_m": float(np.percentile(tcp_position_errors, 99)),
        "arm_joint_error_p99_rad": float(np.percentile(arm_joint_errors, 99)),
        "gripper_error_max_rad": float(np.max(gripper_errors)),
        "ik_failure_count": ik_failures,
        "pass": bool(
            np.percentile(tcp_position_errors, 99) <= 0.003
            and np.percentile(arm_joint_errors, 99) <= 0.05
            and np.max(gripper_errors) <= 1e-8
        ),
        "thresholds": {
            "tcp_position_error_p99_m": 0.003,
            "arm_joint_error_p99_rad": 0.05,
            "gripper_error_max_rad": 0.0,
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EEF offline IK replay gate.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--max-episodes", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tasks/desk_place_all/eval/results/ik_replay_report.json"),
    )
    args = parser.parse_args()
    report = replay_dataset(args.dataset, args.max_episodes)
    text = json.dumps(report, indent=2)
    print(text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    if not report["pass"]:
        raise SystemExit("EEF IK replay gate failed; do not run EEF closed-loop eval.")


if __name__ == "__main__":
    main()
