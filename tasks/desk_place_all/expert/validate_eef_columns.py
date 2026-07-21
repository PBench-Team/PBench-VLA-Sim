"""Validate desk_place_all EEF columns before enabling EEF training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.eef_pose import EefPoseHelper  # noqa: E402
from tasks.common.expert_lib import Arm  # noqa: E402
from tasks.common.recorder import ACTION_KEY, EEF_ACTION_KEY, EEF_STATE_KEY, STATE_KEY  # noqa: E402
from tasks.desk_place_all.scene import SceneSpec, make_env  # noqa: E402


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


def _vector_column(path: Path, column: str) -> np.ndarray:
    table = pq.read_table(path, columns=[column])
    return np.asarray(table[column].to_pylist(), dtype=np.float32)


def _successful_trials(dataset: Path) -> dict[int, dict]:
    out = {}
    with (dataset / "meta" / "trials.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("success") and row.get("episode_index") is not None:
                out[int(row["episode_index"])] = row
    return out


def validate_dataset(dataset: Path, *, fk_episodes: int) -> dict:
    episode_rows = [
        json.loads(line)
        for line in (dataset / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    trials = _successful_trials(dataset)
    wrap_counts = {EEF_STATE_KEY: 0, EEF_ACTION_KEY: 0}
    ranges = {
        STATE_KEY: [],
        ACTION_KEY: [],
        EEF_STATE_KEY: [],
        EEF_ACTION_KEY: [],
    }
    gripper_max_abs_diff = 0.0
    fk_position_max_m = 0.0
    fk_rpy_max_rad = 0.0
    fk_checked = 0

    for episode in episode_rows:
        episode_index = int(episode["episode_index"])
        parquet = dataset / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
        pos_state = _vector_column(parquet, STATE_KEY)
        pos_action = _vector_column(parquet, ACTION_KEY)
        eef_state = _vector_column(parquet, EEF_STATE_KEY)
        eef_action = _vector_column(parquet, EEF_ACTION_KEY)
        for key, values in (
            (STATE_KEY, pos_state),
            (ACTION_KEY, pos_action),
            (EEF_STATE_KEY, eef_state),
            (EEF_ACTION_KEY, eef_action),
        ):
            ranges[key].append(np.stack([values.min(axis=0), values.max(axis=0)]))
        for key, values in ((EEF_STATE_KEY, eef_state), (EEF_ACTION_KEY, eef_action)):
            rpy_delta = np.abs(np.diff(values[:, 3:6], axis=0))
            wrap_counts[key] += int(np.sum(rpy_delta > np.pi))
        gripper_max_abs_diff = max(
            gripper_max_abs_diff,
            float(np.max(np.abs(pos_state[:, 5] - eef_state[:, 6]))),
            float(np.max(np.abs(pos_action[:, 5] - eef_action[:, 6]))),
        )

        if fk_checked < fk_episodes:
            trial = trials.get(episode_index)
            if trial is None:
                raise RuntimeError(f"missing successful trial row for episode {episode_index}")
            env = make_env(scene_spec=_scene_from_trial(trial["trial"]))
            try:
                arm = Arm(env.model, env.data)
                helper = EefPoseHelper(env.model, arm)
                if trial["trial"].get("initial_qpos_rad"):
                    initial = np.asarray(trial["trial"]["initial_qpos_rad"], dtype=np.float64)
                    env.data.qpos[arm.qadr] = initial
                    env.data.ctrl[arm.aids] = np.clip(initial, arm.lo, arm.hi)
                    mujoco.mj_forward(env.model, env.data)
                for joints, expected in zip(pos_action, eef_action, strict=True):
                    actual = helper.pose_from_joints(env.data, joints)
                    fk_position_max_m = max(
                        fk_position_max_m,
                        float(np.linalg.norm(actual[:3] - expected[:3])),
                    )
                    fk_rpy_max_rad = max(
                        fk_rpy_max_rad,
                        float(np.max(np.abs(actual[3:6] - expected[3:6]))),
                    )
                fk_checked += 1
            finally:
                env.close()

    range_report = {}
    for key, values in ranges.items():
        stacked = np.stack(values)
        range_report[key] = {
            "min": stacked[:, 0, :].min(axis=0).tolist(),
            "max": stacked[:, 1, :].max(axis=0).tolist(),
        }
    report = {
        "dataset": str(dataset),
        "episodes": len(episode_rows),
        "wrap_counts": wrap_counts,
        "range_report": range_report,
        "gripper_max_abs_diff": gripper_max_abs_diff,
        "fk_checked_episodes": fk_checked,
        "fk_position_max_m": fk_position_max_m,
        "fk_rpy_max_rad": fk_rpy_max_rad,
        "pass": bool(
            all(count == 0 for count in wrap_counts.values())
            and gripper_max_abs_diff <= 1e-8
            and fk_position_max_m < 1e-6
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--fk-episodes", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tasks/desk_place_all/feasibility/eef_columns_report.json"),
    )
    args = parser.parse_args()
    report = validate_dataset(args.dataset, fk_episodes=args.fk_episodes)
    text = json.dumps(report, indent=2)
    print(text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    if not report["pass"]:
        raise SystemExit("EEF column validation failed.")


if __name__ == "__main__":
    main()
