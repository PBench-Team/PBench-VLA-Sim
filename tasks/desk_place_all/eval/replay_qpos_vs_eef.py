"""Physical closed-loop replay comparing joint (pos_action) vs EEF->IK execution.

Both routes replay the same recorded expert episode through real physics:

- joint route: feed the recorded ``pos_action`` directly as ctrl (the zero-model-
  error baseline of the joint action space);
- eef route: feed the recorded ``eef_action`` through ``EefIkAdapter`` (stateful
  warm start, exactly like closed-loop eval) and execute the reconstructed joint
  commands (the zero-model-error baseline of the EEF action space).

The difference between the two runs is the pure IK execution loss of the EEF
route. Videos, per-frame traces, and a JSON report are saved for analysis.
"""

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

from tasks.common.eef_pose import EefPoseHelper, euler_to_mat  # noqa: E402
from tasks.common.expert_lib import SUBSTEPS, Arm  # noqa: E402
from tasks.common.recorder import ACTION_KEY, EEF_ACTION_KEY  # noqa: E402
from tasks.desk_place_all.eval.eef_ik_adapter import EefIkAdapter  # noqa: E402
from tasks.desk_place_all.scene import SceneSpec, make_env  # noqa: E402

INFO_EVERY_FRAMES = 25
BORDER_PX = 6
ROUTE_COLORS = {"joint": (60, 170, 60), "eef": (235, 140, 30)}
IK_FAIL_COLOR = (220, 40, 40)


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
    with (dataset / "meta" / "trials.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("success") and row.get("episode_index") is not None:
                trials.append(row)
    trials.sort(key=lambda row: int(row["episode_index"]))
    return trials


def _vector_column(path: Path, column: str) -> np.ndarray:
    table = pq.read_table(path, columns=[column])
    return np.asarray(table[column].to_pylist(), dtype=np.float32)


def _rotation_angle(a_rpy: np.ndarray, b_rpy: np.ndarray) -> float:
    delta = euler_to_mat(a_rpy).T @ euler_to_mat(b_rpy)
    cos_angle = np.clip((float(np.trace(delta)) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_angle))


def _load_imageio():
    import imageio.v2 as imageio

    return imageio


def _label_frame(
    frame: np.ndarray,
    text: str,
    border_color: tuple[int, int, int],
) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    out = frame.copy()
    out[:BORDER_PX, :] = border_color
    out[-BORDER_PX:, :] = border_color
    out[:, :BORDER_PX] = border_color
    out[:, -BORDER_PX:] = border_color
    image = Image.fromarray(out)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    draw.rectangle((BORDER_PX, BORDER_PX, 360, 40), fill=(0, 0, 0))
    draw.text((BORDER_PX + 6, BORDER_PX + 4), text, fill=(255, 255, 255), font=font)
    return np.asarray(image)


def _render_route_frame(env, label: str, border_color: tuple[int, int, int]) -> np.ndarray:
    images = env.render_cameras()
    composed = np.concatenate(
        [images["overhead_left_camera"], images["wrist_camera"]],
        axis=1,
    )
    return _label_frame(composed, label, border_color)


class _EpisodeRun:
    """One physical replay of an episode under a per-frame command source."""

    def __init__(self, trial_row: dict, route: str, video_path: Path, fps: int) -> None:
        self.route = route
        self.env = make_env(scene_spec=_scene_from_trial(trial_row["trial"]))
        self.arm = Arm(self.env.model, self.env.data)
        initial = trial_row["trial"].get("initial_qpos_rad")
        if initial:
            self.arm.init_rest(settle=0, pose=np.asarray(initial, dtype=np.float64))
        self.helper = EefPoseHelper(self.env.model, self.arm)
        imageio = _load_imageio()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(video_path, fps=fps, macro_block_size=1)

    def step_command(self, command: np.ndarray, label: str, ik_failed: bool = False) -> None:
        clipped = np.clip(np.asarray(command, dtype=np.float64), self.arm.lo, self.arm.hi)
        self.env.data.ctrl[self.arm.aids] = clipped
        for _ in range(2):
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.env.model, self.env.data)
        color = IK_FAIL_COLOR if ik_failed else ROUTE_COLORS[self.route]
        self.writer.append_data(_render_route_frame(self.env, label, color))

    def achieved(self) -> tuple[np.ndarray, np.ndarray]:
        qpos = self.env.data.qpos[self.arm.qadr].copy()
        return qpos, self.helper.pose_from_data(self.env.data, qpos[5])

    def info(self) -> dict:
        return self.env.get_info()

    def close(self) -> None:
        self.writer.close()
        self.env.close()


def replay_episode(
    dataset: Path,
    trial_row: dict,
    output_dir: Path,
    fps: int,
) -> dict:
    episode_index = int(trial_row["episode_index"])
    parquet = dataset / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet"
    pos_actions = _vector_column(parquet, ACTION_KEY)
    eef_actions = _vector_column(parquet, EEF_ACTION_KEY)
    n_frames = len(pos_actions)
    videos_dir = output_dir / "videos"
    traces: dict[str, np.ndarray] = {}

    runs = {}
    for route in ("joint", "eef"):
        runs[route] = _EpisodeRun(
            trial_row,
            route,
            videos_dir / f"episode_{episode_index:03d}_{route}.mp4",
            fps,
        )

    joint_run, eef_run = runs["joint"], runs["eef"]
    adapter = EefIkAdapter(eef_run.env.model, eef_run.env.data, eef_run.arm)

    achieved_qpos = {route: np.zeros((n_frames, 6)) for route in runs}
    achieved_tcp = {route: np.zeros((n_frames, 7)) for route in runs}
    placed_timeline = {route: [] for route in runs}
    cmd_joint_abs_err = np.zeros((n_frames, 6))
    cmd_tcp_pos_err = np.zeros(n_frames)
    cmd_tcp_rot_err = np.zeros(n_frames)
    ik_resid = np.zeros(n_frames)
    ik_failed_flags = np.zeros(n_frames, dtype=bool)
    eef_commands = np.zeros((n_frames, 6))

    try:
        for t in range(n_frames):
            joint_command = pos_actions[t].astype(np.float64)
            eef_command, resid, failed = adapter.command_from_eef(eef_actions[t])
            eef_commands[t] = eef_command
            ik_resid[t] = resid
            ik_failed_flags[t] = failed

            cmd_joint_abs_err[t] = np.abs(eef_command - joint_command)
            pose_joint = joint_run.helper.pose_from_joints(joint_run.env.data, joint_command)
            pose_eef = eef_run.helper.pose_from_joints(eef_run.env.data, eef_command)
            cmd_tcp_pos_err[t] = float(np.linalg.norm(pose_eef[:3] - pose_joint[:3]))
            cmd_tcp_rot_err[t] = _rotation_angle(pose_joint[3:6], pose_eef[3:6])

            joint_run.step_command(
                joint_command,
                f"JOINT pos_action  ep{episode_index:03d}  f{t:04d}",
            )
            eef_run.step_command(
                eef_command,
                f"EEF->IK eef_action  ep{episode_index:03d}  f{t:04d}",
                ik_failed=failed,
            )
            for route, run in runs.items():
                achieved_qpos[route][t], achieved_tcp[route][t] = run.achieved()
            if t % INFO_EVERY_FRAMES == 0 or t == n_frames - 1:
                for route, run in runs.items():
                    placed_timeline[route].append(
                        (t, int(run.info()["num_correctly_placed"]))
                    )

        final_info = {route: run.info() for route, run in runs.items()}
    finally:
        for run in runs.values():
            run.close()

    exec_tcp_div = np.linalg.norm(
        achieved_tcp["eef"][:, :3] - achieved_tcp["joint"][:, :3],
        axis=1,
    )
    exec_qpos_div = np.max(
        np.abs(achieved_qpos["eef"][:, :5] - achieved_qpos["joint"][:, :5]),
        axis=1,
    )

    traces_path = output_dir / "traces" / f"episode_{episode_index:03d}.npz"
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    traces.update(
        pos_action=pos_actions,
        eef_action=eef_actions,
        eef_command=eef_commands,
        cmd_joint_abs_err=cmd_joint_abs_err,
        cmd_tcp_pos_err=cmd_tcp_pos_err,
        cmd_tcp_rot_err=cmd_tcp_rot_err,
        ik_resid=ik_resid,
        ik_failed=ik_failed_flags,
        achieved_qpos_joint=achieved_qpos["joint"],
        achieved_qpos_eef=achieved_qpos["eef"],
        achieved_tcp_joint=achieved_tcp["joint"],
        achieved_tcp_eef=achieved_tcp["eef"],
        exec_tcp_div=exec_tcp_div,
        exec_qpos_div=exec_qpos_div,
        placed_timeline_joint=np.asarray(placed_timeline["joint"], dtype=np.int64),
        placed_timeline_eef=np.asarray(placed_timeline["eef"], dtype=np.int64),
    )
    np.savez_compressed(traces_path, **traces)

    def _stats(values: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    return {
        "episode_index": episode_index,
        "seed": int(trial_row.get("seed") or trial_row["trial"].get("seed") or -1),
        "frames": int(n_frames),
        "scene": trial_row["trial"]["scene"],
        "success": {route: bool(final_info[route]["success"]) for route in runs},
        "num_correctly_placed": {
            route: int(final_info[route]["num_correctly_placed"]) for route in runs
        },
        "blocks_in_box": {
            route: {
                name: bool(status["in_box"])
                for name, status in final_info[route]["blocks"].items()
            }
            for route in runs
        },
        "command_level": {
            "tcp_pos_err_m": _stats(cmd_tcp_pos_err),
            "tcp_rot_err_rad": _stats(cmd_tcp_rot_err),
            "arm_joint_abs_err_rad_p99_per_channel": np.percentile(
                cmd_joint_abs_err[:, :5], 99, axis=0
            ).tolist(),
            "arm_joint_abs_err_rad_max_per_channel": np.max(
                cmd_joint_abs_err[:, :5], axis=0
            ).tolist(),
            "gripper_abs_err_rad_max": float(np.max(cmd_joint_abs_err[:, 5])),
        },
        "execution_level": {
            "tcp_divergence_m": _stats(exec_tcp_div),
            "arm_qpos_divergence_rad": _stats(exec_qpos_div),
        },
        "ik": {
            "resid_m": _stats(ik_resid),
            "failure_count": int(np.sum(ik_failed_flags)),
            "divergence": bool(adapter.stats.divergence),
        },
        "placed_timeline": {
            route: placed_timeline[route] for route in runs
        },
    }


def compose_side_by_side(output_dir: Path, episode_index: int, fps: int) -> Path:
    imageio = _load_imageio()
    videos_dir = output_dir / "videos"
    top = imageio.get_reader(videos_dir / f"episode_{episode_index:03d}_joint.mp4")
    bottom = imageio.get_reader(videos_dir / f"episode_{episode_index:03d}_eef.mp4")
    out_path = videos_dir / f"episode_{episode_index:03d}_side_by_side.mp4"
    writer = imageio.get_writer(out_path, fps=fps, macro_block_size=1)
    try:
        for frame_top, frame_bottom in zip(top, bottom):
            writer.append_data(np.concatenate([frame_top, frame_bottom], axis=0))
    finally:
        writer.close()
        top.close()
        bottom.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="episode indices; default = all N=3 episodes in the dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default: tasks/desk_place_all/eval/results/qpos_vs_eef_replay_<dataset name>",
    )
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    trials = _successful_trials(args.dataset)
    if args.episodes is None:
        selected = [
            row for row in trials if len(row["trial"]["scene"]["shapes"]) == 3
        ]
    else:
        wanted = set(args.episodes)
        selected = [row for row in trials if int(row["episode_index"]) in wanted]
    if not selected:
        raise SystemExit("no matching episodes found")

    output_dir = args.output_dir or (
        HERE / "results" / f"qpos_vs_eef_replay_{args.dataset.name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for trial_row in selected:
        episode_index = int(trial_row["episode_index"])
        print(f"replaying episode {episode_index} ({trial_row['trial']['scene']['shapes']}) ...")
        report = replay_episode(args.dataset, trial_row, output_dir, args.fps)
        compose_side_by_side(output_dir, episode_index, args.fps)
        reports.append(report)
        print(
            f"  joint success={report['success']['joint']} "
            f"eef success={report['success']['eef']} "
            f"cmd_tcp_p99={report['command_level']['tcp_pos_err_m']['p99'] * 1000:.2f}mm "
            f"exec_tcp_p99={report['execution_level']['tcp_divergence_m']['p99'] * 1000:.2f}mm "
            f"ik_failures={report['ik']['failure_count']}"
        )

    summary = {
        "dataset": str(args.dataset),
        "episodes": [report["episode_index"] for report in reports],
        "joint_success": sum(report["success"]["joint"] for report in reports),
        "eef_success": sum(report["success"]["eef"] for report in reports),
        "total": len(reports),
        "reports": reports,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
