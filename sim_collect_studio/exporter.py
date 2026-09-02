"""离线重放渲染：原始 episode 库 → LeRobot v2.1 数据集。

导出是**纯只读**操作：不改动 library 里的任何 episode，可以用不同组合反复执行。
写盘契约（列名、EEF 语义、modality.json、units、h264 参数、逐条完整性校验）全部复用
``tasks/common/recorder.py::LeRobotV21Writer``，一行不改，保证与脚本专家数据同构。

渲染在调用线程内完成：每次导出/审核都新建一份自己的环境和 ``Renderer``，与实时仿真
线程完全隔离，避免 MuJoCo GL context 跨线程复用。
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim_collect_studio import library
from sim_collect_studio.gl import RENDER_LOCK
from sim_collect_studio.paths import dataset_root
from sim_collect_studio.registry import open_world
from so101_sim_robot.simulation.visualization import CameraView, compose_frame
from tasks.common.arm import Arm
from tasks.common.eef_pose import EefPoseHelper, unwrap_rpy
from tasks.common.leader_map import DATASET_FPS
from tasks.common.recorder import (
    LeRobotV21Writer,
    StepRecord,
    open_video_writer,
)

# 三格并排 + 2 px 分隔 + 28 px info bar，最终 964x256，宽高都是偶数，
# 免掉 imageio 的 macro_block_size 缩放告警。
REVIEW_TILE_W = 320
REVIEW_TILE_H = 228

RECORDING_MODE = "causal_pre_step_state_snapshot_offline_render"
OBSERVATION_ACTION_ALIGNMENT = "pre_step_observation_with_pending_control"
INITIAL_POSE_MODE = "leader_synchronized_per_attempt"
QUALITY_GATE = "human_only"


@dataclass
class _Replay:
    """重放一个任务族所需的一次性环境。用完必须 :meth:`close`。"""

    family: str

    def __post_init__(self) -> None:
        self.world = open_world(self.family)
        self.arm = Arm(self.world.model, self.world.data)
        self.eef = EefPoseHelper(self.world.model, self.arm)

    def frames(
        self, states: dict[str, np.ndarray]
    ) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]:
        """逐帧写回状态、渲染三相机，产出 (images, eef_state, eef_action)。"""
        data = self.world.data
        model = self.world.model
        previous_state_rpy: np.ndarray | None = None
        previous_action_rpy: np.ndarray | None = None
        for index in range(len(states["sim_time"])):
            data.qpos[:] = states["qpos"][index]
            data.qvel[:] = states["qvel"][index]
            data.ctrl[:] = states["ctrl"][index]
            data.time = float(states["sim_time"][index])
            mujoco.mj_forward(model, data)

            eef_state = self.eef.pose_from_joints(data, states["pos_state"][index])
            eef_action = self.eef.pose_from_joints(data, states["pos_action"][index])
            # episode 内解卷绕，避免 atan2 分支跳变被当成 2π 运动。
            if previous_state_rpy is not None:
                eef_state[3:6] = unwrap_rpy(eef_state[3:6], previous_state_rpy)
            if previous_action_rpy is not None:
                eef_action[3:6] = unwrap_rpy(eef_action[3:6], previous_action_rpy)
            previous_state_rpy = eef_state[3:6].copy()
            previous_action_rpy = eef_action[3:6].copy()

            with RENDER_LOCK:
                images = self.world.render_cameras()
            yield images, eef_state, eef_action

    def close(self) -> None:
        with RENDER_LOCK:
            self.world.close()


def _step_records(
    replay: _Replay,
    states: dict[str, np.ndarray],
) -> Iterator[StepRecord]:
    """把重放结果转成数据集的 StepRecord。人按了保存即视为成功。"""
    total = len(states["sim_time"])
    for index, (images, eef_state, eef_action) in enumerate(replay.frames(states)):
        is_last = index == total - 1
        yield StepRecord(
            observation_state=states["pos_state"][index].copy(),
            action=states["pos_action"][index].copy(),
            eef_state=eef_state,
            eef_action=eef_action,
            wrist_image=images["wrist_camera"],
            left_rear_image=images["overhead_left_camera"],
            right_rear_image=images["overhead_right_camera"],
            stage="teleop",
            tcp_pos=[float(value) for value in replay.world.data.site_xpos[replay.arm.tcp]],
            target_pos=[0.0, 0.0, 0.0],
            env_success=is_last,
            effective_success=is_last,
            metrics={"reward": float(is_last)},
        )


def render_review_video(directory: Path, meta: library.EpisodeMeta) -> Path:
    """为一条刚保存的 episode 渲染三路拼接的审核视频。

    审核视频只拼 ``wrist`` / ``left_rear`` / ``right_rear`` 三路 —— 它们就是最终落盘的
    画面，所见即所得；实时预览里的 free 视角是操作辅助，机位不随 episode 保存。
    """
    states = library.load_states(directory)
    output = directory / library.PREVIEW_FILENAME
    replay = _Replay(meta.family)
    try:
        with open_video_writer(output, meta.fps) as writer:
            for index, (images, _state, _action) in enumerate(replay.frames(states)):
                writer.append_data(
                    compose_frame(
                        [
                            CameraView("wrist", images["wrist_camera"]),
                            CameraView("left_rear", images["overhead_left_camera"]),
                            CameraView("right_rear", images["overhead_right_camera"]),
                        ],
                        tile_w=REVIEW_TILE_W,
                        tile_h=REVIEW_TILE_H,
                        step=index,
                        reward=0.0,
                        success=False,
                    )
                )
    finally:
        replay.close()
    return output


def export(
    *,
    family: str,
    name: str,
    episode_ids: list[str] | None = None,
    task_ids: list[str] | None = None,
    output_root: Path | None = None,
    overwrite: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """把 library 里选中的 episode 导出成一个 LeRobot v2.1 数据集。

    ``episode_ids`` 与 ``task_ids`` 都为空表示导出该任务族全部已保存的 episode。
    """
    rows = library.list_episodes(family)
    if task_ids:
        wanted_tasks = set(task_ids)
        rows = [row for row in rows if row["task_id"] in wanted_tasks]
    if episode_ids:
        wanted = set(episode_ids)
        rows = [row for row in rows if row["episode_id"] in wanted]
    if not rows:
        raise ValueError(f"{family} 没有可导出的 episode")

    still_encoding = [row["episode_id"] for row in rows if row.get("encoding")]
    if still_encoding:
        raise ValueError(f"以下 episode 仍在后台编码，请稍候：{still_encoding}")

    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    root = output_root or dataset_root(family, name, timestamp)

    writer = LeRobotV21Writer(root, fps=DATASET_FPS, overwrite=overwrite)
    replay = _Replay(family)
    exported: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for episode_index, row in enumerate(rows):
            if progress is not None:
                progress(episode_index, len(rows), row["episode_id"])
            directory = Path(row["dir"])
            states = library.load_states(directory)
            writer.write_episode(
                episode_index=episode_index,
                records=_step_records(replay, states),
                save_preview=True,
                task=row["instruction"],
            )
            writer.write_trial_result(
                attempt_index=episode_index,
                trial=_trial_payload(row),
                success=True,
                frame_count=int(row["frames"]),
                episode_index=episode_index,
            )
            exported.append(
                {
                    "episode_index": episode_index,
                    "source_episode_id": row["episode_id"],
                    "task_id": row["task_id"],
                    "frames": int(row["frames"]),
                }
            )
            # 每条写完就刷新一次 metadata，中途中断也留下可用的数据集。
            writer.write_metadata(total_episodes=len(exported))
    finally:
        replay.close()

    manifest = {
        "dataset_format": "lerobot_v2.1",
        "source": "sim_collect_studio_leader_teleop",
        "family": family,
        "fps": DATASET_FPS,
        "recording_mode": RECORDING_MODE,
        "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        "initial_pose_mode": INITIAL_POSE_MODE,
        "home_pose_mode": "none",
        "quality_gate": QUALITY_GATE,
        "quality_gate_note": (
            "遥操采集不做自动成功/回位/接触/穿透判据，每条 episode 由人工确认后保存。"
        ),
        "exported_episodes": len(exported),
        "episodes": exported,
        "trashed_episodes": len(
            [
                row
                for row in library.list_episodes(family, include_trash=True)
                if row["status"] == library.STATUS_TRASHED
            ]
        ),
        "export_seconds": round(time.perf_counter() - started, 2),
        "dataset_root": str(root),
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


@dataclass(frozen=True)
class _Trial:
    """``LeRobotV21Writer.write_trial_result`` 要求 trial 有 ``to_dict()``。"""

    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


def _trial_payload(row: dict[str, Any]) -> _Trial:
    return _Trial({
        "source_episode_id": row["episode_id"],
        "family": row["family"],
        "task_id": row["task_id"],
        "instruction": row["instruction"],
        "session": row["session"],
        "created_at": row["created_at"],
        "robot_initial_qpos_rad": row["robot_initial_qpos_rad"],
        "wrist_roll_offset_deg": row["wrist_roll_offset_deg"],
        "leader_source": row["leader_source"],
        "quality_gate": QUALITY_GATE,
        "human_verdict": "saved",
    })


__all__ = ["export", "render_review_video"]
