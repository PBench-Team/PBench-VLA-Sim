"""采集台的核心：常驻 25 Hz 控制环 + 录制状态机。

设计要点（对齐真机 collect-studio）：**控制环与录制解耦**。遥操线程一旦起来就一直跑
（读 leader → 写 ctrl → 推进物理 → 发布预览快照），``state`` 只决定这一帧是否落盘。
好处是界面永远有实时画面、随时可开录、暂停零成本。

采集台**不做任何自动判据** —— 不 import 任务的 ``success.py``，不做接触审计、穿透检查
或回位检查。一条 episode 成不成立，完全由人按 Enter 决定。唯一保留的限制是把 leader
映射值 clip 到执行器 ctrlrange，那是物理必需，不是质量门禁。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim_collect_studio import library
from sim_collect_studio.gl import RENDER_LOCK
from sim_collect_studio.leader import (
    DEFAULT_LEADER_ID,
    DEFAULT_WRIST_ROLL_OFFSET_DEG,
    LeaderSource,
    open_leader,
)
from sim_collect_studio.paths import staging_root
from sim_collect_studio.registry import (
    FAMILIES,
    StudioTask,
    TaskWorld,
    get_task,
    open_world,
)
from sim_collect_studio.views import PreviewService
from tasks.common.arm import Arm
from tasks.common.leader_map import (
    DATASET_FPS,
    LeaderActionMapper,
    physics_steps_per_sample,
)


# 与专家采集完全一致的因果次序，导出的数据才与脚本专家数据同构。
RECORDING_MODE = "causal_pre_step_state_snapshot_offline_render"
OBSERVATION_ACTION_ALIGNMENT = "pre_step_observation_with_pending_control"
INITIAL_POSE_MODE = "leader_synchronized_per_attempt"
QUALITY_GATE = "human_only"

MIN_SAVEABLE_FRAMES = 5
DEFAULT_FAMILY = "microwave"


class StudioError(RuntimeError):
    """用户可读的操作错误，直接回给前端。"""


class StudioSession:
    """一个采集台进程的全部可变状态。"""

    def __init__(self, *, family: str = DEFAULT_FAMILY) -> None:
        self.session_id = library.new_session_id()
        self.state = "idle"  # idle | rec | paused
        self.phase = "未启动"
        self.teleop_on = False
        self.teleop_starting = False
        self.last_error: str | None = None
        self.loop_hz = 0.0
        self.overruns = 0

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._loop_ready = threading.Event()
        self._thread: threading.Thread | None = None

        self.world: TaskWorld | None = None
        self.task: StudioTask | None = None
        self.preview: PreviewService | None = None
        self.arm: Arm | None = None
        self.mapper: LeaderActionMapper | None = None
        self.leader: LeaderSource | None = None
        self.leader_label = ""
        self.wrist_roll_offset_deg = DEFAULT_WRIST_ROLL_OFFSET_DEG
        self.physics_steps = 0

        # 录制缓冲
        self._rows: list[tuple[np.ndarray, ...]] = []
        self._episode_id: str | None = None
        self._episode_dir: Path | None = None
        self._episode_initial_qpos: list[float] = []
        self.encode_queue: deque[dict[str, Any]] = deque(maxlen=32)

        self._pending_family = family
        library.recover_staging(family)

    # ------------------------------------------------------------------
    # 场景 / 任务
    # ------------------------------------------------------------------
    def ensure_world(self, family: str) -> TaskWorld:
        """按需编译一个任务族的场景；跨族切换会重新编译（数秒）。"""
        if family not in FAMILIES:
            raise StudioError(f"未知任务族 {family!r}")
        with self._lock:
            if self.world is not None and self.world.family == family:
                return self.world
            recording = self.state != "idle"
        if recording:
            raise StudioError("录制中不能切换任务族，请先保存或丢弃当前 episode")

        self.phase = f"编译 {family} 场景…"
        world = open_world(family)
        preview = PreviewService(world.model)
        with self._lock:
            old_world, old_preview = self.world, self.preview
            self.world = world
            self.preview = preview
            self.arm = Arm(world.model, world.data)
            self.physics_steps = physics_steps_per_sample(world.model, DATASET_FPS)
            self.mapper = LeaderActionMapper(
                self.arm, wrist_roll_offset_deg=self.wrist_roll_offset_deg
            )
            self.task = None
        if old_preview is not None:
            old_preview.stop()
        if old_world is not None:
            with RENDER_LOCK:
                old_world.close()
        preview.start()
        library.recover_staging(family)
        self.phase = f"{family} 场景就绪"
        return world

    def select_task(self, family: str, task_id: str) -> StudioTask:
        """选任务。同族内是瞬时的（不重编译），跨族才重新编译场景。"""
        with self._lock:
            if self.state != "idle":
                raise StudioError("录制中不能切换任务，请先保存或丢弃当前 episode")
        get_task(family, task_id)  # 提前校验
        world = self.ensure_world(family)
        with self._lock:
            task = world.select(task_id)
            self.task = task
            self._resync_robot_to_leader_locked()
            self._publish_locked()
        return task

    def reset_scene(self) -> None:
        """回到当前任务的初态，并把机器人重新同步到 leader 当前姿态（避免甩臂）。"""
        with self._lock:
            if self.state == "rec":
                raise StudioError("录制中不能重置场景，请先暂停")
            if self.world is None or self.task is None:
                raise StudioError("还没有选择任务")
            self.world.reset()
            self._resync_robot_to_leader_locked()
            self._publish_locked()

    # ------------------------------------------------------------------
    # 遥操生命周期
    # ------------------------------------------------------------------
    def start_teleop(
        self,
        *,
        fake: bool = False,
        port: str | None = None,
        leader_id: str = DEFAULT_LEADER_ID,
        wrist_roll_offset_deg: float = DEFAULT_WRIST_ROLL_OFFSET_DEG,
    ) -> None:
        """立即返回，后台完成「连 leader → 同步初态 → 起 25 Hz 环」。"""
        with self._lock:
            if self.teleop_on or self.teleop_starting:
                raise StudioError("遥操已经在运行或正在启动")
            self.teleop_starting = True
            self.last_error = None
            self.wrist_roll_offset_deg = float(wrist_roll_offset_deg)

        threading.Thread(
            target=self._start_teleop_worker,
            args=(fake, port, leader_id),
            name="studio-teleop-start",
            daemon=True,
        ).start()

    def _start_teleop_worker(
        self, fake: bool, port: str | None, leader_id: str
    ) -> None:
        try:
            self.phase = "准备场景…"
            self.ensure_world(self._pending_family)
            if self.task is None:
                first = next(
                    task
                    for task in _family_tasks(self._pending_family)
                    if task.family == self._pending_family
                )
                self.select_task(first.family, first.task_id)

            self.phase = "连接 leader…"
            leader = open_leader(fake=fake, port=port, leader_id=leader_id)

            with self._lock:
                self.leader = leader
                self.leader_label = "fake" if fake else f"{port} ({leader_id})"
                assert self.arm is not None
                self.mapper = LeaderActionMapper(
                    self.arm, wrist_roll_offset_deg=self.wrist_roll_offset_deg
                )
                self.phase = "同步机器人到 leader 姿态…"
                self._resync_robot_to_leader_locked()
                self._publish_locked()

            self.phase = "启动 25 Hz 控制环…"
            self._loop_ready.clear()
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name="studio-teleop", daemon=True
            )
            self._thread.start()
            if not self._loop_ready.wait(timeout=5.0):
                raise StudioError("控制环启动超时")

            with self._lock:
                self.teleop_on = True
                self.teleop_starting = False
            self.phase = "遥操运行中"
        except Exception as error:  # noqa: BLE001 - 全部转成前端可见的错误
            self._stop.set()
            with self._lock:
                self.teleop_starting = False
                self.teleop_on = False
                self.last_error = str(error)
            self.phase = "遥操启动失败"
            self._disconnect_leader()

    def stop_teleop(self) -> None:
        """停止控制环。仿真状态原地冻结，不重置场景。"""
        with self._lock:
            if self.state != "idle":
                self.state = "paused"
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)
        self._disconnect_leader()
        with self._lock:
            self.teleop_on = False
        self.phase = "遥操已停止"

    def estop(self) -> None:
        """急停：立刻停控制环，并把当前录制暂停（不丢数据，仍可保存或丢弃）。"""
        self.stop_teleop()
        self.phase = "急停"
        with self._lock:
            self.last_error = "已急停：控制环停止，仿真状态冻结"

    def close(self) -> None:
        self.stop_teleop()
        preview, world = self.preview, self.world
        self.preview, self.world = None, None
        if preview is not None:
            preview.stop()
        if world is not None:
            with RENDER_LOCK:
                world.close()

    # ------------------------------------------------------------------
    # 录制状态机
    # ------------------------------------------------------------------
    def rec_start(self) -> None:
        with self._lock:
            if self.teleop_starting:
                raise StudioError("遥操正在启动，请稍候")
            if not self.teleop_on:
                raise StudioError("请先开始遥操")
            if self.task is None:
                raise StudioError("还没有选择任务")
            if self.state == "rec":
                return
            if self.state == "paused":
                self.state = "rec"
                return
            assert self.arm is not None
            self._episode_id = library.next_episode_id(self.task.family)
            self._episode_dir = library.staging_dir(
                self.task.family, self.session_id, self._episode_id
            )
            self._episode_dir.mkdir(parents=True, exist_ok=True)
            self._episode_initial_qpos = [
                float(value) for value in self.arm.qpos()
            ]
            self._rows = []
            self.state = "rec"

    def rec_pause(self) -> None:
        with self._lock:
            if self.state == "rec":
                self.state = "paused"

    def discard(self) -> None:
        with self._lock:
            directory = self._episode_dir
            self._reset_recording_locked()
        if directory is not None:
            library.discard(directory)

    def save(self) -> dict[str, Any]:
        """保存当前 episode。同步只写 states.npz + meta.json，预览渲染与晋升走后台。"""
        with self._lock:
            if self.state not in ("rec", "paused"):
                raise StudioError("当前没有录制中的 episode")
            if len(self._rows) < MIN_SAVEABLE_FRAMES:
                raise StudioError(
                    f"只有 {len(self._rows)} 帧（少于 {MIN_SAVEABLE_FRAMES}），不予保存"
                )
            assert self.task is not None
            assert self._episode_dir is not None
            assert self._episode_id is not None

            rows = self._rows
            meta = library.EpisodeMeta(
                episode_id=self._episode_id,
                family=self.task.family,
                task_id=self.task.task_id,
                instruction=self.task.instruction,
                session=self.session_id,
                frames=len(rows),
                fps=DATASET_FPS,
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                robot_initial_qpos_rad=list(self._episode_initial_qpos),
                wrist_roll_offset_deg=self.wrist_roll_offset_deg,
                leader_source=self.leader_label,
                encoding=True,
                extra={
                    "recording_mode": RECORDING_MODE,
                    "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
                    "initial_pose_mode": INITIAL_POSE_MODE,
                    "quality_gate": QUALITY_GATE,
                    "physics_steps_per_sample": self.physics_steps,
                },
            )
            directory = self._episode_dir
            job = {
                "episode_id": meta.episode_id,
                "task_id": meta.task_id,
                "frames": meta.frames,
                "state": "encoding",
            }
            self.encode_queue.append(job)
            # 先把录制状态切回 idle，操作者可以立刻录下一条；压缩落盘在锁外做，
            # 长 episode 的 savez_compressed 有几十毫秒，持锁会让控制环溢出。
            self._reset_recording_locked()

        library.write_staged_episode(directory, meta, _stack_rows(rows))

        threading.Thread(
            target=self._finalize,
            args=(directory, meta, job),
            name=f"studio-finalize-{meta.episode_id}",
            daemon=True,
        ).start()
        return job

    def _finalize(
        self, directory: Path, meta: library.EpisodeMeta, job: dict[str, Any]
    ) -> None:
        """后台渲染四宫格审核视频并把 episode 晋升进 library。"""
        from sim_collect_studio.exporter import render_review_video

        try:
            render_review_video(directory, meta)
            meta.encoding = False
            library.write_meta(directory, meta)
            library.promote(directory, meta)
            job["state"] = "done"
        except Exception as error:  # noqa: BLE001 - 记到 job 里给前端看
            job["state"] = "failed"
            job["error"] = str(error)
            with self._lock:
                self.last_error = f"{meta.episode_id} 预览渲染失败：{error}"

    # ------------------------------------------------------------------
    # 25 Hz 控制环
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        period = 1.0 / DATASET_FPS
        next_deadline = time.perf_counter()
        ticks = 0
        last_stat = time.perf_counter()
        try:
            while not self._stop.is_set():
                # 整拍都在锁里：既保证每拍原子地取到一致的 world / arm / mapper（跨任务族
                # 切换会把它们整组换掉），也保证 mj_step 不会与 env.reset() / 初态同步并发
                # 改同一个 MjData —— 那是未定义行为，实测会偶发 SIGBUS。
                # 40 个 mj_step 只要 0.9 ms，占 40 ms 周期不到 3%，持锁代价可以忽略。
                with self._lock:
                    world = self.world
                    arm = self.arm
                    leader = self.leader
                    mapper = self.mapper
                    preview = self.preview
                    physics_steps = self.physics_steps
                    if (
                        world is None
                        or arm is None
                        or leader is None
                        or mapper is None
                    ):
                        break
                    model, data = world.model, world.data
                    action = mapper.map(leader.get_action())
                    observation = arm.qpos().astype(np.float32)

                    if self.state == "rec":
                        self._rows.append(
                            (
                                data.qpos.copy(),
                                data.qvel.copy(),
                                data.ctrl.copy(),
                                np.float64(data.time),
                                observation.copy(),
                                action.astype(np.float32),
                            )
                        )

                    data.ctrl[arm.aids] = action
                    for _ in range(physics_steps):
                        mujoco.mj_step(model, data)

                    if preview is not None:
                        preview.publish(data)
                self._loop_ready.set()

                ticks += 1
                now = time.perf_counter()
                if now - last_stat >= 1.0:
                    self.loop_hz = ticks / (now - last_stat)
                    ticks, last_stat = 0, now

                next_deadline += period
                delay = next_deadline - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    self.overruns += 1
                    next_deadline = time.perf_counter()
        except Exception as error:  # noqa: BLE001 - 控制环异常必须可见
            with self._lock:
                self.last_error = f"控制环异常：{error}"
                self.teleop_on = False
                if self.state == "rec":
                    self.state = "paused"
            self.phase = "控制环异常"
            self._loop_ready.set()

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _resync_robot_to_leader_locked(self) -> None:
        """把仿真机器人瞬移到 leader 当前姿态。

        只 clip 到执行器 ctrlrange（物理必需），**不做碰撞检查、不做任何拒绝**。
        """
        if self.world is None or self.arm is None:
            return
        leader, mapper = self.leader, self.mapper
        if leader is None or mapper is None:
            return
        target = mapper.map(leader.get_action())
        data, arm = self.world.data, self.arm
        data.qpos[arm.qadr] = target
        data.qvel[arm.dadr] = 0.0
        data.ctrl[arm.aids] = target
        mujoco.mj_forward(self.world.model, data)

    def _publish_locked(self) -> None:
        if self.preview is not None and self.world is not None:
            self.preview.publish(self.world.data)

    def _reset_recording_locked(self) -> None:
        self._rows = []
        self._episode_id = None
        self._episode_dir = None
        self._episode_initial_qpos = []
        self.state = "idle"

    def _disconnect_leader(self) -> None:
        leader = self.leader
        self.leader = None
        if leader is None:
            return
        try:
            leader.disconnect()
        except Exception:  # noqa: BLE001 - 断开失败不该掩盖真正的错误
            pass

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            frames = len(self._rows)
            task = self.task
            preview = self.preview
            family = self.world.family if self.world is not None else None
            return {
                "session": self.session_id,
                "phase": self.phase,
                "teleop_on": self.teleop_on,
                "teleop_starting": self.teleop_starting,
                "state": self.state,
                "frames": frames,
                "elapsed_s": frames / DATASET_FPS,
                "fps": DATASET_FPS,
                "loop_hz": round(self.loop_hz, 2),
                "render_hz": round(preview.render_hz, 2) if preview else 0.0,
                "overruns": self.overruns,
                "family": family,
                "task": task.to_dict() if task is not None else None,
                "leader": self.leader_label,
                "wrist_roll_offset_deg": self.wrist_roll_offset_deg,
                "last_error": self.last_error or (preview.error if preview else None),
                "encode_queue": list(self.encode_queue),
                "free_camera": preview.free_camera_state() if preview else {},
                "staging_root": str(staging_root(family)) if family else "",
            }


def _family_tasks(family: str) -> list[StudioTask]:
    from sim_collect_studio.registry import list_tasks

    return [task for task in list_tasks() if task.family == family]


def _stack_rows(rows: list[tuple[np.ndarray, ...]]) -> dict[str, np.ndarray]:
    qpos, qvel, ctrl, sim_time, pos_state, pos_action = zip(*rows, strict=True)
    return {
        "qpos": np.asarray(qpos, dtype=np.float64),
        "qvel": np.asarray(qvel, dtype=np.float64),
        "ctrl": np.asarray(ctrl, dtype=np.float64),
        "sim_time": np.asarray(sim_time, dtype=np.float64),
        "pos_state": np.asarray(pos_state, dtype=np.float32),
        "pos_action": np.asarray(pos_action, dtype=np.float32),
    }


__all__ = [
    "INITIAL_POSE_MODE",
    "MIN_SAVEABLE_FRAMES",
    "OBSERVATION_ACTION_ALIGNMENT",
    "QUALITY_GATE",
    "RECORDING_MODE",
    "StudioError",
    "StudioSession",
]
