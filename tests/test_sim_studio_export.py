from __future__ import annotations

import json
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pyarrow.parquet as pq
import pytest

from sim_collect_studio import exporter, library, paths
from sim_collect_studio.leader import FakeLeader
from sim_collect_studio.registry import open_world
from sim_collect_studio.session import QUALITY_GATE, StudioSession
from tasks.common.arm import Arm
from tasks.common.leader_map import DATASET_FPS, LeaderActionMapper


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    return tmp_path


def _record_episode(family: str, task_id: str, frames: int) -> library.EpisodeMeta:
    """用 FakeLeader 合成一条 episode 并直接落进 library，不起控制环线程。"""
    world = open_world(family)
    try:
        arm = Arm(world.model, world.data)
        mapper = LeaderActionMapper(arm, wrist_roll_offset_deg=0.0)
        leader = FakeLeader()
        leader.connect()
        world.select(task_id)

        rows = []
        for _ in range(frames):
            action = mapper.map(leader.get_action())
            observation = arm.qpos().astype(np.float32)
            rows.append(
                (
                    world.data.qpos.copy(),
                    world.data.qvel.copy(),
                    world.data.ctrl.copy(),
                    np.float64(world.data.time),
                    observation,
                    action.astype(np.float32),
                )
            )
            world.data.ctrl[arm.aids] = action
            import mujoco

            for _ in range(40):
                mujoco.mj_step(world.model, world.data)

        qpos, qvel, ctrl, sim_time, pos_state, pos_action = zip(*rows, strict=True)
        arrays = {
            "qpos": np.asarray(qpos),
            "qvel": np.asarray(qvel),
            "ctrl": np.asarray(ctrl),
            "sim_time": np.asarray(sim_time),
            "pos_state": np.asarray(pos_state, dtype=np.float32),
            "pos_action": np.asarray(pos_action, dtype=np.float32),
        }
        from sim_collect_studio.registry import get_task

        task = get_task(family, task_id)
        meta = library.EpisodeMeta(
            episode_id=library.next_episode_id(family),
            family=family,
            task_id=task_id,
            instruction=task.instruction,
            session="2026-08-16_1200",
            frames=frames,
            fps=DATASET_FPS,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            robot_initial_qpos_rad=[float(v) for v in pos_state[0]],
            wrist_roll_offset_deg=0.0,
            leader_source="fake",
        )
        directory = library.staging_dir(family, meta.session, meta.episode_id)
        library.write_staged_episode(directory, meta, arrays)
        library.promote(directory, meta)
        return meta
    finally:
        world.close()


def test_export_writes_the_v21_contract(artifacts):
    _record_episode("microwave", "turn_knob_left_to_right", frames=6)
    manifest = exporter.export(family="microwave", name="unit")
    root = Path(manifest["dataset_root"])
    assert root.is_relative_to(artifacts), "导出必须落在 artifacts 根下"

    info = json.loads((root / "meta/info.json").read_text())
    assert info["robot_type"] == "sim_so101"
    assert info["fps"] == DATASET_FPS
    assert info["codebase_version"] == "v2.1"
    assert info["total_episodes"] == 1
    assert info["total_frames"] == 6

    features = info["features"]
    assert features["observation.pos_state"]["shape"] == [6]
    assert features["pos_action"]["shape"] == [6]
    assert features["observation.eef_state"]["shape"] == [7]
    assert features["eef_action"]["shape"] == [7]
    for role in ("wrist", "left_rear", "right_rear"):
        video = features[f"observation.images.{role}"]
        assert video["dtype"] == "video"
        assert video["shape"] == [480, 640, 3]
    # units 段是仿真数据集的物理量注解，必须存在。
    assert "units" in info

    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == 6
    for column, width in (
        ("observation.pos_state", 6),
        ("pos_action", 6),
        ("observation.eef_state", 7),
        ("eef_action", 7),
    ):
        field = table.schema.field(column)
        assert field.type.list_size == width
        assert str(field.type.value_type) == "float"

    modality = json.loads((root / "meta/modality.json").read_text())
    assert sorted(modality["video"]) == ["left_rear", "right_rear", "wrist"]
    assert modality["state"]["eef_rotation"]["rotation_type"] == "euler_angles_rpy"

    # 三路视频帧数必须与 parquet 行数一致（writer 内部也会校验，这里再断一次）。
    for role in ("wrist", "left_rear", "right_rear"):
        path = root / f"videos/chunk-000/observation.images.{role}/episode_000000.mp4"
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
        assert count == 6


def test_export_records_human_only_gate(artifacts):
    meta = _record_episode("microwave", "turn_knob_left_to_right", frames=5)
    manifest = exporter.export(family="microwave", name="unit")
    root = Path(manifest["dataset_root"])

    assert manifest["quality_gate"] == QUALITY_GATE == "human_only"
    assert manifest["exported_episodes"] == 1
    assert manifest["episodes"][0]["source_episode_id"] == meta.episode_id

    trials = [
        json.loads(line)
        for line in (root / "meta/trials.jsonl").read_text().splitlines()
    ]
    assert len(trials) == 1
    assert trials[0]["success"] is True
    assert trials[0]["episode_index"] == 0
    assert trials[0]["trial"]["quality_gate"] == "human_only"
    assert trials[0]["trial"]["human_verdict"] == "saved"
    assert trials[0]["trial"]["source_episode_id"] == meta.episode_id


def test_export_carries_every_task_instruction(artifacts):
    _record_episode("microwave", "turn_knob_left_to_right", frames=5)
    _record_episode("microwave", "open_door", frames=5)
    manifest = exporter.export(family="microwave", name="unit")
    root = Path(manifest["dataset_root"])

    tasks = [
        json.loads(line)
        for line in (root / "meta/tasks.jsonl").read_text().splitlines()
    ]
    assert {row["task"] for row in tasks} == {
        "Turn the microwave knob clockwise from left to right.",
        "Open the microwave door.",
    }
    episodes = [
        json.loads(line)
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
    ]
    assert [row["episode_index"] for row in episodes] == [0, 1]


def test_export_skips_trashed_and_refuses_empty(artifacts):
    meta = _record_episode("microwave", "turn_knob_left_to_right", frames=5)
    library.move_episode("microwave", meta.episode_id, to_trash=True)
    with pytest.raises(ValueError, match="没有可导出"):
        exporter.export(family="microwave", name="unit")


def test_export_selection_filters_by_task(artifacts):
    _record_episode("microwave", "turn_knob_left_to_right", frames=5)
    _record_episode("microwave", "open_door", frames=5)
    manifest = exporter.export(family="microwave", name="unit", task_ids=["open_door"])
    assert manifest["exported_episodes"] == 1
    assert manifest["episodes"][0]["task_id"] == "open_door"


def test_eef_rotation_is_unwrapped_within_the_episode(artifacts):
    """RPY 必须逐帧解卷绕，否则 atan2 分支跳变会被当成 2π 运动。"""
    _record_episode("toaster", "press_black", frames=12)
    manifest = exporter.export(family="toaster", name="unit")
    table = pq.read_table(
        Path(manifest["dataset_root"]) / "data/chunk-000/episode_000000.parquet"
    )
    rpy = np.asarray(table.column("observation.eef_state").to_pylist())[:, 3:6]
    steps = np.abs(np.diff(rpy, axis=0))
    assert np.all(steps < np.pi), f"存在 2π 跳变：{steps.max()}"


def test_studio_session_records_at_25hz_and_saves(artifacts):
    """端到端：假 leader → 录制 → 保存 → 后台渲染 → 进 library。"""
    session = StudioSession(family="microwave")
    try:
        session.start_teleop(fake=True)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if session.teleop_on or session.last_error:
                break
            time.sleep(0.05)
        assert session.teleop_on, session.last_error

        session.select_task("microwave", "turn_knob_left_to_right")
        session.rec_start()
        time.sleep(1.5)
        status = session.status()
        assert status["state"] == "rec"
        # 1.5 s @ 25 Hz ≈ 37 帧，给足调度余量。
        assert 25 <= status["frames"] <= 50

        job = session.save()
        assert session.status()["state"] == "idle"
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and job["state"] == "encoding":
            time.sleep(0.1)
        assert job["state"] == "done", job

        rows = library.list_episodes("microwave")
        assert len(rows) == 1
        assert rows[0]["task_id"] == "turn_knob_left_to_right"
        assert rows[0]["has_preview"]
        assert rows[0]["extra"]["quality_gate"] == "human_only"
    finally:
        session.close()


def test_studio_session_discard_leaves_nothing(artifacts):
    session = StudioSession(family="microwave")
    try:
        session.start_teleop(fake=True)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not session.teleop_on:
            if session.last_error:
                break
            time.sleep(0.05)
        assert session.teleop_on, session.last_error

        session.rec_start()
        time.sleep(0.5)
        session.discard()
        assert session.status()["state"] == "idle"
        assert library.list_episodes("microwave", include_trash=True) == []
    finally:
        session.close()


def test_studio_session_refuses_to_save_a_too_short_episode(artifacts):
    from sim_collect_studio.session import StudioError

    session = StudioSession(family="microwave")
    try:
        session.start_teleop(fake=True)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not session.teleop_on:
            if session.last_error:
                break
            time.sleep(0.05)
        assert session.teleop_on, session.last_error

        session.rec_start()
        with pytest.raises(StudioError, match="不予保存"):
            session.save()
    finally:
        session.close()
