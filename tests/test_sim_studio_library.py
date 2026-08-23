from __future__ import annotations

import json

import numpy as np
import pytest

from sim_collect_studio import library, paths


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """把 episode 库指到临时目录，避免污染真实 artifacts/。"""
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    return tmp_path


def _meta(
    episode_id="episode_000000",
    task_id="turn_knob_left_to_right",
    **overrides,
):
    fields = {
        "episode_id": episode_id,
        "family": "microwave",
        "task_id": task_id,
        "instruction": "Turn the microwave knob clockwise by 90 degrees.",
        "session": "2026-08-16_1200",
        "frames": 7,
        "fps": 25,
        "created_at": "2026-08-16T12:00:00",
        "robot_initial_qpos_rad": [0.0] * 6,
        "wrist_roll_offset_deg": 0.0,
        "leader_source": "fake",
    }
    fields.update(overrides)
    return library.EpisodeMeta(**fields)


def _arrays(frames=7, nq=9, nv=8, nu=6):
    return {
        "qpos": np.zeros((frames, nq)),
        "qvel": np.zeros((frames, nv)),
        "ctrl": np.zeros((frames, nu)),
        "sim_time": np.arange(frames, dtype=np.float64) / 25.0,
        "pos_state": np.zeros((frames, 6), dtype=np.float32),
        "pos_action": np.zeros((frames, 6), dtype=np.float32),
    }


def _stage(family="microwave", episode_id="episode_000000", **overrides):
    meta = _meta(episode_id=episode_id, **overrides)
    directory = library.staging_dir(family, meta.session, meta.episode_id)
    library.write_staged_episode(directory, meta, _arrays(meta.frames))
    return directory, meta


def test_write_staged_episode_rejects_missing_arrays(artifacts):
    meta = _meta()
    directory = library.staging_dir("microwave", meta.session, meta.episode_id)
    incomplete = _arrays()
    del incomplete["pos_action"]
    with pytest.raises(ValueError, match="pos_action"):
        library.write_staged_episode(directory, meta, incomplete)


def test_save_promote_and_roundtrip_states(artifacts):
    directory, meta = _stage()
    assert directory.is_dir()

    target = library.promote(directory, meta)
    assert not directory.exists()
    assert target == (
        paths.library_root("microwave") / meta.task_id / meta.session / meta.episode_id
    )

    rows = library.list_episodes("microwave")
    assert [row["episode_id"] for row in rows] == ["episode_000000"]
    assert rows[0]["status"] == library.STATUS_SAVED
    assert rows[0]["frames"] == 7

    states = library.load_states(target)
    assert sorted(states) == sorted(library.STATE_ARRAYS)
    assert states["pos_state"].shape == (7, 6)


def test_discard_removes_the_staging_directory(artifacts):
    directory, _meta = _stage()
    library.discard(directory)
    assert not directory.exists()
    assert library.list_episodes("microwave") == []


def test_trash_and_restore_roundtrip(artifacts):
    directory, meta = _stage()
    library.promote(directory, meta)

    row = library.move_episode("microwave", meta.episode_id, to_trash=True)
    assert row["status"] == library.STATUS_TRASHED
    assert library.list_episodes("microwave") == []
    trashed = library.list_episodes("microwave", include_trash=True)
    assert [r["status"] for r in trashed] == [library.STATUS_TRASHED]
    # meta.json 里的 status 也要一起改，否则重启后索引与目录不一致。
    stored = json.loads(
        (
            paths.trash_root("microwave")
            / meta.task_id
            / meta.session
            / meta.episode_id
            / library.META_FILENAME
        ).read_text()
    )
    assert stored["status"] == library.STATUS_TRASHED

    row = library.move_episode("microwave", meta.episode_id, to_trash=False)
    assert row["status"] == library.STATUS_SAVED
    assert len(library.list_episodes("microwave")) == 1


def test_move_unknown_episode_raises(artifacts):
    with pytest.raises(ValueError, match="找不到"):
        library.move_episode("microwave", "episode_999999", to_trash=True)


def test_next_episode_id_is_unique_across_library_trash_and_staging(artifacts):
    directory, meta = _stage(episode_id="episode_000000")
    library.promote(directory, meta)
    assert library.next_episode_id("microwave") == "episode_000001"

    directory, meta = _stage(episode_id="episode_000001")
    library.promote(directory, meta)
    library.move_episode("microwave", "episode_000001", to_trash=True)
    # 标废的编号不能被回收，否则导出时会撞名。
    assert library.next_episode_id("microwave") == "episode_000002"

    _stage(episode_id="episode_000002")
    assert library.next_episode_id("microwave") == "episode_000003"


def test_counts_by_task_only_counts_saved(artifacts):
    for index, task_id in enumerate(
        ("turn_knob_left_to_right", "turn_knob_left_to_right", "open_door")
    ):
        directory, meta = _stage(episode_id=f"episode_{index:06d}", task_id=task_id)
        library.promote(directory, meta)
    assert library.counts_by_task("microwave") == {
        "turn_knob_left_to_right": 2,
        "open_door": 1,
    }

    library.move_episode("microwave", "episode_000000", to_trash=True)
    assert library.counts_by_task("microwave") == {
        "turn_knob_left_to_right": 1,
        "open_door": 1,
    }


def test_recover_staging_clears_interrupted_recordings(artifacts):
    directory, _meta = _stage()
    removed = library.recover_staging("microwave")
    assert removed
    assert not directory.exists()
    assert library.recover_staging("microwave") == []


def test_list_episodes_skips_corrupt_meta(artifacts):
    directory, meta = _stage()
    target = library.promote(directory, meta)
    (target / library.META_FILENAME).write_text("{ not json")
    assert library.list_episodes("microwave") == []
