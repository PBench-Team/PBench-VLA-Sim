from __future__ import annotations

from pathlib import Path

from tools.run_dual_collection_campaign import (
    COLLECTION_TASKS,
    Lane,
    LaneState,
    _all_collections_complete,
    _jobs,
)


def _state(tmp_path: Path, name: str) -> LaneState:
    lane = Lane(
        name=name,
        expert_hz=25,
        dataset_fps=25,
        egl_device=0,
        output_root=tmp_path / name,
        work_root=tmp_path / f"{name}_work",
        evidence_root=tmp_path / f"{name}_evidence",
    )
    return LaneState(
        lane=lane,
        jobs=_jobs(tmp_path, (str(tmp_path / "python"),), lane),
    )


def test_campaign_prioritizes_collection_and_waits_at_replay_barrier(
    tmp_path: Path,
) -> None:
    states = [_state(tmp_path, "sim_25_25"), _state(tmp_path, "sim_50_50")]

    assert [job.task for job in states[0].jobs[:4]] == [
        task for task, _ in COLLECTION_TASKS
    ]
    assert all(job.phase == "collect" for job in states[0].jobs[:4])
    assert all(job.phase == "replay_action" for job in states[0].jobs[4:])
    replay = states[0].jobs[4]
    assert replay.command[-1] == "pos_action"
    assert any(
        argument.endswith("meta/replay_pos_action")
        for argument in replay.command
    )
    assert not _all_collections_complete(states)
    states[0].next_job = len(COLLECTION_TASKS)
    assert not _all_collections_complete(states)
    states[1].next_job = len(COLLECTION_TASKS)
    assert _all_collections_complete(states)
