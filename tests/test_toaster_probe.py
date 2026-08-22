from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.toaster.expert import probe
from tasks.toaster.expert.models import PlanningError


def test_initial_planning_failure_records_video_without_executing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = SimpleNamespace(
        model=object(),
        data=object(),
        initial_qpos=lambda: [0.0] * 6,
        close=lambda: None,
    )
    recorder_state = {"captures": 0, "stages": [], "closed": False}

    class FakeRecorder:
        every = 2

        def __init__(self, *args, **kwargs):
            pass

        def set_stage(self, stage, **kwargs):
            recorder_state["stages"].append(stage)

        def capture(self, data):
            recorder_state["captures"] += 1

        def close(self):
            recorder_state["closed"] = True
            return {"video_frame_count": probe.PLANNING_FAILURE_VIDEO_FRAMES}

    monkeypatch.setattr(probe, "make_env", lambda **kwargs: env)
    monkeypatch.setattr(probe, "S2Recorder", FakeRecorder)
    monkeypatch.setattr(
        probe,
        "plan_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            PlanningError("no_collision_free_path", {"stage": "pregrasp"})
        ),
    )
    monkeypatch.setattr(
        probe,
        "execute_plan",
        lambda *args, **kwargs: pytest.fail("execution must not start"),
    )
    monkeypatch.setattr(probe.mujoco, "mj_step", lambda model, data: None)

    result = probe.run_task_probe(
        "task2",
        layout_id=0,
        output_path=tmp_path / "failure.mp4",
    )

    assert result["success"] is False
    assert result["error_stage"] == "planning"
    assert result["execution_started"] is False
    assert recorder_state["stages"] == ["planning_failed"]
    assert recorder_state["captures"] == probe.PLANNING_FAILURE_VIDEO_FRAMES * 2
    assert recorder_state["closed"] is True
