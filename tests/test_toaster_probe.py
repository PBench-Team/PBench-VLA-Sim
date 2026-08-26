from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.toaster.expert import probe


def test_a_missing_clip_records_video_without_moving_the_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = SimpleNamespace(
        model=object(),
        data=object(),
        scene=object(),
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
            return {"video_frame_count": probe.MISSING_CLIP_VIDEO_FRAMES}

    monkeypatch.setattr(probe, "make_env", lambda **kwargs: env)
    monkeypatch.setattr(probe, "S2Recorder", FakeRecorder)
    monkeypatch.setattr(
        probe,
        "replay_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            KeyError("no real clip for layout 0 task 'task2'")
        ),
    )
    monkeypatch.setattr(probe.mujoco, "mj_step", lambda model, data: None)

    result = probe.run_task_probe(
        "task2",
        layout_id=0,
        output_path=tmp_path / "missing.mp4",
    )

    assert result["success"] is False
    assert result["error_stage"] == "clip"
    assert result["execution_started"] is False
    assert recorder_state["stages"] == ["missing_clip"]
    assert recorder_state["captures"] == probe.MISSING_CLIP_VIDEO_FRAMES * 2
    assert recorder_state["closed"] is True
