from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tasks.common import recorder as recorder_module
from tasks.common.recorder import LeRobotV21Writer, StepRecord


class _FakeVideoWriter:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        self.path.write_bytes(b"video")

    def append_data(self, _frame: np.ndarray) -> None:
        pass


def _record(value: float) -> StepRecord:
    image = np.full((2, 2, 3), int(value), dtype=np.uint8)
    return StepRecord(
        observation_state=np.full(6, value, dtype=np.float32),
        action=np.full(6, value, dtype=np.float32),
        eef_state=np.full(7, value, dtype=np.float32),
        eef_action=np.full(7, value, dtype=np.float32),
        wrist_image=image,
        left_rear_image=image,
        right_rear_image=image,
        stage="test",
        tcp_pos=[0.0, 0.0, 0.0],
        target_pos=[0.0, 0.0, 0.0],
        env_success=True,
        effective_success=True,
    )


def test_episode_trace_metadata_is_written_only_on_first_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        recorder_module,
        "open_video_writer",
        lambda path, _fps: _FakeVideoWriter(path),
    )
    monkeypatch.setattr(recorder_module, "validate_episode_files", lambda *_a, **_k: {})
    writer = LeRobotV21Writer(tmp_path / "dataset", fps=25, image_shape=(2, 2, 3))

    writer.write_episode(
        episode_index=0,
        records=[_record(1), _record(2)],
        save_preview=False,
        task="Open the door of the microwave",
        trace_metadata={
            "plan_slot": 3,
            "retry_index": 1,
            "episode_config": {"seed": 123},
        },
    )

    trace = json.loads(
        (tmp_path / "dataset/meta/expert_traces/episode_000000.json").read_text()
    )
    assert trace[0]["plan_slot"] == 3
    assert trace[0]["retry_index"] == 1
    assert trace[0]["episode_config"] == {"seed": 123}
    assert "plan_slot" not in trace[1]


def test_episode_trace_metadata_rejects_reserved_frame_fields(tmp_path: Path) -> None:
    writer = LeRobotV21Writer(tmp_path / "dataset", fps=25, image_shape=(2, 2, 3))

    with pytest.raises(ValueError, match="overlaps frame fields"):
        writer.write_episode(
            episode_index=0,
            records=[_record(1)],
            save_preview=False,
            task="Open the door of the microwave",
            trace_metadata={"frame_index": 8},
        )


class _Trial:
    def to_dict(self) -> dict[str, str]:
        return {"result": "ok"}


def test_trial_metadata_is_written_at_result_top_level(tmp_path: Path) -> None:
    writer = LeRobotV21Writer(tmp_path / "dataset", fps=25, image_shape=(2, 2, 3))

    writer.write_trial_result(
        attempt_index=1,
        trial=_Trial(),
        success=False,
        frame_count=0,
        reject_reason="planner_rejected",
        trial_metadata={"plan_slot": 4, "retry_index": 2},
    )

    row = json.loads((tmp_path / "dataset/meta/trials.jsonl").read_text())
    assert row["plan_slot"] == 4
    assert row["retry_index"] == 2
    assert row["trial"] == {"result": "ok"}
