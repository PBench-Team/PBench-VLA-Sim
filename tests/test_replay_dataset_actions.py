from __future__ import annotations

import json
from pathlib import Path

from tools import replay_dataset_actions as replay


def test_dataset_fps_and_summary_use_declared_30_hz(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"fps": 30}) + "\n")

    assert replay._dataset_fps(root) == 30
    summary = replay._summary(
        [
            {
                "task": "task0",
                "success": True,
                "frames": 10,
                "physics_wall_time_s": 0.1,
            }
        ],
        "desk01",
        root,
        "observation.pos_state",
        30,
    )

    assert summary["replay_contract"] == {
        "control_key": "observation.pos_state",
        "control_rate_hz": 30,
        "control_hold_ms": 1000.0 / 30,
        "physics_steps_per_action": [33, 34, 33],
        "rendering": False,
        "score": "final task semantics; collection cleanliness gates excluded",
    }
    assert summary["schema"] == "so101_dataset_joint_replay_v2"


def test_replay_rejects_incomplete_dataset(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps({"total_episodes": 323}) + "\n"
    )

    try:
        replay._validate_complete_dataset(root, "microwave", [{}] * 323)
    except ValueError as error:
        assert "expected=324" in str(error)
    else:
        raise AssertionError("incomplete dataset was accepted")


def test_replay_rejects_retired_50_hz_dataset(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"fps": 50}) + "\n")

    try:
        replay._dataset_fps(root)
    except ValueError as error:
        assert "unsupported dataset fps 50" in str(error)
    else:
        raise AssertionError("50 Hz dataset was accepted")


def test_real2sim_metadata_reads_accepted_trials_sorted(tmp_path: Path) -> None:
    for dataset in ("microwave", "toaster_v2"):
        root = tmp_path / dataset
        (root / "meta").mkdir(parents=True)
        rows = [
            {"episode_index": 2, "trial": {"clip": "ep002", "task_id": "t2"}},
            {"episode_index": None, "trial": {"clip": "rejected", "task_id": "t9"}},
            {"episode_index": 0, "trial": {"clip": "ep000", "task_id": "t0"}},
        ]
        (root / "meta" / "trials.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        loaded = replay._metadata(root, dataset)
        assert loaded == [
            {"episode_index": 0, "clip": "ep000", "task_id": "t0"},
            {"episode_index": 2, "clip": "ep002", "task_id": "t2"},
        ]


def test_validate_partial_dataset_checks_recorded_count(tmp_path: Path) -> None:
    root = tmp_path / "partial"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1}) + "\n",
        encoding="utf-8",
    )

    replay._validate_partial_dataset(root, "microwave", [{"episode_index": 0}])

    for bad_metadata in ([], [{"episode_index": 0}, {"episode_index": 1}]):
        try:
            replay._validate_partial_dataset(root, "microwave", bad_metadata)
        except ValueError:
            pass
        else:
            raise AssertionError("inconsistent partial dataset was accepted")

    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 2}) + "\n",
        encoding="utf-8",
    )
    try:
        replay._validate_partial_dataset(
            root, "microwave", [{"episode_index": 0}, {"episode_index": 0}]
        )
    except ValueError as error:
        assert "duplicate episode_index" in str(error)
    else:
        raise AssertionError("duplicate episode_index was accepted")
