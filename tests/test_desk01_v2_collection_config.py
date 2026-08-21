from __future__ import annotations

import json
from pathlib import Path

import pytest

from tasks.common.recorder import (
    ACTION_KEY,
    EEF_ACTION_KEY,
    EEF_STATE_KEY,
    STATE_KEY,
    VIDEO_KEYS,
    LeRobotV21Writer,
    build_dataset_units,
)
from tasks.desk01_v2.cli import _build_parser, _config_payload
from tasks.desk01_v2.expert.config import CollectionConfig, attempt_schedule


def test_parallel_attempt_schedule_is_disjoint_and_reproducible() -> None:
    rows = {
        attempt_schedule(
            local,
            shard_index=shard,
            num_shards=4,
            scene_task_count=2,
            base_seed=1000,
        )
        for shard in range(4)
        for local in range(10)
    }
    assert len(rows) == 40
    assert {row[0] for row in rows} == set(range(40))


def test_collection_config_rejects_invalid_quota(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        CollectionConfig(output_dir=tmp_path, episodes=2, max_attempts=1)
    with pytest.raises(ValueError):
        CollectionConfig(output_dir=tmp_path, shard_index=2, num_shards=2)
    with pytest.raises(ValueError, match="sampling mode"):
        CollectionConfig(output_dir=tmp_path, sampling_mode="unknown")


def test_collect_cli_defaults_to_task_layout(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        [
            "collect",
            "--output-dir",
            str(tmp_path / "dataset"),
            "--episodes",
            "2",
            "--max-attempts",
            "4",
        ]
    )
    payload = _config_payload(args)
    assert payload["sampling_mode"] == "task_layout"
    config = CollectionConfig(**{**payload, "output_dir": Path(payload["output_dir"])})
    assert config.sampling_mode == "task_layout"
    assert config.object_order == "left_to_right"


def test_collect_cli_forwards_named_task_layout(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        [
            "collect",
            "--output-dir",
            str(tmp_path / "dataset"),
            "--episodes",
            "2",
            "--max-attempts",
            "4",
            "--sampling-mode",
            "task_layout",
            "--layout-id",
            "red_left_yellow_right",
        ]
    )
    payload = _config_payload(args)
    config = CollectionConfig(**{**payload, "output_dir": Path(payload["output_dir"])})
    assert config.sampling_mode == "task_layout"
    assert config.layout_id == "red_left_yellow_right"


def test_collect_cli_forwards_restricted_task_layout(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        [
            "collect",
            "--output-dir",
            str(tmp_path / "dataset"),
            "--episodes",
            "2",
            "--max-attempts",
            "4",
            "--sampling-mode",
            "task_layout_restricted",
            "--layout-id",
            "red_left_yellow_right",
            "--object-order",
            "left_to_right",
        ]
    )
    payload = _config_payload(args)
    config = CollectionConfig(**{**payload, "output_dir": Path(payload["output_dir"])})
    assert config.sampling_mode == "task_layout_restricted"
    assert config.layout_id == "red_left_yellow_right"
    assert config.object_order == "left_to_right"

    for policy in ("search", "right_to_left"):
        with pytest.raises(ValueError, match="unsupported object order"):
            CollectionConfig(output_dir=tmp_path, object_order=policy)

    with pytest.raises(SystemExit):
        _build_parser().parse_args(
            [
                "collect",
                "--output-dir",
                str(tmp_path / "dataset"),
                "--episodes",
                "2",
                "--max-attempts",
                "4",
                "--object-order",
                "search",
            ]
        )


def test_dataset_units_document_all_columns() -> None:
    units = build_dataset_units()

    assert units[STATE_KEY]["unit"] == "radian"
    assert units[ACTION_KEY]["quantity"] == "absolute_joint_position_target"
    assert units[EEF_STATE_KEY]["coordinate_frame"] == "robot_base"
    assert units[EEF_ACTION_KEY]["component_layout"] == [
        {"name": "x", "unit": "meter"},
        {"name": "y", "unit": "meter"},
        {"name": "z", "unit": "meter"},
        {"name": "roll", "unit": "radian"},
        {"name": "pitch", "unit": "radian"},
        {"name": "yaw", "unit": "radian"},
        {"name": "gripper", "unit": "radian"},
    ]
    assert units["timestamp"] == {
        "quantity": "episode_time",
        "unit": "second",
        "source": "synthetic_frame_index_divided_by_fps",
    }
    assert all(units[key]["channel_order"] == "RGB" for key in VIDEO_KEYS)


def test_info_json_contains_units_without_changing_feature_schema(
    tmp_path: Path,
) -> None:
    writer = LeRobotV21Writer(tmp_path / "dataset", fps=25)
    writer.write_metadata(total_episodes=0)

    info = json.loads((writer.meta_dir / "info.json").read_text())

    assert info["units"] == build_dataset_units()
    assert "units" not in info["features"][STATE_KEY]
    assert "coordinate_frame" not in info["features"][EEF_STATE_KEY]
