from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.tic_tac_toe.expert import preflight
from tasks.tic_tac_toe.expert.config import CollectionConfig, shard_schedule
from tasks.tic_tac_toe.expert.probe import ExpertCandidate
from tasks.tic_tac_toe.expert.quality import is_recoverable_candidate_failure
from tasks.tic_tac_toe.split import board_position, load_split_manifest, production_rows


def test_four_shards_cover_production_schedule_exactly_once() -> None:
    rows = production_rows(load_split_manifest())
    shards = [
        shard_schedule(rows, shard_index=index, num_shards=4) for index in range(4)
    ]
    indices = [selection_index for shard in shards for selection_index, _ in shard]
    assert sorted(indices) == list(range(150))
    assert [len(shard) for shard in shards] == [38, 38, 37, 37]


def test_first_15_production_rows_keep_board_position_ratio() -> None:
    rows = production_rows(load_split_manifest())
    schedule = shard_schedule(
        rows,
        shard_index=0,
        num_shards=1,
        limit=15,
    )
    assert [index for index, _ in schedule] == list(range(15))
    assert Counter(board_position(row["layout_seed"]) for _, row in schedule) == {
        "left_rear": 10,
        "right_rear": 5,
    }


def test_collection_config_rejects_invalid_shard() -> None:
    with pytest.raises(ValueError, match="invalid shard"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            shard_index=4,
            num_shards=4,
        )


def test_collection_config_rejects_nonpositive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            limit=0,
        )


def test_collection_requires_every_episode_preview() -> None:
    with pytest.raises(ValueError, match="preview for every episode"):
        CollectionConfig(
            output_dir=Path("out"),
            split_manifest=Path("split.json"),
            preview_every=25,
        )
    config = CollectionConfig(
        output_dir=Path("out"),
        split_manifest=Path("split.json"),
        preview_every=1,
    )
    assert config.preview_every == 1


def test_only_recovered_pre_release_loss_is_nonfatal() -> None:
    assert is_recoverable_candidate_failure(["pre_release_loss"], state_success=True)
    assert not is_recoverable_candidate_failure(
        ["pre_release_loss"], state_success=False
    )
    assert not is_recoverable_candidate_failure(
        ["pre_release_loss", "unexpected_robot_contact"], state_success=True
    )


def test_preflight_accepts_second_candidate_after_pre_release_loss(
    tmp_path: Path,
    monkeypatch,
) -> None:
    candidates = (
        ExpertCandidate("first", 0.0, 90.0, 0.016),
        ExpertCandidate("second", 90.0, 90.0, 0.018),
    )

    class FakeInstance:
        def to_dict(self) -> dict[str, str]:
            return {"sampling_mode": "stateful_board_color_sided"}

    class FakeEnv:
        def close(self) -> None:
            pass

    monkeypatch.setattr(
        preflight,
        "load_split_manifest",
        lambda path: {"manifest_sha256": "split-hash"},
    )
    monkeypatch.setattr(
        preflight,
        "production_rows",
        lambda manifest: [{"state_id": "state", "layout_seed": 42}],
    )
    monkeypatch.setattr(
        preflight,
        "resolve_expert_plan",
        lambda *args, **kwargs: SimpleNamespace(
            candidates=candidates,
            instance=FakeInstance(),
            planning_report={},
        ),
    )
    monkeypatch.setattr(preflight, "make_env", lambda instance: FakeEnv())
    monkeypatch.setattr(
        preflight,
        "execute_pick_place",
        lambda env, *, candidate: {
            "success": candidate.name == "second",
            "diagnostics": {
                "pre_release_loss": candidate.name == "first",
                "unexpected_contacts": [],
                "maximum_penetration_m": 0.0,
            },
        },
    )

    report = preflight.run_production_preflight(
        tmp_path / "preflight",
        split_manifest_path=tmp_path / "split.json",
        shard_index=0,
        num_shards=1,
    )

    assert report["automatic_checks_passed"] is True
    assert report["passed_instances"] == 1
    assert report["hard_failures"] == []
    assert report["recovered_candidate_failures"][0]["failures"] == ["pre_release_loss"]
    assert report["manual_review_status"] == "not_required"
    assert report["next_stage_allowed"] is True
