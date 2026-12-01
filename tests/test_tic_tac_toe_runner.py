from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tasks.tic_tac_toe.expert import runner


def _stub_schedule(monkeypatch) -> None:
    monkeypatch.setattr(runner, "load_split_manifest", lambda path: {})
    monkeypatch.setattr(runner, "production_rows", lambda manifest: [{}] * 6)


def test_collect_all_shards_collects_in_parallel_then_merges(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _stub_schedule(monkeypatch)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ThreadPoolExecutor)
    seen: list[int] = []

    def fake_run(request: runner.ShardRequest) -> dict:
        seen.append(request.shard_index)
        return {
            "shard_index": request.shard_index,
            "output_dir": str(request.output_dir),
            "saved_episodes": 2,
            "automatic_checks_passed": True,
        }

    merged: dict = {}

    def fake_merge(shards, output_dir, *, expected_episodes):
        merged.update(
            shards=shards,
            output_dir=output_dir,
            expected_episodes=expected_episodes,
        )
        return {"saved_episodes": expected_episodes, "automatic_checks_passed": True}

    monkeypatch.setattr(runner, "_run_shard", fake_run)
    monkeypatch.setattr(runner, "merge_shards", fake_merge)
    output_dir = tmp_path / "dataset"
    shard_root = tmp_path / "shards"

    report = runner.collect_all_shards(
        output_dir,
        shard_root,
        split_manifest=tmp_path / "split.json",
        num_shards=3,
        workers=3,
    )

    assert sorted(seen) == [0, 1, 2]
    assert merged["shards"] == [
        shard_root / "shard_00",
        shard_root / "shard_01",
        shard_root / "shard_02",
    ]
    assert merged["output_dir"] == output_dir
    assert merged["expected_episodes"] == 6
    assert report["automatic_checks_passed"] is True
    assert not shard_root.exists()
    saved = json.loads((output_dir / "meta" / "collection_summary.json").read_text())
    assert saved == report


def test_collect_all_shards_does_not_merge_after_shard_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _stub_schedule(monkeypatch)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ThreadPoolExecutor)

    def fake_run(request: runner.ShardRequest) -> dict:
        if request.shard_index == 1:
            raise RuntimeError("failed shard")
        return {
            "shard_index": request.shard_index,
            "output_dir": str(request.output_dir),
            "saved_episodes": 3,
            "automatic_checks_passed": True,
        }

    monkeypatch.setattr(runner, "_run_shard", fake_run)
    monkeypatch.setattr(
        runner,
        "merge_shards",
        lambda *args, **kwargs: pytest.fail("merge must not run"),
    )
    shard_root = tmp_path / "shards"

    with pytest.raises(RuntimeError, match="parallel collection failed"):
        runner.collect_all_shards(
            tmp_path / "dataset",
            shard_root,
            split_manifest=tmp_path / "split.json",
            num_shards=2,
            workers=2,
        )

    report = json.loads((shard_root / "parallel_collection_report.json").read_text())
    assert report["automatic_checks_passed"] is False
    assert report["failures"][0]["shard_index"] == 1


def test_collect_all_shards_requires_parallel_configuration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least two shards"):
        runner.collect_all_shards(
            tmp_path / "dataset",
            tmp_path / "shards",
            split_manifest=tmp_path / "split.json",
            num_shards=1,
        )
    with pytest.raises(ValueError, match="workers must be positive"):
        runner.collect_all_shards(
            tmp_path / "dataset",
            tmp_path / "shards",
            split_manifest=tmp_path / "split.json",
            workers=0,
        )
