from __future__ import annotations

import json

import pytest

from tasks.toaster_v2.collection import runner
from tasks.toaster_v2.collection.plan import Candidate, CellPlan, CollectionPlan


@pytest.mark.parametrize("outcome", ["recovered", "exhausted", "hard_failure"])
def test_backup_collection_retries_and_preserves_attempts(
    monkeypatch, tmp_path, outcome
):
    candidates = tuple(Candidate(0, "task1", "whole", i, ()) for i in range(4))
    plan = CollectionPlan(
        (CellPlan(0, "task1", 1, candidates[:1], candidates[1:]),), None, None
    )
    monkeypatch.setattr(runner, "load_plan", lambda *_args, **_kwargs: plan)
    batches = []
    packed = []

    def run_jobs(payloads, *, max_workers):
        batches.append([row["episode"] for row in payloads])
        return {
            row["candidate_id"]: {
                **row,
                "accepted": outcome == "recovered" and row["episode"] == 2,
                "hard_failure": outcome == "hard_failure" and row["episode"] == 1,
                "error": "encoder failed" if outcome == "hard_failure" else None,
                "failure_reason": "replay_failed",
                "frame_count": 0,
            }
            for row in payloads
        }

    def pack(
        output_dir,
        selected,
        trials,
        _plan,
        *,
        save_preview,
        dataset_fps,
    ):
        assert dataset_fps == 30
        packed.extend(selected)
        runner._write_trials(output_dir, trials, selected)
        return {"total_frames": 1, "task_count": 1}

    monkeypatch.setattr(runner, "_run_jobs", run_jobs)
    monkeypatch.setattr(runner, "_pack_dataset", pack)
    output = tmp_path / "dataset"
    report = runner.run_collect(tmp_path / "screen.json", output_dir=output)
    expected = {"recovered": 3, "exhausted": 4, "hard_failure": 2}[outcome]
    assert batches == [[i] for i in range(expected)]
    assert report["attempts"] == expected
    assert report["automatic_checks_passed"] is (outcome == "recovered")
    assert len(packed) == int(outcome == "recovered")
    trials = [
        json.loads(line)
        for line in (output / "meta/trials.jsonl").read_text().splitlines()
    ]
    assert [row["attempt_index"] for row in trials] == list(range(1, expected + 1))
    assert [row["trial"]["episode"] for row in trials] == list(range(expected))
    if outcome == "recovered":
        assert trials[-1]["episode_index"] == 0
    else:
        assert all(row["episode_index"] is None for row in trials)
        assert all(row["reject_reason"] for row in trials)


def test_attempts_survive_pack_failure(monkeypatch, tmp_path):
    candidate = Candidate(0, "task1", "whole", 0, ())
    plan = CollectionPlan((CellPlan(0, "task1", 1, (candidate,), ()),), None, None)
    monkeypatch.setattr(runner, "load_plan", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(
        runner,
        "_run_jobs",
        lambda payloads, **_kwargs: {
            row["candidate_id"]: {**row, "accepted": True, "frame_count": 2}
            for row in payloads
        },
    )

    def fail_pack(*_args, **_kwargs):
        raise RuntimeError("invalid video")

    monkeypatch.setattr(runner, "_pack_dataset", fail_pack)
    output = tmp_path / "dataset"
    with pytest.raises(RuntimeError, match="invalid video"):
        runner.run_collect(tmp_path / "screen.json", output_dir=output)
    trial = json.loads((output / "meta/trials.jsonl").read_text())
    assert trial["trial"]["candidate_id"] == candidate.candidate_id
    assert trial["episode_index"] is None


def test_clean_only_is_rechecked_during_collection(monkeypatch, tmp_path):
    candidate = Candidate(0, "task1", "whole", 0, (), clean=True)
    plan = CollectionPlan(
        (CellPlan(0, "task1", 1, (candidate,), ()),), None, None, clean_only=True
    )
    monkeypatch.setattr(runner, "load_plan", lambda *_args, **_kwargs: plan)

    seen = []

    def run_jobs(payloads, **_kwargs):
        seen.extend(payloads)
        return {
            row["candidate_id"]: {
                **row,
                "accepted": False,
                "hard_failure": False,
                "reasons": ["arm_collision"],
                "frame_count": 0,
            }
            for row in payloads
        }

    monkeypatch.setattr(runner, "_run_jobs", run_jobs)
    report = runner.run_collect(
        tmp_path / "screen.json",
        output_dir=tmp_path / "dataset",
        clean_only=True,
        verify_actions=True,
    )
    assert seen[0]["require_clean"] is True
    assert seen[0]["verify_actions"] is True
    assert report["clean_only"] is True
    assert report["verify_actions"] is True
    assert report["successful_episodes"] == 0
    assert report["automatic_checks_passed"] is False


def test_survey_ranks_every_candidate_without_writing_a_dataset(
    monkeypatch, tmp_path
):
    """A survey run must reach the tier histogram without packing anything."""

    candidates = tuple(Candidate(0, "task1", "whole", i, ()) for i in range(2))
    plan = CollectionPlan(
        (CellPlan(0, "task1", 1, candidates[:1], candidates[1:]),), None, None
    )
    monkeypatch.setattr(runner, "load_plan", lambda *_args, **_kwargs: plan)
    surveyed = []

    def run_jobs(payloads, *, max_workers):
        surveyed.extend(bool(row["survey"]) for row in payloads)
        return {
            row["candidate_id"]: {
                **row,
                "accepted": True,
                "success": True,
                "tier": runner.TIER_CLEAN_REPLAYABLE,
                "hard_failure": False,
                "error": None,
                "failure_reason": None,
                "frame_count": 0,
                "staging_dir": None,
            }
            for row in payloads
        }

    def fail(*_args, **_kwargs):
        raise AssertionError("a survey run must not pack a dataset")

    monkeypatch.setattr(runner, "_run_jobs", run_jobs)
    monkeypatch.setattr(runner, "_pack_dataset", fail)
    report = runner.run_collect(
        tmp_path / "screen.json",
        output_dir=tmp_path / "survey",
        tiered=True,
        survey=True,
    )

    assert all(surveyed)
    assert report["survey"] is True
    assert report["tiers"]["clean_replayable"] == 1
    assert report["total_frames"] == 0
    assert not (tmp_path / "survey" / "videos").exists()
