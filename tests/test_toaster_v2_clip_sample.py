from __future__ import annotations

from tasks.toaster_v2.alignment.run import describe_alignment_plan, iter_alignment_jobs
from tasks.toaster_v2.catalog import covered_layout_cases
from tasks.toaster_v2.ids import TRAJECTORY_SAMPLE_COUNT
from pathlib import Path

from tasks.toaster_v2.ids import clip_stem
from tasks.toaster_v2.replay.clips import (
    VARIANT_DIR,
    cell_clip_pool,
    clip_for,
    clip_for_episode,
    clip_variants,
    sample_cell_clips,
    spread_indices,
)


def test_spread_indices_cover_the_ends_without_duplicates() -> None:
    assert spread_indices(0, 3) == ()
    assert spread_indices(1, 3) == (0,)
    assert spread_indices(2, 3) == (0, 1)
    assert spread_indices(3, 3) == (0, 1, 2)
    assert spread_indices(4, 3) == (0, 1, 3)
    assert spread_indices(5, 3) == (0, 2, 4)
    assert spread_indices(19, 3) == (0, 9, 18)


def test_one_trajectory_is_the_reference_clip() -> None:
    sampled = sample_cell_clips(0, "task3", count=1)
    assert sampled == (clip_for(0, "task3"),)


def test_three_trajectories_spread_across_episode_order() -> None:
    pool = cell_clip_pool(0, "task3")
    sampled = sample_cell_clips(0, "task3", count=3)
    assert len(sampled) == 3
    episodes = [clip.episode for clip in sampled]
    assert episodes == sorted(episodes)
    assert len(set(episodes)) == 3
    pool_episodes = sorted(clip.episode for clip in pool)
    assert episodes[0] == pool_episodes[0]
    assert episodes[-1] == pool_episodes[-1]
    assert all(episode in pool_episodes for episode in episodes)


def test_a_short_pool_returns_every_available_clip() -> None:
    assert [clip.episode for clip in sample_cell_clips(0, "task6", count=3)] == [
        clip_for(0, "task6").episode
    ]
    sampled = sample_cell_clips(0, "task0", count=3)
    assert len(sampled) == 2
    assert {clip.episode for clip in sampled} == {
        clip.episode for clip in cell_clip_pool(0, "task0")
    }


def test_clip_for_episode_round_trips_the_pool() -> None:
    clip = sample_cell_clips(1, "task7", count=3)[1]
    assert clip_for_episode(1, "task7", clip.episode).episode == clip.episode


def test_covered_layout_cases_are_layout_major_and_complete() -> None:
    cases = covered_layout_cases()
    assert len(cases) == 31
    assert cases[0] == (0, "task0")
    assert cases[-1] == (4, "task7")
    layouts = [layout_id for layout_id, _ in cases]
    assert layouts == sorted(layouts)


def test_covered_three_trajectory_plan_uses_the_clean_clip_pool() -> None:
    assert TRAJECTORY_SAMPLE_COUNT == 3
    plan = describe_alignment_plan(scope="covered", trajectories=3)
    assert plan["cell_count"] == 31
    assert plan["job_count"] == 82
    assert plan["short_cells"] == 7
    jobs = iter_alignment_jobs(scope="covered", trajectories=3)
    assert len(jobs) == 82
    assert len(jobs) == len(set(jobs))
    baseline = iter_alignment_jobs(scope="baseline", trajectories=1)
    assert len(baseline) == 10
    assert baseline[0] == (0, "task3", clip_for(0, "task3").episode)


def test_variant_dir_override_replaces_the_clean_pool(tmp_path: Path) -> None:
    extras = clip_variants(0, "task3")
    assert extras
    source = VARIANT_DIR / f"{clip_stem(0, 'task3')}_ep{extras[0].episode:06d}.json"
    target = tmp_path / source.name
    target.write_bytes(source.read_bytes())
    loaded = clip_variants(0, "task3", directory=tmp_path)
    assert [clip.episode for clip in loaded] == [extras[0].episode]
    clean_jobs = iter_alignment_jobs(scope="covered", trajectories=50)
    override_jobs = iter_alignment_jobs(
        scope="covered", trajectories=50, variant_dir=tmp_path
    )
    assert len(override_jobs) < len(clean_jobs)
    assert len(override_jobs) == 31 + 1
    # Restore the default pool for any later tests in this process.
    iter_alignment_jobs(scope="baseline", trajectories=1)
