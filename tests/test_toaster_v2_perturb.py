from __future__ import annotations

import numpy as np

from tasks.toaster_v2.alignment.perturb import perturbation_jobs
from tasks.toaster_v2.replay.clips import Anchor, RealClip
from tasks.toaster_v2.replay.perturb import perturb_clip


def _clip() -> RealClip:
    return RealClip(
        episode=12,
        layout=0,
        task="task0",
        fps=30,
        anchors=(Anchor(20, "toaster", (0.12, 0.33), "mechanism"),),
        joints_rad=np.zeros((40, 6)),
        bias_m={},
    )


def test_contact_shift_changes_only_anchor_targets() -> None:
    source = _clip()
    shifted = perturb_clip(source, tool_shift_mm=(2.0, -3.0))

    assert shifted.episode != source.episode
    assert shifted.anchors[0].object_xy_m == (0.118, 0.333)
    np.testing.assert_array_equal(shifted.joints_rad, source.joints_rad)
    assert perturb_clip(source, tool_shift_mm=(2.0, -3.0)).episode == shifted.episode


def test_jobs_use_clean_sources_first_and_four_axis_shifts() -> None:
    screen = {
        "collectable_cases": [
            {
                "layout_id": 0,
                "task_id": "task0",
                "episode": 20,
                "clean": False,
                "rank": [0.0],
            },
            {
                "layout_id": 0,
                "task_id": "task0",
                "episode": 10,
                "clean": True,
                "rank": [1.0],
            },
        ]
    }
    jobs = perturbation_jobs(screen, magnitude_mm=2.0, sources_per_cell=1)

    assert len(jobs) == 4
    assert {job["source_episode"] for job in jobs} == {10}
    assert {tuple(job["tool_shift_mm"]) for job in jobs} == {
        (-2.0, 0.0),
        (0.0, -2.0),
        (0.0, 2.0),
        (2.0, 0.0),
    }
