from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tasks.assets.toaster.model import ToasterScene
from tasks.toaster_v2.alignment.fit import propose_layout_shifts
from tasks.toaster_v2.ids import BASELINE_CASES, clip_stem
from tasks.toaster_v2.layout import (
    LAYOUT_IDS,
    TOASTER_LAYOUTS,
    layout_id_for_scene,
    object_residual_m,
    scene_for_layout,
    shifted_scene,
)
from tasks.toaster_v2.replay.clips import (
    CLIP_DIR,
    Anchor,
    RealClip,
    available_clips,
    clip_for,
)
from tasks.toaster_v2.replay.retarget import (
    PLATEAU_LEAD_FRAMES,
    PLATEAU_TRAIL_FRAMES,
    anchor_schedule,
)


EXPECTED_LAYOUT_COORDINATES = {
    0: ((0.124, 0.331), (-0.116, 0.270, 0.005)),
    1: ((0.070, 0.342), (-0.128, 0.165, 0.005)),
    2: ((0.075, 0.330), (0.166, 0.144, 0.005)),
    3: ((-0.045, 0.327), (0.140, 0.243, 0.005)),
    4: ((0.028, 0.330), (0.166, 0.144, 0.005)),
}


def test_five_layouts_are_frozen_at_the_registered_poses() -> None:
    assert LAYOUT_IDS == (0, 1, 2, 3, 4)
    for layout_id, (toaster_xy, bread_box_xyz) in EXPECTED_LAYOUT_COORDINATES.items():
        scene = scene_for_layout(layout_id)
        assert scene.toaster_center_xy_m == toaster_xy
        assert scene.bread_box_center_m == bread_box_xyz
        assert layout_id_for_scene(scene) == layout_id
        residual = object_residual_m(layout_id)
        assert residual["toaster"].shape == (3,)
        assert residual["container"].shape == (3,)
        assert float(np.linalg.norm(residual["toaster"])) <= 0.016
        assert float(np.linalg.norm(residual["container"])) <= 0.016


def test_shifted_scene_is_still_the_same_layout() -> None:
    scene = shifted_scene(4, toaster_shift_m=(0.008, -0.004))
    assert layout_id_for_scene(scene) == 4
    assert scene.toaster_center_xy_m != TOASTER_LAYOUTS[4].toaster_center_xy_m
    assert scene.bread_box_center_m == TOASTER_LAYOUTS[4].bread_box_center_m


def test_dataset_task_ids_load_legacy_clip_files() -> None:
    clip = clip_for(0, "task3")
    assert clip.task == "task3"
    assert clip.layout == 0
    path = CLIP_DIR / f"{clip_stem(0, 'task3')}.json"
    payload = json.loads(path.read_text())
    assert payload["task"] == "task0"
    assert payload["task_index"] == 3
    assert np.allclose(clip.bias_m["toaster"], 0.0)
    assert np.allclose(clip.bias_m["container"], 0.0)
    assert payload["container_bias_mm"] != [0.0, 0.0, 0.0]


def test_available_clips_are_reported_with_dataset_ids() -> None:
    pairs = available_clips()
    assert (0, "task3") in pairs
    assert (1, "task7") in pairs
    assert (0, "task0") in pairs
    assert all(task_id.startswith("task") for _, task_id in pairs)
    assert len(pairs) == 31


def test_anchor_schedule_aims_at_the_frozen_layout_not_a_per_clip_scene() -> None:
    clip = clip_for(0, "task3")
    scene = scene_for_layout(0)
    other = ToasterScene(
        toaster_center_xy_m=(0.200, 0.400),
        bread_box_center_m=(-0.050, 0.200, 0.005),
    )
    left = anchor_schedule(clip, scene)
    right = anchor_schedule(clip, other)
    assert left.shape == (clip.frame_count, 3)
    assert not np.allclose(left, 0.0)
    assert not np.allclose(left, right)
    assert np.allclose(clip.bias_m["toaster"], 0.0)
    assert np.allclose(clip.bias_m["container"], 0.0)
    np.testing.assert_allclose(left[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(left[-1], 0.0, atol=1e-12)


def test_anchor_schedule_holds_warp_when_contact_covers_the_ends() -> None:
    scene = scene_for_layout(1)
    grasp = PLATEAU_LEAD_FRAMES
    release = 80
    frames = release + PLATEAU_TRAIL_FRAMES + 1
    clip = RealClip(
        episode=1_000_000,
        layout=1,
        task="task3",
        fps=30,
        anchors=(
            Anchor(grasp, "container", (-0.10, 0.27), "grasp"),
            Anchor(release, "toaster", (0.10, 0.33), "release"),
        ),
        joints_rad=np.zeros((frames, 6)),
        bias_m={
            "toaster": np.zeros(3, dtype=float),
            "container": np.zeros(3, dtype=float),
        },
    )
    schedule = anchor_schedule(clip, scene)
    assert not np.allclose(schedule[0], 0.0)
    np.testing.assert_allclose(schedule[0], schedule[grasp], atol=1e-12)
    assert not np.allclose(schedule[-1], 0.0)
    np.testing.assert_allclose(schedule[-1], schedule[release], atol=1e-12)


def test_fit_reports_millimetre_shifts_not_per_clip_scenes() -> None:
    report = propose_layout_shifts(BASELINE_CASES)
    assert report["policy"] == "five_frozen_layouts"
    assert len(report["layouts"]) == 5
    for row in report["layouts"]:
        for key in ("suggested_toaster_shift_mm", "suggested_container_shift_mm"):
            shift = row[key]
            if shift is None:
                continue
            assert len(shift) == 3
            assert max(abs(value) for value in shift) <= 16.0
        assert row["clip_count"] >= 1
        for cell in row["cells"]:
            assert cell["clip_count"] >= 1
    assert Path(CLIP_DIR / "layout0_task0.json").is_file()
