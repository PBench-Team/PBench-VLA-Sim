from __future__ import annotations

import pytest

from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.layout import instantiate_scene
from tasks.desk01_v2.pipeline import resolve_object_order


def test_left_to_right_object_order_uses_initial_block_centers() -> None:
    scene = get_scene("D4")
    instance = instantiate_scene(
        scene,
        890000,
        task_index=0,
        sampling_mode="task_layout_restricted",
        layout_id="red_left_yellow_right",
    )
    targets = scene["tasks"][0]["targets"]

    resolved = resolve_object_order(instance, targets, "left_to_right")

    assert list(resolved) == sorted(
        resolved,
        key=lambda block_id: (instance.placement(block_id).center_m[0], block_id),
    )
    assert set(resolved) == {block_id for block_id, box_id in targets.items() if box_id}


def test_object_order_rejects_an_unknown_policy() -> None:
    scene = get_scene("D4")
    instance = instantiate_scene(
        scene,
        890001,
        task_index=0,
        sampling_mode="task_layout_restricted",
        layout_id="red_left_yellow_right",
    )
    for policy in ("search", "alternate"):
        with pytest.raises(ValueError, match="unsupported object order"):
            resolve_object_order(instance, scene["tasks"][0]["targets"], policy)
