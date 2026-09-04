from __future__ import annotations

from types import SimpleNamespace

import mujoco
import pytest

from tasks.common.scene_base import (
    RENDER_OFFSAMPLES,
    WRIST_NEAR_CLIP_M,
    make_renderer,
    set_scene_near_clip,
)


def test_common_wrist_near_clip_preserves_the_projection() -> None:
    cameras = [
        SimpleNamespace(
            frustum_near=0.020,
            frustum_top=0.018,
            frustum_bottom=-0.018,
            frustum_width=0.012,
            frustum_center=0.001,
        )
        for _ in range(2)
    ]
    original_ratios = [
        (
            camera.frustum_top / camera.frustum_near,
            camera.frustum_bottom / camera.frustum_near,
            camera.frustum_width / camera.frustum_near,
            camera.frustum_center / camera.frustum_near,
        )
        for camera in cameras
    ]

    set_scene_near_clip(SimpleNamespace(camera=cameras), WRIST_NEAR_CLIP_M)

    for camera, ratios in zip(cameras, original_ratios, strict=True):
        assert camera.frustum_near == pytest.approx(0.022)
        assert (
            camera.frustum_top / camera.frustum_near,
            camera.frustum_bottom / camera.frustum_near,
            camera.frustum_width / camera.frustum_near,
            camera.frustum_center / camera.frustum_near,
        ) == pytest.approx(ratios)


def test_common_make_renderer_disables_multisampling() -> None:
    """MSAA 的解析步骤跨进程不确定，评测要求逐位可复现，必须保持关闭。"""

    assert RENDER_OFFSAMPLES == 0
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>'
    )
    assert model.vis.quality.offsamples == 4  # MuJoCo 默认开 4x

    renderer = make_renderer(model, height=32, width=32)
    try:
        assert model.vis.quality.offsamples == RENDER_OFFSAMPLES
    finally:
        renderer.close()
