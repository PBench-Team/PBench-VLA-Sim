from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from so101_sim_robot.pbench.scenes import (
    apply_collection_arm_dynamics,
    collection_arm_dynamics,
)


def _scene(kind: str) -> SimpleNamespace:
    biasprm = np.zeros((6, 3))
    biasprm[:, 2] = -2.731
    return SimpleNamespace(
        kind=kind,
        model=SimpleNamespace(dof_damping=np.full(6, 0.6), actuator_biasprm=biasprm),
        arm=SimpleNamespace(dadr=np.arange(6), aids=np.arange(6)),
    )


def test_no_scene_collects_with_different_arm_dynamics() -> None:
    for kind in ("desk", "tic_tac_toe", "toaster", "microwave"):
        assert collection_arm_dynamics(kind) is None


def test_every_scene_is_left_exactly_as_the_asset_built_it() -> None:
    for kind in ("desk", "toaster"):
        scene = _scene(kind)
        applied = apply_collection_arm_dynamics(scene)
        assert applied == {"kind": kind, "applied": False}
        np.testing.assert_allclose(scene.model.dof_damping, 0.6)
        np.testing.assert_allclose(scene.model.actuator_biasprm[:, 2], -2.731)
