from tasks.desk01_v2.catalog import get_scene
from tasks.desk01_v2.collection.prepare import prepare_episode
from tasks.desk01_v2.expert.fallback import execute_with_grasp_fallback
from tasks.desk01_v2.expert.style import desk_motion_style


def test_styled_episode_plans_and_executes_end_to_end() -> None:
    # Smoke test for the motion-style execution path (chains, pauses, pre-close hold,
    # release opening); D5 seed 770000 succeeds at the first grasp attempt.
    scene = get_scene("D5")
    style = desk_motion_style(770000)
    prepared = prepare_episode(
        scene, 0, 770000, layout_id="box_middle_right", style=style
    )
    assert prepared.success, prepared.reject_reason

    result = execute_with_grasp_fallback(
        prepared.instance,
        scene["tasks"][0]["targets"],
        prepared.plan,
        style=style,
    )

    assert result.success, result.final_execution.reject_reason


def test_first_approach_from_home_goes_straight_to_the_block() -> None:
    # Leaving the folded home pose, the straight joint interpolation grazes the fixed
    # jaw on the shoulder link (D1 seed 700003); the route must then detour through a
    # staggered node near that line instead of the high safe nodes (up to 17 cm and
    # 10 cm forward of the block before turning back).
    import numpy as np

    from tasks.common.arm import Arm
    from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
    from tasks.desk01_v2.environment import make_env

    style = desk_motion_style(700003)
    prepared = prepare_episode(
        get_scene("D1"), 0, 700003, layout_id="blue_left_red_right", style=style
    )
    assert prepared.success, prepared.reject_reason
    env = make_env(prepared.instance)
    arm = Arm(env.model, env.data)
    first = prepared.plan.object_plans[0]
    approach = [
        np.asarray(w.qpos_rad)
        for w in first.waypoints
        if w.stage.startswith("approach")
    ]
    tcp = np.array(
        [
            arm.rigid_tcp(((1.0 - t) * a + t * b)[:5])
            for a, b in zip([ROBOT_INITIAL_QPOS_RAD, *approach], approach, strict=False)
            for t in np.linspace(0.0, 1.0, 21)
        ]
    )
    assert tcp[:, 2].max() < tcp[-1, 2] + 0.02
    low = np.minimum(tcp[0, :2], tcp[-1, :2]) - 0.01
    high = np.maximum(tcp[0, :2], tcp[-1, :2]) + 0.01
    assert np.all((tcp[:, :2] >= low) & (tcp[:, :2] <= high))


def test_styled_transport_lifts_on_the_arc() -> None:
    # The planned rigid grasp sits a few mm into the table; the close -> lift edge
    # must accept that resting depth with the held block, or every arc transport
    # falls back to the box path (v4 regression: 72/72 box in the S3 pilot).
    style = desk_motion_style(700003)
    prepared = prepare_episode(
        get_scene("D1"), 0, 700003, layout_id="blue_left_red_right", style=style
    )
    assert prepared.success, prepared.reject_reason
    paths = [
        (plan.geometry or {}).get("transport_path")
        for plan in prepared.plan.object_plans
    ]
    assert "arc" in paths, paths


def test_descent_checker_admits_tip_spheres_only_on_side_faces() -> None:
    # The tip spheres bulge past the pad face at the very tip: on the way down they may
    # graze a side face, but resting on the block top is the fixed-tip failure the
    # descent checker exists to reject.
    import mujoco

    from tasks.common.arm import Arm
    from tasks.desk01_v2.environment import make_env
    from tasks.desk01_v2.expert.planner import KinematicCollisionChecker
    from tasks.desk01_v2.expert.quality import INTENDED_TIP_GEOMS

    prepared = prepare_episode(
        get_scene("D1"), 0, 700003, layout_id="blue_left_red_right"
    )
    env = make_env(prepared.instance)
    checker = KinematicCollisionChecker(env, Arm(env.model, env.data))
    descent = checker.descent_checker()
    tips = {
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in INTENDED_TIP_GEOMS
    }
    assert descent.side_only_pad_geoms == tips <= descent.pad_geoms
    assert not checker.side_only_pad_geoms


def test_blend_checker_checks_chained_home_moves_with_the_block_released() -> None:
    # The chain is checked before it runs: a return home chained after the release
    # must see the block where the release leaves it (not at the grasp), contact-free.
    from contextlib import contextmanager

    import numpy as np

    from tasks.desk01_v2.expert.execution import _BlendChecker

    state = {"released": False}
    calls = []

    class Held:
        @contextmanager
        def released_at(self, arm, qpos):
            state["released"] = True
            try:
                yield
            finally:
                state["released"] = False

    class Checker:
        def edge_is_free(self, start, goal, **kwargs):
            calls.append((state["released"], kwargs))
            return True

    blend = _BlendChecker.__new__(_BlendChecker)
    blend.arm = None
    blend.checker = Checker()
    blend.block_id = "block"
    blend.release_q = np.zeros(6)
    blend.held = None
    q = np.zeros(6)
    assert not blend("return_home", q, q)
    assert not calls
    blend.held = Held()
    for family in ("return_home", "post_release_close"):
        assert blend(family, q, q)
    assert calls == [(True, {}), (True, {})]
