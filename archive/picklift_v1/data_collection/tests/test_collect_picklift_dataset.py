from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

import so101_nexus_mujoco  # noqa: F401 - registers MuJoCo env IDs
from so101_nexus_core import CubeObject, JointPositions, MeshObject, PickConfig, YCBObject

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SCRIPT_PATH = _REPO_ROOT / "data_collection" / "collect_picklift_dataset.py"
_SPEC = importlib.util.spec_from_file_location("collect_picklift_dataset", _SCRIPT_PATH)
assert _SPEC is not None
collect_picklift_dataset = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = collect_picklift_dataset
_SPEC.loader.exec_module(collect_picklift_dataset)
import picklift_collection.rollout as rollout_module  # noqa: E402
from picklift_collection.config import MotionRule  # noqa: E402
from picklift_collection.writer import INDEX_FEATURE_NAMES  # noqa: E402


def _duration_by_name(rules, name: str) -> int:
    return next(rule.duration for rule in rules if rule.name == name)


def _lerobot_norm_components(*, gripper_limits_rad: tuple[float, float] = (-0.2, 1.2)):
    pytest.importorskip("lerobot")

    from so101_nexus_core.lerobot_adapter.normalization import (
        build_so101_motors,
        read_gripper_limits_rad,
    )
    from so101_nexus_core.lerobot_adapter.synthetic_calibration import (
        build_synthetic_calibration,
    )

    return {
        "motors": build_so101_motors(use_degrees=False),
        "calibration": build_synthetic_calibration(),
        "gripper_limits_rad": gripper_limits_rad,
        "read_gripper_limits_rad": read_gripper_limits_rad,
    }


def _write_obj(path: Path, verts: np.ndarray, faces: list[tuple[int, int, int]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")


def _make_offset_mesh_object(tmp_path: Path, offset_xyz: np.ndarray) -> MeshObject:
    base_verts = np.array(
        [
            [0.02, 0.00, 0.00],
            [-0.02, 0.00, 0.00],
            [0.00, 0.02, 0.00],
            [0.00, -0.02, 0.00],
            [0.00, 0.00, 0.02],
            [0.00, 0.00, -0.02],
        ],
        dtype=np.float64,
    )
    faces = [
        (1, 3, 5),
        (3, 2, 5),
        (2, 4, 5),
        (4, 1, 5),
        (3, 1, 6),
        (2, 3, 6),
        (4, 2, 6),
        (1, 4, 6),
    ]
    verts = base_verts + offset_xyz
    collision_path = tmp_path / "collision.obj"
    visual_path = tmp_path / "visual.obj"
    _write_obj(collision_path, verts, faces)
    _write_obj(visual_path, verts, faces)
    return MeshObject(
        collision_mesh_path=str(collision_path),
        visual_mesh_path=str(visual_path),
        mass=0.01,
        name="offset mesh",
    )


def test_gripper_percent_roundtrip() -> None:
    gripper_range = collect_picklift_dataset.GripperRange(low_rad=-0.2, high_rad=1.8)

    for pct in (0.0, 25.0, 50.0, 100.0):
        rad = collect_picklift_dataset.gripper_percent_to_rad(pct, gripper_range)
        assert collect_picklift_dataset.gripper_rad_to_percent(rad, gripper_range) == pytest.approx(
            pct
        )


def test_qpos_rad_to_dataset_units_matches_lerobot_normalization() -> None:
    components = _lerobot_norm_components()

    from so101_nexus_core.config import SO101_JOINT_NAMES
    from so101_nexus_core.lerobot_adapter.normalization import (
        normalize_ticks,
        sim_rad_to_motor_ticks,
    )

    qpos = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6], dtype=np.float64)

    actual = collect_picklift_dataset.qpos_rad_to_dataset_units(
        qpos,
        motors=components["motors"],
        calibration=components["calibration"],
        gripper_limits_rad=components["gripper_limits_rad"],
    )

    ticks = sim_rad_to_motor_ticks(
        qpos,
        calibration=components["calibration"],
        gripper_limits_rad=components["gripper_limits_rad"],
    )
    expected_values = normalize_ticks(
        ticks,
        motors=components["motors"],
        calibration=components["calibration"],
    )
    expected = np.array([expected_values[name] for name in SO101_JOINT_NAMES], dtype=np.float32)

    np.testing.assert_allclose(actual, expected)


def test_expert_action_is_finite_and_within_action_bounds() -> None:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        observations=[JointPositions()],
        obs_mode="state",
        robot_init_qpos_noise=0.0,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=1)
        start_qpos = env.unwrapped._get_current_qpos()
        expert = collect_picklift_dataset.PickLiftScriptedExpert(
            max_steps=240, robot=collect_picklift_dataset.RobotTrialConfig()
        )
        expert.reset(env)
        stage, action = expert.action_for_step(0)
        trial = expert.trial_spec(seed=1)
        gripper_range = collect_picklift_dataset.GripperRange(
            float(env.action_space.low[5]),
            float(env.action_space.high[5]),
        )

        assert stage == "open_gripper"
        assert action.shape == (6,)
        assert np.isfinite(action).all()
        assert np.all(action >= env.action_space.low)
        assert np.all(action <= env.action_space.high)
        assert action[:5] == pytest.approx(start_qpos[:5])
        open_duration = _duration_by_name(trial.motion_rules, "open_gripper")
        open_target = collect_picklift_dataset.gripper_percent_to_rad(
            40.0,
            gripper_range,
        )
        expected_first_gripper = (
            start_qpos[5] + (open_target - start_qpos[5]) / open_duration
        )
        assert action[5] == pytest.approx(expected_first_gripper)
        assert expert.action_for_step(20)[0] == "approach_above"
        assert trial.seed == 1
        assert len(trial.object_placement.pose) == 7
        assert [rule.name for rule in trial.motion_rules] == [
            "open_gripper",
            "approach_above",
            "descend",
            "close_gripper",
            "lift",
            "success_hold",
        ]
        assert trial.robot.assisted_grasp is True
    finally:
        env.close()


def test_robot_trial_config_sampling_is_reproducible() -> None:
    kwargs = {
        "assisted_grasp": True,
        "robot_init_qpos_noise": 0.0,
        "wrist_roll_rad_min": 2.04,
        "wrist_roll_rad_max": 2.24,
        "open_gripper_percent_min": 35.0,
        "open_gripper_percent_max": 45.0,
        "closed_gripper_percent_min": 5.0,
        "closed_gripper_percent_max": 12.0,
        "grasp_z_offset_min": -0.002,
        "grasp_z_offset_max": 0.006,
        "approach_z_offset_min": 0.055,
        "approach_z_offset_max": 0.075,
        "lift_z_offset_min": 0.100,
        "lift_z_offset_max": 0.130,
        "contact_stop_enabled": True,
        "contact_stop_force_threshold": 0.05,
        "contact_stop_squeeze_percent": 2.0,
    }

    first = collect_picklift_dataset.RobotTrialConfig.sample(np.random.default_rng(7), **kwargs)
    second = collect_picklift_dataset.RobotTrialConfig.sample(np.random.default_rng(7), **kwargs)

    assert first == second
    assert first.grasp_mode in collect_picklift_dataset.ENABLED_GRASP_MODE_NAMES
    assert first.to_dict()["grasp_mode"] == first.grasp_mode
    assert len(first.duration_extra_frames) > 0
    assert first.to_dict()["duration_extra_frames"] == list(first.duration_extra_frames)
    assert first.to_dict()["grasp_offset_xyz"] == list(first.grasp_offset_xyz)
    assert first.open_gripper_timing in {"start", "before_descend"}
    assert first.to_dict()["open_gripper_timing"] == first.open_gripper_timing
    assert first.to_dict()["contact_stop_enabled"] is True
    assert first.to_dict()["contact_stop_force_threshold"] == pytest.approx(0.05)
    assert first.to_dict()["contact_stop_squeeze_percent"] == pytest.approx(2.0)


def test_contact_stop_cli_defaults_and_disable_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["collect_picklift_dataset.py"])
    args = collect_picklift_dataset.parse_args()
    kwargs = collect_picklift_dataset._collect_kwargs(args, seed=1, live=False)

    assert args.disable_contact_stop is False
    assert kwargs["sampling_kwargs"]["contact_stop_enabled"] is True
    assert kwargs["sampling_kwargs"]["contact_stop_force_threshold"] == pytest.approx(0.5)
    assert kwargs["sampling_kwargs"]["contact_stop_squeeze_percent"] == pytest.approx(0.0)

    monkeypatch.setattr(sys, "argv", ["collect_picklift_dataset.py", "--disable-contact-stop"])
    args = collect_picklift_dataset.parse_args()
    kwargs = collect_picklift_dataset._collect_kwargs(args, seed=1, live=False)

    assert kwargs["sampling_kwargs"]["contact_stop_enabled"] is False


def test_failed_episode_cli_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["collect_picklift_dataset.py"])
    args = collect_picklift_dataset.parse_args()

    assert args.save_failed_episodes is False
    assert args.failure_output_dir == Path("datasets-failure/picklift_cube_lerobot_v2")


def test_failed_episode_output_must_be_separate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "dataset"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_picklift_dataset.py",
            "--save-failed-episodes",
            "--output-dir",
            str(output_dir),
            "--failure-output-dir",
            str(output_dir / "failures"),
        ],
    )
    args = collect_picklift_dataset.parse_args()

    with pytest.raises(SystemExit, match="must be separate"):
        collect_picklift_dataset.validate_args(args)


def test_main_routes_failed_episodes_to_separate_writer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    writers = {}

    class FakeWriter:
        def __init__(self, root: Path, **_kwargs) -> None:
            self.trials = []
            self.episodes = []
            self.metadata = []
            writers[Path(root)] = self

        def write_trial_result(self, **kwargs) -> None:
            self.trials.append(kwargs)

        def write_episode(self, **kwargs) -> None:
            self.episodes.append(kwargs)

        def write_metadata(self, **kwargs) -> None:
            self.metadata.append(kwargs)

    trial = SimpleNamespace(task_description="Pick up the red cube.")
    outcomes = iter(
        [
            (False, [object()], trial),
            (True, [object()], trial),
        ]
    )
    success_dir = tmp_path / "success"
    failure_dir = tmp_path / "failure"
    monkeypatch.setattr(collect_picklift_dataset, "LeRobotV20Writer", FakeWriter)
    monkeypatch.setattr(
        collect_picklift_dataset,
        "collect_one_attempt",
        lambda **_kwargs: next(outcomes),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_picklift_dataset.py",
            "--episodes",
            "1",
            "--max-attempts",
            "2",
            "--debug-live-episodes",
            "0",
            "--output-dir",
            str(success_dir),
            "--save-failed-episodes",
            "--failure-output-dir",
            str(failure_dir),
        ],
    )

    collect_picklift_dataset.main()

    assert len(writers[success_dir].trials) == 2
    assert len(writers[success_dir].episodes) == 1
    assert writers[success_dir].metadata == [{"total_episodes": 1}]
    assert len(writers[failure_dir].trials) == 1
    assert writers[failure_dir].trials[0]["success"] is False
    assert writers[failure_dir].episodes[0]["episode_index"] == 0
    assert writers[failure_dir].metadata == [{"total_episodes": 1}]


@pytest.mark.parametrize(
    "argv",
    [
        ["collect_picklift_dataset.py", "--contact-stop-force-threshold", "-0.1"],
        ["collect_picklift_dataset.py", "--contact-stop-squeeze-percent", "-0.1"],
    ],
)
def test_contact_stop_cli_rejects_negative_values(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    args = collect_picklift_dataset.parse_args()

    with pytest.raises(SystemExit):
        collect_picklift_dataset.validate_args(args)


def test_success_hold_duration_defaults_to_two_frames() -> None:
    robot = collect_picklift_dataset.RobotTrialConfig(grasp_mode="top_down")
    rules = robot.motion_rules(max_steps=300)

    assert _duration_by_name(rules, "success_hold") == 2


def test_default_max_steps_preserves_twenty_frame_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["collect_picklift_dataset.py"])

    args = collect_picklift_dataset.parse_args()

    assert args.max_steps == 300
    for mode in collect_picklift_dataset.ENABLED_GRASP_MODE_NAMES:
        robot = collect_picklift_dataset.RobotTrialConfig(grasp_mode=mode)
        rules = robot.motion_rules(max_steps=args.max_steps)
        assert _duration_by_name(rules, "lift") == 20


def test_collect_kwargs_preserves_camera_view_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_picklift_dataset.py",
            "--camera-view-mode",
            "overhead",
        ],
    )

    args = collect_picklift_dataset.parse_args()
    kwargs = collect_picklift_dataset._collect_kwargs(args, seed=1, live=False)

    assert kwargs["env_kwargs"]["camera_view_mode"] == "overhead"


def test_collect_kwargs_splits_env_and_sampling_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_picklift_dataset.py",
            "--spawn-min-radius",
            "0.09",
            "--spawn-max-radius",
            "0.17",
            "--spawn-angle-half-range-deg",
            "90",
            "--camera-view-mode",
            "overhead",
            "--robot-init-qpos-noise",
            "0.03",
            "--wrist-roll-rad-min",
            "2.1",
            "--wrist-roll-rad-max",
            "2.2",
            "--open-gripper-percent-min",
            "38",
            "--open-gripper-percent-max",
            "48",
            "--closed-gripper-percent-min",
            "6",
            "--closed-gripper-percent-max",
            "9",
            "--grasp-z-offset-min",
            "-0.003",
            "--grasp-z-offset-max",
            "0.002",
            "--approach-z-offset-min",
            "0.071",
            "--approach-z-offset-max",
            "0.081",
            "--lift-z-offset-min",
            "0.101",
            "--lift-z-offset-max",
            "0.121",
            "--strict-physics",
            "--disable-contact-stop",
        ],
    )

    args = collect_picklift_dataset.parse_args()
    kwargs = collect_picklift_dataset._collect_kwargs(args, seed=7, live=True)

    assert kwargs["seed"] == 7
    assert kwargs["live"] is True
    assert kwargs["env_kwargs"] == {
        "spawn_min_radius": pytest.approx(0.09),
        "spawn_max_radius": pytest.approx(0.17),
        "spawn_angle_half_range_deg": pytest.approx(90.0),
        "camera_view_mode": "overhead",
        "robot_init_qpos_noise": pytest.approx(0.03),
    }
    assert kwargs["sampling_kwargs"] == {
        "assisted_grasp": False,
        "robot_init_qpos_noise": pytest.approx(0.03),
        "wrist_roll_rad_min": pytest.approx(2.1),
        "wrist_roll_rad_max": pytest.approx(2.2),
        "open_gripper_percent_min": pytest.approx(38.0),
        "open_gripper_percent_max": pytest.approx(48.0),
        "closed_gripper_percent_min": pytest.approx(6.0),
        "closed_gripper_percent_max": pytest.approx(9.0),
        "contact_stop_enabled": False,
        "contact_stop_force_threshold": pytest.approx(0.5),
        "contact_stop_squeeze_percent": pytest.approx(0.0),
        "grasp_z_offset_min": pytest.approx(-0.003),
        "grasp_z_offset_max": pytest.approx(0.002),
        "approach_z_offset_min": pytest.approx(0.071),
        "approach_z_offset_max": pytest.approx(0.081),
        "lift_z_offset_min": pytest.approx(0.101),
        "lift_z_offset_max": pytest.approx(0.121),
    }


def test_top_down_can_delay_open_gripper_until_before_descend() -> None:
    robot = collect_picklift_dataset.RobotTrialConfig(
        grasp_mode="top_down",
        open_gripper_percent=50.0,
        closed_gripper_percent=8.0,
        open_gripper_timing="before_descend",
    )
    rules = robot.motion_rules(max_steps=240)

    assert [rule.name for rule in rules] == [
        "approach_above",
        "open_gripper",
        "descend",
        "close_gripper",
        "lift",
        "success_hold",
    ]
    assert rules[0].gripper_percent == pytest.approx(8.0)
    assert rules[1].gripper_percent == pytest.approx(50.0)
    assert rules[2].gripper_percent == pytest.approx(50.0)


def test_initial_open_gripper_in_sampled_range_skips_open_stage() -> None:
    robot = collect_picklift_dataset.RobotTrialConfig(
        grasp_mode="top_down",
        open_gripper_percent=50.0,
        closed_gripper_percent=8.0,
        open_gripper_timing="before_descend",
        open_gripper_percent_range=(30.0, 50.0),
    ).with_initial_gripper_percent(42.0)
    rules = robot.motion_rules(max_steps=240)

    assert robot.skip_open_gripper is True
    assert robot.open_gripper_percent == pytest.approx(42.0)
    assert [rule.name for rule in rules] == [
        "approach_above",
        "descend",
        "close_gripper",
        "lift",
        "success_hold",
    ]
    assert rules[0].gripper_percent == pytest.approx(42.0)
    assert rules[1].gripper_percent == pytest.approx(42.0)


def test_close_gripper_stage_closes_gradually() -> None:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        observations=[JointPositions()],
        obs_mode="state",
        robot_init_qpos_noise=0.0,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=1)
        robot = collect_picklift_dataset.RobotTrialConfig(
            open_gripper_percent=40.0,
            closed_gripper_percent=5.0,
            open_gripper_timing="start",
            contact_stop_enabled=True,
        )
        expert = collect_picklift_dataset.PickLiftScriptedExpert(max_steps=240, robot=robot)
        expert.reset(env)
        gripper_range = collect_picklift_dataset.GripperRange(
            float(env.action_space.low[5]),
            float(env.action_space.high[5]),
        )
        rules = robot.motion_rules(max_steps=240)
        close_start = 0
        close_duration = 0
        for rule in rules:
            if rule.name == "close_gripper":
                close_duration = rule.duration
                break
            close_start += rule.duration

        first_stage, first_action = expert.action_for_step(close_start)
        last_stage, last_action = expert.action_for_step(close_start + close_duration - 1)
        first_pct = collect_picklift_dataset.gripper_rad_to_percent(
            float(first_action[5]),
            gripper_range,
        )
        last_pct = collect_picklift_dataset.gripper_rad_to_percent(
            float(last_action[5]),
            gripper_range,
        )

        assert first_stage == "close_gripper"
        assert last_stage == "close_gripper"
        assert 5.0 < first_pct < 40.0
        assert last_pct == pytest.approx(5.0)
    finally:
        env.close()


def test_expert_grasp_center_uses_upstream_inner_boxes() -> None:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        observations=[JointPositions()],
        obs_mode="state",
        robot_init_qpos_noise=0.0,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=1)
        expert = collect_picklift_dataset.PickLiftScriptedExpert(
            max_steps=240,
            robot=collect_picklift_dataset.RobotTrialConfig(),
        )
        expert.reset(env)
        for planned_stage in expert._stages:
            assert np.isfinite(planned_stage.action).all()
            assert np.all(planned_stage.action >= env.action_space.low)
            assert np.all(planned_stage.action <= env.action_space.high)

        unwrapped = env.unwrapped
        expected = 0.5 * (
            unwrapped.data.geom_xpos[expert._static_grasp_geom_id]
            + unwrapped.data.geom_xpos[expert._moving_grasp_geom_id]
        )
        actual = expert._get_grasp_center(env)
        np.testing.assert_allclose(actual, expected, atol=0.0, rtol=0.0)

    finally:
        env.close()


def test_contact_stop_latches_gripper_after_two_sided_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        observations=[JointPositions()],
        obs_mode="state",
        robot_init_qpos_noise=0.0,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=1)
        robot = collect_picklift_dataset.RobotTrialConfig(
            open_gripper_percent=40.0,
            closed_gripper_percent=5.0,
            contact_stop_enabled=True,
            contact_stop_force_threshold=0.05,
            contact_stop_squeeze_percent=2.0,
        )
        expert = collect_picklift_dataset.PickLiftScriptedExpert(max_steps=240, robot=robot)
        expert.reset(env)
        gripper_range = collect_picklift_dataset.GripperRange(
            float(env.action_space.low[5]),
            float(env.action_space.high[5]),
        )
        current_gripper_rad = collect_picklift_dataset.gripper_percent_to_rad(25.0, gripper_range)
        gripper_qpos_addr = env.unwrapped.model.jnt_qposadr[env.unwrapped._joint_ids[5]]
        env.unwrapped.data.qpos[gripper_qpos_addr] = current_gripper_rad
        monkeypatch.setattr(
            expert,
            "_finger_object_contact_forces",
            lambda _env: (0.1, 0.1),
        )

        expert.update_contact_stop(env, "close_gripper")

        expected_latched_rad = collect_picklift_dataset.gripper_percent_to_rad(23.0, gripper_range)
        rules = robot.motion_rules(max_steps=240)
        lift_start = 0
        for rule in rules:
            if rule.name == "lift":
                break
            lift_start += rule.duration
        stage, action = expert.action_for_step(lift_start)

        assert stage == "lift"
        assert action[5] == pytest.approx(expected_latched_rad)
    finally:
        env.close()


def test_contact_stop_latches_when_env_reports_grasping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PickConfig(
        objects=[CubeObject(color="red")],
        n_distractors=0,
        observations=[JointPositions()],
        obs_mode="state",
        robot_init_qpos_noise=0.0,
    )
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=config,
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=1)
        robot = collect_picklift_dataset.RobotTrialConfig(
            open_gripper_percent=40.0,
            closed_gripper_percent=5.0,
            contact_stop_enabled=True,
            contact_stop_force_threshold=0.05,
            contact_stop_squeeze_percent=2.0,
        )
        expert = collect_picklift_dataset.PickLiftScriptedExpert(max_steps=240, robot=robot)
        expert.reset(env)
        gripper_range = collect_picklift_dataset.GripperRange(
            float(env.action_space.low[5]),
            float(env.action_space.high[5]),
        )
        current_gripper_rad = collect_picklift_dataset.gripper_percent_to_rad(25.0, gripper_range)
        gripper_qpos_addr = env.unwrapped.model.jnt_qposadr[env.unwrapped._joint_ids[5]]
        env.unwrapped.data.qpos[gripper_qpos_addr] = current_gripper_rad
        monkeypatch.setattr(
            expert,
            "_finger_object_contact_forces",
            lambda _env: (0.0, 0.0),
        )
        monkeypatch.setattr(env.unwrapped, "_is_grasping", lambda: 1.0)

        expert.update_contact_stop(env, "close_gripper")

        expected_latched_rad = collect_picklift_dataset.gripper_percent_to_rad(23.0, gripper_range)
        rules = robot.motion_rules(max_steps=240)
        lift_start = 0
        for rule in rules:
            if rule.name == "lift":
                break
            lift_start += rule.duration
        stage, action = expert.action_for_step(lift_start)

        assert stage == "lift"
        assert action[5] == pytest.approx(expected_latched_rad)
    finally:
        env.close()


def test_grasp_mode_sampling_can_be_controlled_by_enabled_list() -> None:
    rng = np.random.default_rng(11)

    assert (
        collect_picklift_dataset.sample_grasp_mode_name(rng, ("top_down",))
        == "top_down"
    )
    with pytest.raises(ValueError):
        collect_picklift_dataset.sample_grasp_mode_name(rng, ("missing_mode",))


def test_robot_trial_config_sample_maps_z_offsets_into_xyz_fields() -> None:
    robot = collect_picklift_dataset.RobotTrialConfig.sample(
        np.random.default_rng(3),
        assisted_grasp=False,
        robot_init_qpos_noise=0.02,
        wrist_roll_rad_min=2.15,
        wrist_roll_rad_max=2.15,
        open_gripper_percent_min=41.0,
        open_gripper_percent_max=41.0,
        closed_gripper_percent_min=7.0,
        closed_gripper_percent_max=7.0,
        grasp_z_offset_min=-0.001,
        grasp_z_offset_max=-0.001,
        approach_z_offset_min=0.073,
        approach_z_offset_max=0.073,
        lift_z_offset_min=0.119,
        lift_z_offset_max=0.119,
        contact_stop_enabled=False,
        contact_stop_force_threshold=0.07,
        contact_stop_squeeze_percent=1.5,
    )

    assert robot.grasp_mode == "top_down"
    assert robot.assisted_grasp is False
    assert robot.robot_init_qpos_noise == pytest.approx(0.02)
    assert robot.wrist_roll_rad == pytest.approx(2.15)
    assert robot.open_gripper_percent == pytest.approx(41.0)
    assert robot.closed_gripper_percent == pytest.approx(7.0)
    assert robot.grasp_offset_xyz == pytest.approx((0.0, 0.0, -0.001))
    assert robot.approach_offset_xyz == pytest.approx((0.0, 0.0, 0.073))
    assert robot.lift_offset_xyz == pytest.approx((0.0, 0.0, 0.119))
    assert robot.contact_stop_enabled is False
    assert robot.contact_stop_force_threshold == pytest.approx(0.07)
    assert robot.contact_stop_squeeze_percent == pytest.approx(1.5)


def _collect_one_attempt_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, float | int | bool]:
    monkeypatch.setattr(sys, "argv", ["collect_picklift_dataset.py"])
    args = collect_picklift_dataset.parse_args()
    kwargs = collect_picklift_dataset._collect_kwargs(args, seed=1, live=False)
    kwargs["max_steps"] = 10
    return kwargs


def _stub_dataset_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        rollout_module,
        "_build_lerobot_normalization_context",
        lambda _env: {
            "motors": {},
            "calibration": {},
            "gripper_limits_rad": (-0.2, 1.2),
        },
    )
    monkeypatch.setattr(
        rollout_module,
        "qpos_rad_to_dataset_units",
        lambda qpos, **_: np.asarray(qpos, dtype=np.float32),
    )


class _FakePickLiftEnv:
    def __init__(self) -> None:
        self.unwrapped = self
        self.action_space = SimpleNamespace(
            low=np.full(6, -1.0, dtype=np.float32),
            high=np.full(6, 1.0, dtype=np.float32),
        )
        self.closed = False

    def reset(self, *, seed: int, options=None):
        return self._get_obs(), {}

    def step(self, action):
        return self._get_obs(), 0.0, False, False, {}

    def render(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def _get_tcp_pose(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])

    def _get_target_pose(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0])

    def _get_target_reference_pos(self) -> np.ndarray:
        return np.array([0.1, -0.2, 0.07])

    def _get_obs(self) -> dict[str, np.ndarray]:
        return {
            "state": np.zeros(6, dtype=np.float32),
            "wrist_camera": np.zeros((1, 1, 3), dtype=np.uint8),
            "overhead_camera": np.zeros((1, 1, 3), dtype=np.uint8),
        }

    def _get_info(self) -> dict[str, float | bool]:
        return {
            "is_grasped": 1.0,
            "lift_height": 0.05,
            "success": True,
        }


class _FakeLowTcpPickLiftEnv(_FakePickLiftEnv):
    def __init__(self, tcp_z: float) -> None:
        super().__init__()
        self._tcp_z = tcp_z

    def _get_tcp_pose(self) -> np.ndarray:
        return np.array([0.0, 0.0, self._tcp_z, 1.0, 0.0, 0.0, 0.0])


def _fake_expert_cls(successes: tuple[bool, ...]):
    class _FakePickLiftScriptedExpert:
        def __init__(self, *, max_steps: int, robot) -> None:
            self.motion_rules = (
                MotionRule(
                    name="lift",
                    target_offset_xyz=(0.0, 0.0, 0.1),
                    gripper_percent=5.0,
                    duration=2,
                ),
                MotionRule(
                    name="success_hold",
                    target_offset_xyz=(0.0, 0.0, 0.1),
                    gripper_percent=5.0,
                    duration=3,
                    solve_ik=False,
                ),
            )
            self._success_index = 0

        def reset(self, env) -> None:
            pass

        def trial_spec(self, *, seed: int):
            return collect_picklift_dataset.TrialSpec(
                seed=seed,
                object_placement=collect_picklift_dataset.ObjectPlacement(
                    pose=(0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0),
                ),
                robot=collect_picklift_dataset.RobotTrialConfig(),
                motion_rules=self.motion_rules,
            )

        def action_for_step(self, step_index: int):
            stage = "lift" if step_index < 2 else "success_hold"
            return stage, np.zeros(6, dtype=np.float32)

        def update_contact_stop(self, env, stage: str) -> None:
            pass

        def apply_assist_if_needed(self, env, stage: str) -> bool:
            return False

        def effective_success(self, env, info, assisted_active: bool) -> bool:
            success = successes[min(self._success_index, len(successes) - 1)]
            self._success_index += 1
            return success

    return _FakePickLiftScriptedExpert


def test_collect_one_attempt_finishes_after_success_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollout_module, "make_env", lambda **kwargs: _FakePickLiftEnv())
    monkeypatch.setattr(
        rollout_module,
        "PickLiftScriptedExpert",
        _fake_expert_cls((True, True, True, True, True)),
    )
    _stub_dataset_normalization(monkeypatch)

    ok, records, _trial = collect_picklift_dataset.collect_one_attempt(
        **_collect_one_attempt_kwargs(monkeypatch)
    )

    assert ok is True
    assert [record.stage for record in records] == [
        "lift",
        "lift",
        "success_hold",
        "success_hold",
        "success_hold",
    ]
    assert all(record.target_pos == [0.1, -0.2, 0.07] for record in records)


def test_collect_one_attempt_fails_if_success_hold_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rollout_module, "make_env", lambda **kwargs: _FakePickLiftEnv())
    monkeypatch.setattr(
        rollout_module,
        "PickLiftScriptedExpert",
        _fake_expert_cls((True, True, True, False, True)),
    )
    _stub_dataset_normalization(monkeypatch)

    ok, records, _trial = collect_picklift_dataset.collect_one_attempt(
        **_collect_one_attempt_kwargs(monkeypatch)
    )

    assert ok is False
    assert [record.effective_success for record in records] == [
        True,
        True,
        True,
        False,
        True,
    ]
    assert all(record.target_pos == [0.1, -0.2, 0.07] for record in records)


def test_collect_one_attempt_recreates_env_with_zero_robot_init_noise_when_tcp_is_too_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_env_calls: list[dict[str, object]] = []
    envs = [_FakeLowTcpPickLiftEnv(0.01), _FakeLowTcpPickLiftEnv(0.1)]

    def fake_make_env(**kwargs):
        make_env_calls.append(dict(kwargs))
        return envs[len(make_env_calls) - 1]

    monkeypatch.setattr(rollout_module, "make_env", fake_make_env)
    monkeypatch.setattr(
        rollout_module,
        "PickLiftScriptedExpert",
        _fake_expert_cls((True, True, True, True, True)),
    )
    _stub_dataset_normalization(monkeypatch)

    kwargs = _collect_one_attempt_kwargs(monkeypatch)
    kwargs["env_kwargs"] = {
        **kwargs["env_kwargs"],
        "spawn_min_radius": 0.09,
        "spawn_max_radius": 0.17,
        "camera_view_mode": "overhead",
        "robot_init_qpos_noise": 0.04,
    }

    ok, records, _trial = collect_picklift_dataset.collect_one_attempt(**kwargs)

    assert ok is True
    assert len(records) == 5
    assert len(make_env_calls) == 2
    assert make_env_calls[0]["robot_init_qpos_noise"] == pytest.approx(0.04)
    assert make_env_calls[1]["robot_init_qpos_noise"] == pytest.approx(0.0)
    assert make_env_calls[1]["spawn_min_radius"] == pytest.approx(0.09)
    assert make_env_calls[1]["spawn_max_radius"] == pytest.approx(0.17)
    assert make_env_calls[1]["camera_view_mode"] == "overhead"
    assert envs[0].closed is True
    assert envs[1].closed is True


def test_object_placement_from_env_keeps_raw_pose() -> None:
    placement = collect_picklift_dataset.ObjectPlacement.from_env(_FakePickLiftEnv())

    assert placement.pose == (0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(placement.position, [0.0, 0.0, 0.08])


def test_expert_descend_target_uses_reference_pos_for_offset_mesh(tmp_path: Path) -> None:
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=PickConfig(objects=[_make_offset_mesh_object(tmp_path, np.array([0.0, 0.01, 0.0]))]),
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=0)
        expert = collect_picklift_dataset.PickLiftScriptedExpert(
            max_steps=240, robot=collect_picklift_dataset.RobotTrialConfig()
        )
        expert.reset(env)
        components = _lerobot_norm_components()

        descend = next(
            stage
            for stage in expert.planned_stages(
                motors=components["motors"],
                calibration=components["calibration"],
                gripper_limits_rad=components["read_gripper_limits_rad"](env),
            )
            if stage["name"] == "descend"
        )
        np.testing.assert_allclose(
            descend["target_grasp_center"],
            env.unwrapped._get_target_reference_pos(),
            atol=1e-6,
        )
        assert not np.allclose(
            env.unwrapped._get_target_pose()[:3],
            env.unwrapped._get_target_reference_pos(),
        )
    finally:
        env.close()


def test_golf_ball_expert_descend_target_uses_reference_pos() -> None:
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=PickConfig(objects=[YCBObject(model_id="058_golf_ball")]),
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=0)
        expert = collect_picklift_dataset.PickLiftScriptedExpert(
            max_steps=240, robot=collect_picklift_dataset.RobotTrialConfig()
        )
        expert.reset(env)
        components = _lerobot_norm_components()

        descend = next(
            stage
            for stage in expert.planned_stages(
                motors=components["motors"],
                calibration=components["calibration"],
                gripper_limits_rad=components["read_gripper_limits_rad"](env),
            )
            if stage["name"] == "descend"
        )
        reference_pos = env.unwrapped._get_target_reference_pos()
        np.testing.assert_allclose(descend["target_grasp_center"], reference_pos, atol=5e-5)
        assert np.linalg.norm(env.unwrapped._get_target_pose()[:3] - reference_pos) > 0.01
    finally:
        env.close()


def test_assisted_grasp_aligns_reference_pos_for_offset_mesh(tmp_path: Path) -> None:
    env = gym.make(
        "MuJoCoPickLift-v1",
        config=PickConfig(objects=[_make_offset_mesh_object(tmp_path, np.array([0.0, 0.01, 0.0]))]),
        render_mode=None,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset(seed=0)
        expert = collect_picklift_dataset.PickLiftScriptedExpert(
            max_steps=240, robot=collect_picklift_dataset.RobotTrialConfig()
        )
        expert.reset(env)
        desired_reference_pos = expert._get_grasp_center(env) - np.array(
            expert.robot.grasp_offset_xyz,
            dtype=np.float64,
        )
        desired_reference_pos[2] = max(desired_reference_pos[2], expert._initial_obj_z)

        assert expert.apply_assist_if_needed(env, "lift") is True
        np.testing.assert_allclose(
            env.unwrapped._get_target_reference_pos(),
            desired_reference_pos,
            atol=1e-6,
        )
    finally:
        env.close()


def test_lerobot_v20_writer_writes_episode_files(tmp_path: Path) -> None:
    writer = collect_picklift_dataset.LeRobotV20Writer(
        tmp_path / "dataset",
        fps=20,
        image_shape=(16, 16, 3),
    )
    records = [
        collect_picklift_dataset.StepRecord(
            observation_state=np.zeros(6, dtype=np.float32),
            action=np.ones(6, dtype=np.float32),
            eef_pose=np.array([0.0, 0.0, 0.1 + idx, 1.0, 0.0, 0.0, 0.0]),
            wrist_image=np.full((16, 16, 3), 20 + idx, dtype=np.uint8),
            overhead_image=np.full((16, 16, 3), 120 + idx, dtype=np.uint8),
            stage="lift",
            tcp_pos=[0.0, 0.0, 0.1 + idx],
            target_pos=[0.0, 0.0, 0.05 + idx],
            is_grasped=1.0,
            lift_height=0.05,
            env_success=True,
            effective_success=True,
            assisted_grasp=True,
        )
        for idx in range(2)
    ]

    writer.write_episode(episode_index=0, records=records, save_preview=True)
    trial = collect_picklift_dataset.TrialSpec(
        seed=1,
        object_placement=collect_picklift_dataset.ObjectPlacement(
            pose=(0.15, 0.0, 0.025, 1.0, 0.0, 0.0, 0.0),
        ),
        robot=collect_picklift_dataset.RobotTrialConfig(),
        motion_rules=collect_picklift_dataset.RobotTrialConfig().motion_rules(max_steps=240),
    )
    writer.write_trial_result(
        attempt_index=1,
        episode_index=0,
        trial=trial,
        success=True,
        frame_count=len(records),
        records=records,
    )
    writer.write_metadata(total_episodes=1)

    root = tmp_path / "dataset"
    parquet_path = root / "data" / "chunk-000" / "episode_000000.parquet"
    assert parquet_path.exists()
    assert (
        root
        / "videos"
        / "chunk-000"
        / collect_picklift_dataset.WRIST_KEY
        / "episode_000000.mp4"
    ).exists()
    assert (
        root
        / "videos"
        / "chunk-000"
        / collect_picklift_dataset.OVERHEAD_KEY
        / "episode_000000.mp4"
    ).exists()
    assert (root / "videos" / "chunk-000" / "preview" / "episode_000000.mp4").exists()
    assert (root / "meta" / "info.json").exists()
    assert (root / "meta" / "tasks.jsonl").exists()
    assert (root / "meta" / "stats.json").exists()
    assert (root / "meta" / "modality.json").exists()
    assert (root / "meta" / "expert_traces" / "episode_000000.json").exists()
    assert (root / "meta" / "trials.jsonl").exists()

    table = pd.read_parquet(parquet_path)
    # Strict LeRobot v2.0 columns (+ Cartesian EEF channels) -- no auxiliary success/task strings.
    assert set(table.columns) == {
        "observation.state",
        "action",
        "observation.state.eef",
        "action.eef",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    frame = table.iloc[0]
    assert len(frame["observation.state"]) == 6
    assert len(frame["action"]) == 6
    # Global index increments across the whole dataset.
    assert table["index"].tolist() == [0, 1]

    # EEF state is the absolute 7D pose; EEF action is the delta that reached the current frame
    # (pose[t-1] -> pose[t]), matching the joint ``action`` time semantics.
    assert len(table["observation.state.eef"].iloc[0]) == 7
    assert len(table["action.eef"].iloc[0]) == 7
    np.testing.assert_allclose(table["observation.state.eef"].iloc[0], [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])
    # frame 0 has no predecessor -> identity delta.
    np.testing.assert_allclose(table["action.eef"].iloc[0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    # frame 0 (z=0.1) -> frame 1 (z=1.1) moves +1.0 in z, no rotation -> identity quaternion delta.
    np.testing.assert_allclose(table["action.eef"].iloc[-1], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-9)

    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.0"
    assert info["total_frames"] == 2
    assert info["total_episodes"] == 1
    assert info["splits"] == {"train": "0:1"}
    assert set(INDEX_FEATURE_NAMES).issubset(info["features"])

    stats = json.loads((root / "meta" / "stats.json").read_text())
    assert set(stats["action"]) == {"mean", "std", "max", "min", "count"}
    assert len(stats["action"]["mean"]) == 6
    # Image stats are per-channel, shape (C, 1, 1).
    assert np.array(stats[collect_picklift_dataset.WRIST_KEY]["mean"]).shape == (3, 1, 1)

    episode_meta = json.loads((root / "meta" / "episodes.jsonl").read_text().splitlines()[0])
    assert set(episode_meta) == {"episode_index", "tasks", "length"}
    assert episode_meta["length"] == 2

    modality = json.loads((root / "meta" / "modality.json").read_text())
    assert set(modality) == {"state", "action", "video", "annotation"}
    # EEF sub-modalities point at the dedicated Cartesian columns.
    assert modality["state"]["eef_position"]["original_key"] == "observation.state.eef"
    assert modality["action"]["eef_delta_rotation"]["original_key"] == "action.eef"
    # Joint sub-modalities use the default columns (no original_key).
    assert "original_key" not in modality["state"]["single_arm"]

    trial_meta = json.loads((root / "meta" / "trials.jsonl").read_text().splitlines()[0])
    assert trial_meta["success"] is True
    assert trial_meta["trial"]["seed"] == 1
    assert trial_meta["trial"]["robot"]["grasp_mode"] == "top_down"
    assert trial_meta["trial"]["robot"]["duration_extra_frames"] == []
    assert trial_meta["trial"]["robot"]["assisted_grasp"] is True
    assert trial_meta["trial"]["motion_rules"][0]["name"] == "open_gripper"


def test_closed_loop_state_normalization_accepts_float32_observation() -> None:
    from data_collection.eval_closed_loop import normalize_state_for_policy

    norm = _lerobot_norm_components()
    state32 = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6], dtype=np.float32)
    state_stats = {
        "min": [-100.0, -100.0, -100.0, -100.0, -100.0, 0.0],
        "max": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
    }

    result32 = normalize_state_for_policy(state32, norm, state_stats)
    result64 = normalize_state_for_policy(state32.astype(np.float64), norm, state_stats)

    assert result32.dtype == np.float32
    assert result32.shape == (1, 6)
    np.testing.assert_allclose(result32, result64, atol=1e-6, rtol=0.0)
