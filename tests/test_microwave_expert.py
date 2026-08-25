from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from tasks.microwave import expert as microwave_expert
from tasks.microwave import probe as microwave_probe
from tasks.microwave.catalog import ATOMIC_TASK_IDS, get_task
from tasks.microwave.config import sample_episode_config
from tasks.microwave.expert import ExpertError, execute_expert, wrist_only_target
from tasks.microwave.probe import run_task_probe
from tasks.microwave.strategy import STRATEGY
from tasks.microwave.success import JOINT_BY_TASK


def test_wrist_only_target_keeps_other_joints_and_accepts_both_directions() -> None:
    current = np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
    low = np.array([-2.0, -2.0, -2.0, -2.0, -2.7, -0.2])
    high = np.array([2.0, 2.0, 2.0, 2.0, 2.8, 1.7])
    clockwise = wrist_only_target(current, np.deg2rad(90.0), low, high)
    counterclockwise = wrist_only_target(current, np.deg2rad(-90.0), low, high)
    assert np.allclose(clockwise[:4], current[:4])
    assert np.allclose(counterclockwise[:4], current[:4])
    assert clockwise[5] == current[5]
    assert np.isclose(clockwise[4] - current[4], np.deg2rad(90.0))
    assert np.isclose(counterclockwise[4] - current[4], np.deg2rad(-90.0))


def test_wrist_only_target_rejects_out_of_range_roll() -> None:
    current = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    low = np.full(6, -2.2)
    high = np.full(6, 2.2)
    with pytest.raises(ExpertError, match="actuator range"):
        wrist_only_target(current, np.deg2rad(90.0), low, high)


def test_execute_expert_covers_every_atomic_task_id() -> None:
    from tasks.microwave.expert import _EXPERTS

    assert set(_EXPERTS) == set(ATOMIC_TASK_IDS)
    assert set(JOINT_BY_TASK) == set(ATOMIC_TASK_IDS) - {"place_tiramisu_in_drawer"}


def test_execute_expert_rejects_unknown_task(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_task("open_door")

    class FakeSpec:
        task_id = "turn_knob"
        instruction = spec.instruction
        initial_pose = spec.initial_pose

    with pytest.raises(ValueError, match="unsupported microwave task"):
        execute_expert(object(), FakeSpec(), object())  # type: ignore[arg-type]


def test_probe_reports_safety_when_expert_aborts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def abort(*_args: object, **_kwargs: object) -> None:
        raise ExpertError("planned failure")

    monkeypatch.setattr(microwave_probe, "execute_expert", abort)
    result = run_task_probe("open_door")

    assert result["success"] is False
    assert result["execution_checks_passed"] is False
    assert result["safety"]["passed"] is True


def test_safety_audit_rejects_precontact_handle_collision() -> None:
    result = run_task_probe("open_door")
    diagnostics = deepcopy(result["diagnostics"])
    diagnostics["contact_diagnostics"]["door_handle_waypoint"] = {
        "maximum_force_n": 0.1,
        "maximum_penetration_m": 0.0,
        "pairs": {
            "moving_jaw_box2|microwave_door_part_024_collision": {
                "maximum_force_n": 0.1,
                "maximum_penetration_m": 0.0,
            }
        },
    }

    safety = microwave_probe._safety_evaluation("open_door", diagnostics)

    assert safety["passed"] is False
    assert safety["checks"]["approach_stages_contact_free"] is False


class _ContactGuardArm:
    hi = np.full(6, 3.0)
    lo = np.full(6, -3.0)

    def qpos(self) -> np.ndarray:
        return np.zeros(6)

    def roll_for_axis(self, *_args: object, **_kwargs: object) -> tuple[float, float]:
        return 0.0, 1.0


@pytest.mark.parametrize(
    ("expert", "strategy", "message"),
    [
        (
            microwave_expert._knob_expert,
            STRATEGY.knob_left_to_right,
            "knob grasp did not establish bilateral pad contact",
        ),
    ],
)
def test_contact_actions_stop_without_bilateral_pad_contact(
    monkeypatch: pytest.MonkeyPatch,
    expert: object,
    strategy: object,
    message: str,
) -> None:
    monkeypatch.setattr(
        microwave_expert,
        "_align_knob_grasp",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(microwave_expert, "_grip", lambda *_args, **_kwargs: False)

    with pytest.raises(ExpertError, match=message):
        expert(object(), _ContactGuardArm(), object(), strategy)  # type: ignore[operator]


def test_open_door_changes_contact_before_closing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str, str | float | None]] = []

    class FakeEnv:
        angle = 0.0

    env = FakeEnv()
    arm = object()

    def fake_site(_env: object, name: str) -> np.ndarray:
        if name == "microwave_door_upper_left_site":
            return np.array([0.10, 0.00, 0.06])
        return np.zeros(3)

    def fake_goto(
        _arm: object, _recorder: object, stage: str, *_args: object, **_kwargs: object
    ) -> dict[str, float]:
        events.append(
            ("goto", stage, str(_kwargs.get("reference_geom_name", "fixed_jaw_box4")))
        )
        return {"reference_error_m": 0.0}

    def fake_drive(
        _env: FakeEnv,
        _arm: object,
        _recorder: object,
        stage: str,
        *,
        target_rad: float,
        **_kwargs: object,
    ) -> None:
        events.append(("drive", stage, target_rad))
        _env.angle = target_rad

    monkeypatch.setattr(microwave_expert, "_site", fake_site)
    monkeypatch.setattr(microwave_expert, "_goto_reference_geom", fake_goto)
    monkeypatch.setattr(
        microwave_expert,
        "_grip",
        lambda *_args, **_kwargs: pytest.fail("open-door must not clamp the handle"),
    )
    monkeypatch.setattr(
        microwave_expert,
        "_set_grip",
        lambda _arm, _recorder, stage, grip_pct, **_kwargs: events.append(
            ("grip", stage, grip_pct)
        ),
    )
    monkeypatch.setattr(
        microwave_expert,
        "_jog",
        lambda _arm, _recorder, stage, *_args, **_kwargs: events.append(
            ("jog", stage, None)
        ),
    )
    monkeypatch.setattr(microwave_expert, "_drive_door_arc", fake_drive)

    def fake_follow_edge(
        fake_env: FakeEnv,
        _arm: object,
        _recorder: object,
        stage: str,
        *,
        target_rad: float,
        reference_geom_name: str,
        **_kwargs: object,
    ) -> float:
        events.append(("follow", stage, reference_geom_name))
        fake_env.angle = target_rad
        return 0.0

    monkeypatch.setattr(
        microwave_expert,
        "_follow_door_edge_reference",
        fake_follow_edge,
    )
    monkeypatch.setattr(
        microwave_expert,
        "joint_position",
        lambda *_args, **_kwargs: env.angle,
    )

    result = microwave_expert._open_door_expert(
        env,
        arm,
        object(),
        STRATEGY.open_door,  # type: ignore[arg-type]
    )

    hook = next(
        i for i, event in enumerate(events) if event[1] == "door_moving_jaw_hook_pull"
    )
    transfer = next(
        i
        for i, event in enumerate(events)
        if event[1] == "door_handle_transfer_clearance"
    )
    waypoint = next(
        i for i, event in enumerate(events) if event[1] == "door_handle_waypoint"
    )
    lift = next(
        i for i, event in enumerate(events) if event[1] == "door_hook_release_lift"
    )
    close = next(
        i
        for i, event in enumerate(events)
        if event[1] == "door_stage2_close_in_clearance"
    )
    reposition = next(
        i for i, event in enumerate(events) if event[1] == "door_closed_jaw_reposition"
    )
    panel_contact = next(
        i
        for i, event in enumerate(events)
        if event[1] == "door_closed_jaw_panel_contact"
    )
    sweep = next(
        i for i, event in enumerate(events) if event[1] == "door_closed_jaw_panel_sweep"
    )
    assert (
        transfer < waypoint < hook < lift < close < reposition < panel_contact < sweep
    )
    hook_contact = next(
        event for event in events if event[1] == "door_moving_jaw_hook_contact"
    )
    assert hook_contact[2] == STRATEGY.open_door.hook_reference_geom
    assert events[panel_contact][2] == STRATEGY.open_door.sweep_reference_geom
    assert events[close][2] == STRATEGY.open_door.sweep_grip_pct
    assert result["grasped"] is False
    assert result["hooked"] is True


@pytest.mark.parametrize(
    "strategy",
    [STRATEGY.knob_left_to_right, STRATEGY.knob_right_to_left],
)
def test_knob_expert_turns_once_and_never_opens_past_30_percent(
    monkeypatch: pytest.MonkeyPatch,
    strategy: object,
) -> None:
    events: list[tuple[str, str, float | None]] = []

    class FakeArm:
        def step_frames(self, _frames: int) -> None:
            events.append(("settle", "knob_load_settle", None))

    monkeypatch.setattr(
        microwave_expert,
        "_align_knob_grasp",
        lambda *_args, **_kwargs: events.append(("align", "knob", None)) or {},
    )

    def fake_grip(*_args: object, **kwargs: object) -> bool:
        events.append(("grip", "knob_close", float(kwargs["start_pct"])))
        return True

    def fake_turn(
        _arm: object,
        _recorder: object,
        stage: str,
        wrist_delta_rad: float,
        **_kwargs: object,
    ) -> tuple[float, float]:
        events.append(("turn", stage, wrist_delta_rad))
        return wrist_delta_rad, 0.0

    monkeypatch.setattr(microwave_expert, "_grip", fake_grip)
    monkeypatch.setattr(microwave_expert, "_grip_pct_from_ctrl", lambda *_args: 24.0)
    monkeypatch.setattr(microwave_expert, "_turn_knob_wrist_segment", fake_turn)
    monkeypatch.setattr(
        microwave_expert,
        "_centered_knob_release",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        microwave_expert,
        "_set_grip",
        lambda _arm, _recorder, stage, grip_pct, **_kwargs: events.append(
            ("grip", stage, grip_pct)
        ),
    )
    monkeypatch.setattr(
        microwave_expert,
        "_jog",
        lambda _arm, _recorder, stage, *_args, **_kwargs: events.append(
            ("jog", stage, None)
        ),
    )

    result = microwave_expert._knob_expert(
        object(),
        FakeArm(),  # type: ignore[arg-type]
        object(),
        strategy,  # type: ignore[arg-type]
    )

    turns = [event for event in events if event[0] == "turn"]
    grip_pcts = [event[2] for event in events if event[0] == "grip"]
    assert turns == [("turn", "knob_wrist_turn", strategy.wrist_delta_rad)]
    assert max(float(value) for value in grip_pcts if value is not None) <= 30.0
    assert not any("regrasp" in event[1] for event in events)
    assert result["regrasped"] is False
    assert result["commanded_wrist_deltas_rad"] == [strategy.wrist_delta_rad]


def test_knob_feedback_turn_is_monotonic_and_wrist_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEnv:
        lever = np.deg2rad(-90.0)

    class FakeData:
        ctrl = np.zeros(6, dtype=float)

    class FakeArm:
        d = FakeData()
        aids = np.arange(6)
        lo = np.full(6, -np.pi)
        hi = np.full(6, np.pi)
        microwave_tempo_scale = 1.0

        def __init__(self, env: FakeEnv) -> None:
            self.env = env
            self.commands: list[np.ndarray] = []

        def move_ctrl(self, target: np.ndarray, _frames: int) -> None:
            command = np.asarray(target, dtype=float).copy()
            self.commands.append(command)
            self.d.ctrl[:] = command
            self.env.lever = np.deg2rad(-90.0) - command[4]

    env = FakeEnv()
    arm = FakeArm(env)
    monkeypatch.setattr(
        microwave_expert,
        "joint_position",
        lambda *_args: env.lever,
    )

    delta, other_error = microwave_expert._turn_knob_wrist_segment(
        arm,  # type: ignore[arg-type]
        object(),
        "knob_wrist_turn",
        np.deg2rad(-96.0),
        frames=140,
        env=env,
        target_lever_rad=np.deg2rad(-10.0),
    )

    wrist_commands = [command[4] for command in arm.commands]
    assert wrist_commands
    assert all(
        current < previous
        for previous, current in zip(wrist_commands, wrist_commands[1:])
    )
    assert all(command[:4] == pytest.approx(np.zeros(4)) for command in arm.commands)
    assert delta < 0.0
    assert other_error == 0.0


@pytest.mark.parametrize(
    "task_id",
    ["turn_knob_left_to_right", "turn_knob_right_to_left"],
)
def test_knob_probe_enforces_action_norms(task_id: str) -> None:
    result = run_task_probe(task_id)

    assert result["success"] is True
    assert result["execution_checks_passed"] is True
    assert result["safety"]["passed"] is True
    assert result["action_norms"]["passed"] is True
    assert all(result["action_norms"]["checks"].values())
    metrics = result["action_norms"]["metrics"]
    assert metrics["maximum_robot_table_force_n"] == 0.0
    assert metrics["maximum_robot_table_penetration_m"] == 0.0
    assert metrics["maximum_knob_gripper_command_pct"] <= 30.0
    assert metrics["maximum_knob_gripper_measured_pct"] <= 30.0
    assert metrics["load_non_wrist_joint_drift_rad"] <= np.deg2rad(5.0)
    assert result["diagnostics"]["control_frame_count"] <= 750


@pytest.mark.parametrize(
    "task_id",
    ["open_door", "close_door", "pull_drawer", "push_drawer"],
)
def test_door_and_drawer_probes_enforce_vertical_action_norms(task_id: str) -> None:
    result = run_task_probe(task_id)

    assert result["success"] is True
    assert result["execution_checks_passed"] is True
    assert result["safety"]["passed"] is True
    assert result["action_norms"]["passed"] is True
    assert all(result["action_norms"]["checks"].values())
    metrics = result["action_norms"]["metrics"]
    assert metrics["maximum_robot_table_force_n"] == 0.0
    assert metrics["maximum_robot_table_penetration_m"] == 0.0
    assert metrics["maximum_contact_wrist_delta_rad"] <= np.deg2rad(20.0)
    assert metrics["maximum_load_wrist_delta_rad"] < np.deg2rad(45.0)
    maximum_frames = {
        "open_door": 850,
        "close_door": 600,
        "pull_drawer": 800,
        "push_drawer": 900,
    }
    assert result["diagnostics"]["control_frame_count"] <= maximum_frames[task_id]
    if task_id == "open_door":
        assert result["expert"]["sweep_end_angle_rad"] >= np.deg2rad(100.0)
    if task_id in {"pull_drawer", "push_drawer"}:
        stages = [change["stage"] for change in result["diagnostics"]["stage_changes"]]
        assert "return_home" in stages
        assert not any(
            stage.startswith(("drawer_safe_return", "return_home_clearance"))
            for stage in stages
        )


@pytest.mark.parametrize(
    "door_angle_deg",
    [10.0, 30.0, 70.0, 90.0, 110.0, 130.0, 150.0],
)
def test_close_door_policy_generalizes_across_opening_angles(
    door_angle_deg: float,
) -> None:
    config = sample_episode_config("close_door", 0, "baseline")
    config = replace(
        config,
        profile="robustness",
        initial_pose=replace(
            config.initial_pose,
            door_angle_rad=np.deg2rad(door_angle_deg),
        ),
    )
    result = run_task_probe(
        "close_door",
        episode_config=config,
    )

    assert "expert" in result, result.get("error")
    completion = result["expert"]["completion_evaluation"]
    assert completion["target_endpoint_satisfied"] is True
    assert completion["direction_satisfied"] is True
    assert result["action_norms"]["passed"] is True


@pytest.mark.parametrize(
    "drawer_extension_m",
    [0.015, 0.030, 0.060, 0.090, 0.100, 0.110],
)
def test_push_drawer_policy_generalizes_across_extensions(
    drawer_extension_m: float,
) -> None:
    config = sample_episode_config("push_drawer", 0, "baseline")
    config = replace(
        config,
        profile="robustness",
        initial_pose=replace(
            config.initial_pose,
            drawer_extension_m=drawer_extension_m,
        ),
    )
    result = run_task_probe(
        "push_drawer",
        episode_config=config,
    )

    assert "expert" in result, result.get("error")
    completion = result["expert"]["completion_evaluation"]
    assert completion["target_endpoint_satisfied"] is True
    assert completion["direction_satisfied"] is True
    assert result["action_norms"]["passed"] is True


@pytest.mark.parametrize("task_index", [5, 6, 9, 10])
def test_long_horizon_task_executes_all_atoms_in_order(task_index: int) -> None:
    spec = get_task(task_index)
    result = run_task_probe(spec.benchmark_id)

    assert result["success"] is True, result.get("error")
    assert result["execution_checks_passed"] is True
    assert result["task_index"] == task_index
    assert result["steps"] == list(spec.steps)
    assert result["expert"]["completed_steps"] == list(spec.steps)
    assert [phase["task_id"] for phase in result["expert"]["phases"]] == list(
        spec.steps
    )
    assert all(
        phase["completion_evaluation"]["success"] is True
        for phase in result["expert"]["phases"]
    )
    assert result["expert"]["evaluation"]["sequence_valid"] is True
    assert all(result["expert"]["evaluation"]["target_checks"].values())
    assert result["action_norms"]["passed"] is True
    assert all(result["action_norms"]["checks"].values())
    assert all(phase["passed"] is True for phase in result["action_norms"]["phases"])
    stages = [change["stage"] for change in result["diagnostics"]["stage_changes"]]
    last_phase = max(
        stages.index(f"phase_{index}_{task_id}")
        for index, task_id in enumerate(spec.steps)
    )
    assert all(not stage.startswith("return_home") for stage in stages[:last_phase])
    assert "transition_push_drawer_to_close_door" not in stages
    if task_index in {6, 10}:
        assert (
            result["action_norms"]["checks"]["drawer_to_door_transition_contact_free"]
            is True
        )
        assert (
            result["action_norms"]["checks"][
                "drawer_to_door_transition_does_not_move_door"
            ]
            is True
        )
        assert (
            result["action_norms"]["checks"][
                "drawer_to_door_transition_matches_data_posture_envelope"
            ]
            is True
        )
        transition_metrics = result["action_norms"]["metrics"]
        assert transition_metrics[
            "drawer_to_door_transition_maximum_shoulder_pan_rad"
        ] <= np.deg2rad(58.0)
        assert transition_metrics[
            "drawer_to_door_transition_maximum_wrist_flex_rad"
        ] <= np.deg2rad(75.0)
        close = stages.index(f"phase_{spec.steps.index('close_door')}_close_door")
        assert stages[close + 1] == "door_close_transfer_clearance"
        if task_index == 10:
            assert stages[close - 1] == "drawer_to_door_lateral_clearance"
    if task_index == 9:
        open_phase = result["action_norms"]["phases"][1]
        assert open_phase["checks"]["handle_approach_is_contact_free"] is True
        assert open_phase["checks"]["handle_is_pulled_before_panel_sweep"] is True
        assert open_phase["checks"]["handle_approach_does_not_move_door"] is True
    json.dumps(result)


def test_place_tiramisu_expert_keeps_the_load_and_finishes_in_the_drawer() -> None:
    result = run_task_probe("place_tiramisu_in_drawer")

    assert result["success"] is True
    assert result["expert"]["grasped"] is True
    assert result["expert"]["evaluation"]["placement"]["contained"] is True
    assert result["expert"]["release_height_above_handle_top_m"] <= 0.050
    assert result["diagnostics"]["maximum_robot_microwave_force_n"] < 3.0
    assert result["diagnostics"]["maximum_robot_microwave_penetration_m"] < 0.005
    assert result["diagnostics"]["maximum_premature_static_jaw_tiramisu_force_n"] == 0.0
    assert (
        result["diagnostics"]["maximum_premature_static_jaw_tiramisu_penetration_m"]
        == 0.0
    )
    assert result["diagnostics"]["control_frame_count"] <= 750
