from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from so101_sim_robot.pbench import runner
from so101_sim_robot.pbench.rules import rule_for


class _Arm:
    def __init__(self) -> None:
        self.current = np.zeros(6)
        self.lo = np.full(6, -2.0)
        self.hi = np.full(6, 2.0)
        self.aids = np.arange(6)

    def qpos(self) -> np.ndarray:
        return self.current.copy()


class _Scene:
    def __init__(self) -> None:
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.001))
        self.data = SimpleNamespace(ctrl=np.zeros(6))
        self.arm = _Arm()
        self.env = self
        self.closed = False
        self.freeze_calls = 0

    def freeze_initial_state(self) -> None:
        self.freeze_calls += 1

    def object_height(self, _target: str) -> float:
        return 0.0

    def bread_ids(self) -> tuple[str, ...]:
        return ("bread_front", "bread_other")

    def object_position(self, _target: str) -> np.ndarray:
        return np.zeros(3)

    def bread_occupied_seats(self, _target: str) -> tuple[str, ...]:
        return ()

    def bread_seat(self, _target: str) -> str | None:
        return None

    def touched(self, target: str) -> tuple[bool, dict]:
        return False, {"target": target}

    def board_state_preserved(self, _target: str) -> dict:
        return {"board_state_preserved": True, "preplaced_pieces": {}}

    def snapshot(self) -> dict:
        return {"marker": self.freeze_calls, "qpos": self.arm.qpos().tolist()}

    def evaluate(self, condition: dict) -> tuple[bool, dict]:
        if condition["kind"] == "state_check":
            return True, {
                "bound_target": "bread_front",
                "selection": "maximum_floor_support_fraction",
                "candidates": {"bread_front": {"floor_support_fraction": 1.0}},
            }
        return True, {"kind": condition["kind"]}

    def close(self) -> None:
        self.closed = True


class _Worker:
    def __init__(self) -> None:
        self.resets: list[str] = []
        outside = np.array([0.10, 0, 0, 0, 0, 0], dtype=float)
        self.actions = np.stack([outside, *([np.zeros(6)] * 25)])

    def request(self, message_type: str, payload: dict) -> dict:
        if message_type == "reset":
            self.resets.append(payload["episode_id"])
            return {"reset": True}
        assert message_type == "infer"
        return {"actions": self.actions.tolist(), "timing": {}}


class _TransientMechanismWorker(_Worker):
    def __init__(self) -> None:
        super().__init__()
        outside = np.array([0.10, 0, 0, 0, 0, 0], dtype=float)
        self.actions = np.stack([*([outside] * 3), *([np.zeros(6)] * 25)])


class _ObservationBuilder:
    def __init__(self, *_args) -> None:
        pass

    def build(self, prompt: str) -> tuple[dict, dict]:
        return {"prompt": prompt}, {"preprocess_ms": 0.0}


class _Video:
    def __init__(self, path: Path, *, fps: int = 25) -> None:
        self.path = path
        self.fps = fps
        self.frames = 0

    def capture(self, _env) -> None:
        self.frames += 1

    def close(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(b"video")


def test_eef_prompt_after_auto_home_starts_from_current_arm(monkeypatch, tmp_path):
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda *_args: scene
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)
    seeds = []

    class Controller:
        def __init__(self, _model, _data, arm):
            self.previous_command = arm.qpos()

        def solve(self, _action):
            seeds.append(self.previous_command.copy())
            return SimpleNamespace(command=np.full(6, 0.2), clipped=False)

        def commit(self, command):
            self.previous_command = command.copy()

    def advance(_model, data, _steps):
        scene.arm.current = data.ctrl.copy()

    def auto_home(_scene, _home, _tolerances, *, control_hz, capture, start_tick=0):
        assert control_hz == 25
        scene.data.ctrl[:] = 0.0
        scene.arm.current[:] = 0.0
        capture()
        return {"success": True, "interpolation_frames": 1, "follow_frames": 0}

    class Worker:
        def request(self, kind, _payload):
            return {"actions": [[0.0] * 7]} if kind == "infer" else {}

    monkeypatch.setattr(runner, "EefActionController", Controller)
    monkeypatch.setattr(runner, "advance_physics", advance)
    monkeypatch.setattr(runner, "auto_home", auto_home)
    result, error = runner.run_trial(
        task_id="1-2", round_id=1, layout={}, trial_hash="eef-reset", worker=Worker(),
        rule={"prompts": [
            {"id": name, "text": name, "gate": [], "nodes": [], "max_duration_s": 0.04}
            for name in ("first", "second")
        ]},
        metadata={
            "action_spec": {"representation": "eef_pose", "dim": 7},
            "chunk_size": 1, "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 1, "action_ema_alpha": 1.0,
            "home_tolerances_rad": [0.04] * 6, "max_duration_s": None,
        },
    )
    assert error is None
    assert len(result["prompts"]) == len(seeds) == 2
    assert all(prompt["return_method"] == "runner" for prompt in result["prompts"])
    np.testing.assert_array_equal(seeds, np.zeros((2, 6)))


@pytest.mark.parametrize("unreachable", [False, True], ids=["reachable", "unreachable"])
def test_eef_trial_executes_bounded_ik_commands(
    monkeypatch, tmp_path: Path, unreachable: bool
) -> None:
    from so101_sim_robot.pbench import scenes

    layout = {"boxes": [], "blocks": []}
    scene = scenes.make_scene("1-2", layout)
    monkeypatch.setattr(scenes, "make_scene", lambda *_args: scene)
    monkeypatch.setattr(
        scene.env,
        "render_cameras",
        lambda: {
            name: np.zeros((32, 32, 3), dtype=np.uint8)
            for name in (
                "wrist_camera",
                "overhead_left_camera",
                "overhead_right_camera",
            )
        },
    )
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)
    solutions = []
    commands = []
    executed = []
    observations = []
    resets = []
    solve = runner.EefActionController.solve
    commit = runner.EefActionController.commit
    advance = runner.advance_physics

    def record_solve(controller, target):
        previous = controller.previous_command.copy()
        result = solve(controller, target)
        if result.held:
            np.testing.assert_array_equal(result.command, previous)
        solutions.append(result)
        return result

    def record_commit(controller, command):
        commands.append(command.copy())
        commit(controller, command)

    def record_advance(model, data, steps):
        if len(executed) < len(commands):
            command = data.ctrl[scene.arm.aids].copy()
            np.testing.assert_array_equal(command, commands[-1])
            executed.append(command)
        advance(model, data, steps)

    monkeypatch.setattr(runner.EefActionController, "solve", record_solve)
    monkeypatch.setattr(runner.EefActionController, "commit", record_commit)
    monkeypatch.setattr(runner, "advance_physics", record_advance)

    class Worker:
        def request(self, message_type, payload):
            if message_type == "reset":
                resets.append(payload["episode_id"])
                return {"reset": True}
            assert message_type == "infer"
            state = np.asarray(payload["states"]["eef_pose"])
            assert state.shape == (7,)
            assert np.isfinite(state).all()
            assert set(payload["images"]) == {"wrist", "left_rear", "right_rear"}
            observations.append(state.copy())
            target = state.copy()
            if unreachable:
                target[:3] = [10.0, 10.0, 10.0]
            return {"actions": target[None, :].tolist(), "timing": {}}

    try:
        result, error = runner.run_trial(
            task_id="1-2",
            round_id=1,
            layout=layout,
            trial_hash="eef-test",
            rule={
                "prompts": [
                    {
                        "id": "hold",
                        "text": "Hold position",
                        "max_duration_s": 0.08,
                        "gate": [],
                        "nodes": [],
                    }
                ]
            },
            worker=Worker(),
            output_dir=tmp_path,
            metadata={
                "observation_spec": {
                    "images": [
                        {
                            "role": role,
                            "target_size": [32, 32],
                            "geometry": "resize",
                            "color_space": "RGB",
                            "encoding": {"format": "png"},
                        }
                        for role in ("wrist", "left_rear", "right_rear")
                    ],
                    "states": ["eef_pose"],
                    "prompt": True,
                },
                "action_spec": {"representation": "eef_pose", "dim": 7},
                "chunk_size": 1,
                "capabilities": {"inference_seed": True},
            },
            control={
                "execute_horizon": 1,
                "record_physics": True,
                "action_ema_alpha": 0.5,
                "inference_seed": 42,
                "home_tolerances_rad": [0.04] * 6,
                "max_duration_s": None,
            },
        )
        assert error is None
        assert result["status"] == "completed"
        assert result["inference_calls"] == len(observations) == len(solutions) == 2
        assert resets == ["1-2_round1_hold"]
        assert result["prompts"][0]["policy_frames"] == 2
        assert len(commands) == len(executed) == 2
        for command in [*commands, scene.data.ctrl[scene.arm.aids]]:
            assert np.isfinite(command).all()
            assert np.all(command >= scene.arm.lo)
            assert np.all(command <= scene.arm.hi)
        assert all(solution.converged != unreachable for solution in solutions)
        assert (tmp_path / result["video_path"]).is_file()
        from so101_sim_robot.simulation.physics_trace import replay_step

        directory = tmp_path / result["physics_trace"]["directory"]
        with np.load(directory / "trace.npz") as trace:
            assert set(trace["phase"]) == {"policy", "auto_home", "settle"}
            assert trace["frame"].tolist() == list(range(1, result["video_frames"]))
            for phase in ("policy", "auto_home", "settle"):
                index = int(np.flatnonzero(trace["phase"] == phase)[0])
                assert replay_step(directory, index)["exact"]
    finally:
        scene.close()


def test_continuous_prompts_use_one_scene_and_skip_after_failed_gate(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    worker = _Worker()
    rule = {
        "prompts": [
            {
                "id": "first",
                "text": "first prompt",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "first_node",
                        "kind": "grasp",
                        "weight": 0.5,
                        "target": "piece",
                        "depends_on": [],
                    }
                ],
            },
            {
                "id": "second",
                "text": "second prompt",
                "max_duration_s": 5.0,
                "gate": [{"kind": "milestone_latched", "node_id": "second_node"}],
                "nodes": [
                    {
                        "id": "second_node",
                        "kind": "place",
                        "weight": 0.5,
                        "depends_on": ["first_node"],
                    }
                ],
            },
        ]
    }
    result, error = runner.run_trial(
        task_id="2-1",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=worker,
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 26,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    assert scene.freeze_calls == 1
    assert scene.closed
    assert worker.resets == ["2-1_round1_first"]
    assert result["score"] == 0.5
    assert result["prompts"][0]["termination"] == "policy_returned_home"
    assert result["prompts"][0]["policy_end_frame"] == 26
    assert result["prompts"][0]["terminal_eval_frame"] == 51
    assert result["prompts"][1]["status"] == "skipped"
    assert result["prompts"][1]["termination"] == "gate_failed"


def test_timeout_uses_runner_home_without_scoring_that_phase(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    auto_calls = []

    def fake_auto_home(
        _scene, _home, _tolerances, *, control_hz, capture, start_tick=0
    ) -> dict:
        assert control_hz == 25
        auto_calls.append(True)
        _scene.arm.current = np.zeros(6)
        capture()
        return {
            "success": True,
            "interpolation_frames": 1,
            "follow_frames": 25,
        }

    monkeypatch.setattr(runner, "auto_home", fake_auto_home)
    rule = {
        "prompts": [
            {
                "id": "only",
                "text": "only prompt",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "node",
                        "kind": "grasp",
                        "weight": 1.0,
                        "target": "piece",
                        "depends_on": [],
                    }
                ],
            }
        ]
    }
    result, error = runner.run_trial(
        task_id="1-1",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=_Worker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 26,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": 0.12,
        },
    )
    assert error is None
    assert auto_calls == [True]
    assert result["score"] == 1.0
    assert result["prompts"][0]["termination"] == "timeout_auto_home"
    assert result["prompts"][0]["return_method"] == "runner"


def test_desk_13_timeout_does_not_award_blue_cube_remain(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)

    def fake_auto_home(
        _scene, _home, _tolerances, *, control_hz, capture, start_tick=0
    ) -> dict:
        assert control_hz == 25
        _scene.arm.current = np.zeros(6)
        capture()
        return {
            "success": True,
            "interpolation_frames": 1,
            "follow_frames": 25,
        }

    monkeypatch.setattr(runner, "auto_home", fake_auto_home)
    result, error = runner.run_trial(
        task_id="1-3",
        round_id=1,
        rule=rule_for("1-3", 1),
        layout={},
        trial_hash="hash",
        worker=_Worker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 26,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": 0.24,
        },
    )
    assert error is None
    remain = next(
        item for item in result["milestones"] if item["id"] == "blue_cube_remains"
    )
    assert result["prompts"][0]["termination"] == "timeout_auto_home"
    assert remain["terminal_satisfied"] is True
    assert remain["awarded"] == 0.0
    assert remain["penalties"] == ["not_policy_home"]
    assert result["score"] == pytest.approx(0.6)


def test_desk_13_policy_home_awards_blue_cube_remain(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    result, error = runner.run_trial(
        task_id="1-3",
        round_id=1,
        rule=rule_for("1-3", 1),
        layout={},
        trial_hash="hash",
        worker=_Worker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 26,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    remain = next(
        item for item in result["milestones"] if item["id"] == "blue_cube_remains"
    )
    assert result["prompts"][0]["termination"] == "policy_returned_home"
    assert remain["awarded"] == pytest.approx(0.4)
    assert remain["penalties"] == []
    assert result["score"] == pytest.approx(1.0)


def test_transient_mechanism_state_is_not_scored_after_policy_returns_home(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()

    def evaluate(condition: dict) -> tuple[bool, dict]:
        success = bool(scene.arm.current[0] > 0.05)
        return success, {"target_reached": success}

    scene.evaluate = evaluate  # type: ignore[method-assign]
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    rule = {
        "prompts": [
            {
                "id": "open",
                "text": "open the door",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "door_open",
                        "kind": "mechanism",
                        "weight": 1.0,
                        "depends_on": [],
                    }
                ],
            }
        ]
    }
    result, error = runner.run_trial(
        task_id="3-2",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=_TransientMechanismWorker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 28,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 28,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    assert result["score"] == 0.0
    assert result["prompts"][0]["termination"] == "policy_returned_home"
    milestone = result["milestones"][0]
    assert milestone["first_frame"] == 1
    assert milestone["terminal_satisfied"] is False
    assert milestone["latched"] is False


def test_runner_home_can_invalidate_terminal_mechanism_score(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()

    def evaluate(condition: dict) -> tuple[bool, dict]:
        success = bool(scene.arm.current[0] > 0.05)
        return success, {"target_reached": success}

    scene.evaluate = evaluate  # type: ignore[method-assign]
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)

    def fake_auto_home(
        _scene, _home, _tolerances, *, control_hz, capture, start_tick=0
    ) -> dict:
        assert control_hz == 25
        _scene.data.ctrl[:] = 0.0
        _scene.arm.current = np.zeros(6)
        capture()
        return {
            "success": True,
            "interpolation_frames": 1,
            "follow_frames": 25,
        }

    monkeypatch.setattr(runner, "auto_home", fake_auto_home)
    rule = {
        "prompts": [
            {
                "id": "open",
                "text": "open the door",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "door_open",
                        "kind": "mechanism",
                        "weight": 1.0,
                        "depends_on": [],
                    }
                ],
            }
        ]
    }
    result, error = runner.run_trial(
        task_id="3-2",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=_TransientMechanismWorker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 28,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 28,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": 0.12,
        },
    )
    assert error is None
    assert result["score"] == 0.0
    prompt = result["prompts"][0]
    assert prompt["termination"] == "timeout_auto_home"
    assert prompt["policy_end_frame"] == 3
    assert prompt["terminal_eval_frame"] == 54
    milestone = result["milestones"][0]
    assert milestone["first_frame"] == 1
    assert milestone["terminal_satisfied"] is False
    assert milestone["latched"] is False


def test_failed_runner_home_blocks_following_prompts() -> None:
    assert (
        runner._home_failure_reason("first", "runner_failed", {"success": True})
        == "home_failed_after_first"
    )
    assert runner._home_failure_reason("first", "policy", {"success": True}) is None


def test_state_gate_binds_runtime_target_for_following_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)

    def advance(_model, data, _steps) -> None:
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    rule = {
        "prompts": [
            {
                "id": "unload",
                "text": "unload",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "unload_done",
                        "kind": "other",
                        "weight": 0.5,
                        "depends_on": [],
                    }
                ],
            },
            {
                "id": "toast",
                "text": "toast",
                "max_duration_s": 5.0,
                "gate": [{"kind": "state_check", "check": "front_container_has_bread"}],
                "bind_target_nodes": ["front_grasp"],
                "nodes": [
                    {
                        "id": "front_grasp",
                        "kind": "grasp",
                        "weight": 0.5,
                        "target": "__bound_front_bread__",
                        "depends_on": [],
                    }
                ],
            },
        ]
    }
    result, error = runner.run_trial(
        task_id="2-2",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=_Worker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 26,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    assert result["score"] == 1.0
    assert result["prompts"][1]["bound_target"]["id"] == "bread_front"
    grasp = next(item for item in result["milestones"] if item["id"] == "front_grasp")
    assert grasp["grasp_baseline_z_m"] == 0.0


class _RampWorker:
    """Return a fixed ramp so command timing is visible across chunk boundaries."""

    def request(self, message_type: str, payload: dict) -> dict:
        if message_type == "reset":
            return {"reset": True}
        assert message_type == "infer"
        actions = [
            [0.1 * (index + 1), 0.0, 0.0, 0.0, 0.0, 0.0] for index in range(26)
        ]
        return {"actions": actions, "timing": {}}


@pytest.mark.parametrize(
    ("horizon", "commands"),
    [(1, [0.1] * 5), (3, [0.1, 0.2, 0.3, 0.1, 0.2]), (8, [0.1, 0.2, 0.3, 0.4, 0.5])],
)
def test_each_action_holds_for_40_ms_across_chunk_boundaries(
    monkeypatch, tmp_path: Path, horizon: int, commands: list[float]
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)
    monkeypatch.setattr(
        runner,
        "auto_home",
        lambda *_args, control_hz, capture, start_tick=0: (capture(), {
            "success": True,
            "interpolation_frames": 1,
            "follow_frames": 25,
        })[1],
    )
    schedule: list[tuple[float, int]] = []

    def advance(_model, data, steps) -> None:
        schedule.append((round(float(data.ctrl[0]), 6), int(steps)))
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    rule = {
        "prompts": [
            {
                "id": "only",
                "text": "only prompt",
                "max_duration_s": 5.0,
                "gate": [],
                "nodes": [
                    {
                        "id": "node",
                        "kind": "grasp",
                        "weight": 1.0,
                        "target": "piece",
                        "depends_on": [],
                    }
                ],
            }
        ]
    }
    result, error = runner.run_trial(
        task_id="2-1",
        round_id=1,
        rule=rule,
        layout={},
        trial_hash="hash",
        worker=_RampWorker(),
        metadata={
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": horizon,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": 0.2,
        },
    )
    assert error is None
    assert schedule[0] == (0.0, runner.INITIAL_SETTLE_PHYSICS_STEPS)
    assert schedule[1:6] == [(command, 40) for command in commands]
    assert result["prompts"][0]["policy_frames"] == 5


def test_50_hz_actions_hold_for_20_ms_and_preserve_duration(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)
    monkeypatch.setattr(
        runner,
        "auto_home",
        lambda *_args, control_hz, capture, start_tick=0: (
            capture(),
            {
                "success": True,
                "interpolation_frames": 1,
                "follow_frames": control_hz,
            },
        )[1],
    )
    schedule: list[int] = []

    def advance(_model, data, steps) -> None:
        schedule.append(int(steps))
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    result, error = runner.run_trial(
        task_id="2-1",
        round_id=1,
        rule={
            "prompts": [
                {
                    "id": "only",
                    "text": "only prompt",
                    "max_duration_s": 0.2,
                    "gate": [],
                    "nodes": [],
                }
            ]
        },
        layout={},
        trial_hash="50hz",
        worker=_RampWorker(),
        metadata={
            "control_hz": 50,
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 8,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    assert result["control_hz"] == 50
    assert result["prompts"][0]["policy_frames"] == 10
    assert schedule[0] == runner.INITIAL_SETTLE_PHYSICS_STEPS
    assert schedule[1:11] == [20] * 10


def test_30_hz_actions_cycle_33_34_33_ms_and_preserve_duration(
    monkeypatch, tmp_path: Path
) -> None:
    scene = _Scene()
    scene_module = ModuleType("so101_sim_robot.pbench.scenes")
    scene_module.make_scene = lambda _task_id, _layout: scene  # type: ignore[attr-defined]
    base_module = ModuleType("tasks.common.scene_base")
    base_module.ROBOT_INITIAL_QPOS_RAD = np.zeros(6)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "so101_sim_robot.pbench.scenes", scene_module)
    monkeypatch.setitem(sys.modules, "tasks.common.scene_base", base_module)
    monkeypatch.setattr(runner, "ObservationBuilder", _ObservationBuilder)
    monkeypatch.setattr(runner, "CompositeVideoWriter", _Video)
    monkeypatch.setattr(
        runner,
        "auto_home",
        lambda *_args, control_hz, capture, start_tick=0: (
            capture(),
            {
                "success": True,
                "interpolation_frames": 1,
                "follow_frames": control_hz,
            },
        )[1],
    )
    schedule: list[int] = []

    def advance(_model, data, steps) -> None:
        schedule.append(int(steps))
        scene.arm.current = np.asarray(data.ctrl, dtype=float).copy()

    monkeypatch.setattr(runner, "advance_physics", advance)
    result, error = runner.run_trial(
        task_id="2-1",
        round_id=1,
        rule={
            "prompts": [
                {
                    "id": "only",
                    "text": "only prompt",
                    "max_duration_s": 0.2,
                    "gate": [],
                    "nodes": [],
                }
            ]
        },
        layout={},
        trial_hash="30hz",
        worker=_RampWorker(),
        metadata={
            "control_hz": 30,
            "action_spec": {"representation": "joint_position", "dim": 6},
            "chunk_size": 26,
            "capabilities": {"inference_seed": False},
        },
        output_dir=tmp_path,
        control={
            "execute_horizon": 8,
            "action_ema_alpha": 1.0,
            "inference_seed": 42,
            "home_tolerances_rad": [0.04] * 6,
            "max_duration_s": None,
        },
    )
    assert error is None
    assert result["control_hz"] == 30
    assert result["prompts"][0]["policy_frames"] == 6
    assert schedule[0] == runner.INITIAL_SETTLE_PHYSICS_STEPS
    assert schedule[1:7] == [33, 34, 33] * 2


def test_saved_interpolation_job_cannot_replay_with_changed_action_semantics(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="action_interpolation is no longer supported"):
        runner.run_trial(
            task_id="2-1",
            round_id=1,
            rule={},
            layout={},
            trial_hash="old-linear-hash",
            worker=None,
            metadata={},
            output_dir=tmp_path,
            control={"action_interpolation": "linear"},
        )
