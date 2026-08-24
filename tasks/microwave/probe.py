"""S2 expert probes with synchronized three-camera video evidence."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.assets.microwave.model import MicrowavePose
from tasks.common.arm import JOINTS
from tasks.common.scene_base import TaskCameraRenderer
from tasks.microwave.catalog import get_task
from tasks.microwave.environment import make_env
from tasks.microwave.expert import execute_expert


class ProbeRecorder:
    def __init__(
        self,
        model: mujoco.MjModel,
        output_path: Path | None,
        *,
        save_individual_views: bool = True,
    ):
        self.model = model
        self.output_path = output_path
        self.stage = "initial"
        self.control_frames = 0
        self.video_frames = 0
        self.stage_changes: list[dict[str, Any]] = []
        self.maximum_robot_microwave_force_n = 0.0
        self.maximum_robot_microwave_penetration_m = 0.0
        self.maximum_robot_table_force_n = 0.0
        self.maximum_robot_table_penetration_m = 0.0
        self.maximum_forbidden_robot_microwave_force_n = 0.0
        self.maximum_forbidden_robot_microwave_penetration_m = 0.0
        self.maximum_premature_static_jaw_tiramisu_force_n = 0.0
        self.maximum_premature_static_jaw_tiramisu_penetration_m = 0.0
        self.contact_diagnostics: dict[str, dict[str, Any]] = {}
        self.robot_table_contact_diagnostics: dict[str, dict[str, Any]] = {}
        self.forbidden_robot_microwave_contact_diagnostics: dict[
            str, dict[str, Any]
        ] = {}
        self.tiramisu_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision"
        )
        fixed_jaw_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        moving_jaw_body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"
        )
        self.allowed_contact_bodies = {fixed_jaw_body, moving_jaw_body}
        self.static_jaw_geoms = {
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == fixed_jaw_body
            and model.geom_contype[geom] != 0
        }
        shoulder = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")
        robot_root = int(model.jnt_bodyid[shoulder])
        self.robot_bodies = {
            body
            for body in range(model.nbody)
            if self._is_descendant(model, body, robot_root)
        }
        self.robot_geoms = {
            geom
            for geom in range(model.ngeom)
            if int(model.geom_bodyid[geom]) in self.robot_bodies
        }
        self.table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        joint_names = (
            "microwave_right_door_joint",
            "microwave_drawer_joint",
            "microwave_lever_joint",
        )
        self.joint_addresses = {
            name: model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ]
            for name in joint_names
        }
        self.joint_extrema = {
            name: {"minimum": float("inf"), "maximum": float("-inf")}
            for name in joint_names
        }
        self.stage_terminal_joint_positions: dict[str, dict[str, float]] = {}
        self.robot_joint_addresses = {
            name: model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ]
            for name in JOINTS
        }
        self.robot_joint_extrema = {
            name: {"minimum": float("inf"), "maximum": float("-inf")} for name in JOINTS
        }
        self.stage_robot_joint_extrema: dict[str, dict[str, dict[str, float]]] = {}
        self.stage_terminal_robot_joint_positions: dict[str, dict[str, float]] = {}
        gripper_actuator = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
        )
        self.gripper_actuator = gripper_actuator
        self.gripper_ctrl_range = np.asarray(
            model.actuator_ctrlrange[gripper_actuator], dtype=float
        ).copy()
        self.stage_gripper_pct_extrema: dict[str, dict[str, dict[str, float]]] = {}
        self.renderer: TaskCameraRenderer | None = None
        self.writers: dict[str, Any] = {}
        self.video_paths: dict[str, str] = {}
        if output_path is None:
            return
        import imageio

        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.renderer = TaskCameraRenderer(model)
        paths = {"preview": output_path}
        if save_individual_views:
            paths.update(
                {
                    role: output_path.with_name(f"{output_path.stem}_{role}.mp4")
                    for role in ("wrist", "left_rear", "right_rear")
                }
            )
        for role, path in paths.items():
            self.writers[role] = imageio.get_writer(
                path,
                fps=25,
                codec="libx264",
                quality=7,
                ffmpeg_params=["-threads", "1"],
            )
            self.video_paths[role] = str(path)

    @staticmethod
    def _is_descendant(model: mujoco.MjModel, body: int, root: int) -> bool:
        cursor = body
        while cursor:
            if cursor == root:
                return True
            cursor = int(model.body_parentid[cursor])
        return False

    def _record_contact(
        self,
        diagnostics: dict[str, dict[str, Any]],
        pair_name: str,
        normal_force: float,
        penetration: float,
    ) -> None:
        stage = diagnostics.setdefault(
            self.stage,
            {"maximum_force_n": 0.0, "maximum_penetration_m": 0.0, "pairs": {}},
        )
        stage["maximum_force_n"] = max(stage["maximum_force_n"], normal_force)
        stage["maximum_penetration_m"] = max(
            stage["maximum_penetration_m"], penetration
        )
        pair = stage["pairs"].setdefault(
            pair_name,
            {"maximum_force_n": 0.0, "maximum_penetration_m": 0.0},
        )
        pair["maximum_force_n"] = max(pair["maximum_force_n"], normal_force)
        pair["maximum_penetration_m"] = max(pair["maximum_penetration_m"], penetration)

    def _gripper_pct(self, value: float) -> float:
        low, high = self.gripper_ctrl_range
        return float(100.0 * (value - low) / (high - low))

    def set_stage(self, stage: str) -> None:
        if stage != self.stage:
            self.stage_changes.append(
                {
                    "stage": stage,
                    "control_frame": self.control_frames,
                    "video_frame": self.video_frames,
                }
            )
        self.stage = stage

    def before_step(self, _data: mujoco.MjData) -> None:
        return

    def _observe_contacts(self, data: mujoco.MjData) -> None:
        force = np.zeros(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            pair_ids = {int(contact.geom1), int(contact.geom2)}
            mujoco.mj_contactForce(self.model, data, index, force)
            normal_force = abs(float(force[0]))
            penetration = max(0.0, -float(contact.dist))
            first = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
                or ""
            )
            second = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
                or ""
            )
            if self.table_geom in pair_ids:
                other_geom = (
                    int(contact.geom2)
                    if int(contact.geom1) == self.table_geom
                    else int(contact.geom1)
                )
                if other_geom in self.robot_geoms:
                    other = second if int(contact.geom1) == self.table_geom else first
                    self.maximum_robot_table_force_n = max(
                        self.maximum_robot_table_force_n, normal_force
                    )
                    self.maximum_robot_table_penetration_m = max(
                        self.maximum_robot_table_penetration_m, penetration
                    )
                    self._record_contact(
                        self.robot_table_contact_diagnostics,
                        f"{other}|table",
                        normal_force,
                        penetration,
                    )
            if (
                self.stage in {"tiramisu_top_down_pregrasp", "tiramisu_top_down_grasp"}
                and self.tiramisu_geom in pair_ids
                and pair_ids.intersection(self.static_jaw_geoms)
            ):
                self.maximum_premature_static_jaw_tiramisu_force_n = max(
                    self.maximum_premature_static_jaw_tiramisu_force_n,
                    normal_force,
                )
                self.maximum_premature_static_jaw_tiramisu_penetration_m = max(
                    self.maximum_premature_static_jaw_tiramisu_penetration_m,
                    penetration,
                )
            first_microwave = first.startswith("microwave_")
            second_microwave = second.startswith("microwave_")
            if first_microwave == second_microwave:
                continue
            other = second if first_microwave else first
            other_geom = int(contact.geom2) if first_microwave else int(contact.geom1)
            if other in {"table", "ground"}:
                continue
            if other_geom not in self.robot_geoms:
                continue
            self.maximum_robot_microwave_force_n = max(
                self.maximum_robot_microwave_force_n, normal_force
            )
            self.maximum_robot_microwave_penetration_m = max(
                self.maximum_robot_microwave_penetration_m,
                penetration,
            )
            microwave = first if first_microwave else second
            self._record_contact(
                self.contact_diagnostics,
                f"{other}|{microwave}",
                normal_force,
                penetration,
            )
            other_body = int(self.model.geom_bodyid[other_geom])
            if other_body not in self.allowed_contact_bodies:
                self.maximum_forbidden_robot_microwave_force_n = max(
                    self.maximum_forbidden_robot_microwave_force_n, normal_force
                )
                self.maximum_forbidden_robot_microwave_penetration_m = max(
                    self.maximum_forbidden_robot_microwave_penetration_m,
                    penetration,
                )
                self._record_contact(
                    self.forbidden_robot_microwave_contact_diagnostics,
                    f"{other}|{microwave}",
                    normal_force,
                    penetration,
                )

    def capture(self, data: mujoco.MjData) -> None:
        self._observe_contacts(data)
        positions = {
            name: float(data.qpos[address])
            for name, address in self.joint_addresses.items()
        }
        self.stage_terminal_joint_positions[self.stage] = positions
        for name, value in positions.items():
            self.joint_extrema[name]["minimum"] = min(
                self.joint_extrema[name]["minimum"], value
            )
            self.joint_extrema[name]["maximum"] = max(
                self.joint_extrema[name]["maximum"], value
            )
        robot_positions = {
            name: float(data.qpos[address])
            for name, address in self.robot_joint_addresses.items()
        }
        self.stage_terminal_robot_joint_positions[self.stage] = robot_positions
        stage_extrema = self.stage_robot_joint_extrema.setdefault(
            self.stage,
            {
                name: {"minimum": float("inf"), "maximum": float("-inf")}
                for name in JOINTS
            },
        )
        for name, value in robot_positions.items():
            self.robot_joint_extrema[name]["minimum"] = min(
                self.robot_joint_extrema[name]["minimum"], value
            )
            self.robot_joint_extrema[name]["maximum"] = max(
                self.robot_joint_extrema[name]["maximum"], value
            )
            stage_extrema[name]["minimum"] = min(stage_extrema[name]["minimum"], value)
            stage_extrema[name]["maximum"] = max(stage_extrema[name]["maximum"], value)
        command_pct = self._gripper_pct(float(data.ctrl[self.gripper_actuator]))
        measured_pct = self._gripper_pct(robot_positions["gripper"])
        gripper_extrema = self.stage_gripper_pct_extrema.setdefault(
            self.stage,
            {
                "command": {"minimum": float("inf"), "maximum": float("-inf")},
                "measured": {"minimum": float("inf"), "maximum": float("-inf")},
            },
        )
        for kind, value in (("command", command_pct), ("measured", measured_pct)):
            gripper_extrema[kind]["minimum"] = min(
                gripper_extrema[kind]["minimum"], value
            )
            gripper_extrema[kind]["maximum"] = max(
                gripper_extrema[kind]["maximum"], value
            )
        if self.renderer is not None and self.control_frames % 2 == 0:
            images = self.renderer.render(data)
            roles = {
                "wrist": images["wrist_camera"],
                "left_rear": images["overhead_left_camera"],
                "right_rear": images["overhead_right_camera"],
            }
            self.writers["preview"].append_data(
                np.hstack([roles["wrist"], roles["left_rear"], roles["right_rear"]])
            )
            for role, image in roles.items():
                writer = self.writers.get(role)
                if writer is not None:
                    writer.append_data(image)
            self.video_frames += 1
        self.control_frames += 1

    def close(self) -> dict[str, Any]:
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        return {
            "video_paths": self.video_paths,
            "video_frame_count": self.video_frames,
            "control_frame_count": self.control_frames,
            "stage_changes": self.stage_changes,
            "maximum_robot_microwave_force_n": self.maximum_robot_microwave_force_n,
            "maximum_robot_microwave_penetration_m": (
                self.maximum_robot_microwave_penetration_m
            ),
            "maximum_robot_table_force_n": self.maximum_robot_table_force_n,
            "maximum_robot_table_penetration_m": (
                self.maximum_robot_table_penetration_m
            ),
            "maximum_forbidden_robot_microwave_force_n": (
                self.maximum_forbidden_robot_microwave_force_n
            ),
            "maximum_forbidden_robot_microwave_penetration_m": (
                self.maximum_forbidden_robot_microwave_penetration_m
            ),
            "maximum_premature_static_jaw_tiramisu_force_n": (
                self.maximum_premature_static_jaw_tiramisu_force_n
            ),
            "maximum_premature_static_jaw_tiramisu_penetration_m": (
                self.maximum_premature_static_jaw_tiramisu_penetration_m
            ),
            "contact_diagnostics": self.contact_diagnostics,
            "robot_table_contact_diagnostics": self.robot_table_contact_diagnostics,
            "forbidden_robot_microwave_contact_diagnostics": (
                self.forbidden_robot_microwave_contact_diagnostics
            ),
            "joint_extrema": self.joint_extrema,
            "stage_terminal_joint_positions": self.stage_terminal_joint_positions,
            "robot_joint_extrema": self.robot_joint_extrema,
            "stage_robot_joint_extrema": self.stage_robot_joint_extrema,
            "stage_terminal_robot_joint_positions": (
                self.stage_terminal_robot_joint_positions
            ),
            "stage_gripper_pct_extrema": self.stage_gripper_pct_extrema,
        }


_CONTACT_STAGE_PREFIXES = {
    "open_door": (
        "door_moving_jaw_hook_contact",
        "door_closed_jaw_panel_contact",
    ),
    "close_door": ("door_close_contact",),
    "pull_drawer": ("drawer_moving_jaw_hook_contact",),
    "push_drawer": ("drawer_front_face_contact",),
}
_LOAD_STAGE_PREFIXES = {
    "open_door": ("door_moving_jaw_hook_pull", "door_closed_jaw_panel_sweep"),
    "close_door": ("door_upper_edge_push_close",),
    "pull_drawer": ("drawer_hook_pull",),
    "push_drawer": ("drawer_front_face_push",),
}


def _stage_roll_delta(
    diagnostics: dict[str, Any], prefixes: tuple[str, ...]
) -> tuple[float, bool]:
    initial = diagnostics["stage_terminal_robot_joint_positions"].get("initial")
    if initial is None:
        return float("inf"), False
    reference = float(initial["wrist_roll"])
    maximum = 0.0
    found = False
    for stage, extrema in diagnostics["stage_robot_joint_extrema"].items():
        if not any(stage.startswith(prefix) for prefix in prefixes):
            continue
        found = True
        roll = extrema["wrist_roll"]
        maximum = max(
            maximum,
            abs(float(roll["minimum"]) - reference),
            abs(float(roll["maximum"]) - reference),
        )
    return maximum, found


def _stages_use_only_contact_geom_prefix(
    diagnostics: dict[str, Any],
    stage_prefixes: tuple[str, ...],
    geom_prefix: str,
) -> bool:
    found = False
    for stage, stage_diagnostics in diagnostics["contact_diagnostics"].items():
        if not any(stage.startswith(prefix) for prefix in stage_prefixes):
            continue
        for pair_name in stage_diagnostics["pairs"]:
            robot_geom = pair_name.split("|", maxsplit=1)[0]
            found = True
            if not robot_geom.startswith(geom_prefix):
                return False
    return found


def _action_norm_evaluation(
    task_id: str,
    expert: dict[str, Any],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    checks = {
        "robot_table_contact_free": bool(
            diagnostics["maximum_robot_table_force_n"] == 0.0
            and diagnostics["maximum_robot_table_penetration_m"] == 0.0
        ),
        "non_gripper_microwave_contact_free": bool(
            diagnostics["maximum_forbidden_robot_microwave_force_n"] == 0.0
            and diagnostics["maximum_forbidden_robot_microwave_penetration_m"] == 0.0
        ),
    }
    metrics: dict[str, Any] = {
        "maximum_robot_table_force_n": diagnostics["maximum_robot_table_force_n"],
        "maximum_robot_table_penetration_m": diagnostics[
            "maximum_robot_table_penetration_m"
        ],
        "maximum_forbidden_robot_microwave_force_n": diagnostics[
            "maximum_forbidden_robot_microwave_force_n"
        ],
        "maximum_forbidden_robot_microwave_penetration_m": diagnostics[
            "maximum_forbidden_robot_microwave_penetration_m"
        ],
    }
    if task_id.startswith("turn_knob_"):
        knob_gripper = [
            extrema
            for stage, extrema in diagnostics["stage_gripper_pct_extrema"].items()
            if stage.startswith("knob_")
        ]
        command_max = max(
            (float(item["command"]["maximum"]) for item in knob_gripper),
            default=float("inf"),
        )
        measured_max = max(
            (float(item["measured"]["maximum"]) for item in knob_gripper),
            default=float("inf"),
        )
        terminals = diagnostics["stage_terminal_robot_joint_positions"]
        load_start = terminals.get("knob_close")
        load_end = terminals.get("knob_wrist_turn")
        if load_start is None or load_end is None:
            non_wrist_drift = float("inf")
        else:
            non_wrist_drift = max(
                abs(float(load_end[name]) - float(load_start[name]))
                for name in JOINTS[:4]
            )
        mechanism_terminals = diagnostics["stage_terminal_joint_positions"]
        turn_mechanism = mechanism_terminals.get("knob_wrist_turn", {}).get(
            "microwave_lever_joint"
        )
        final_mechanism = mechanism_terminals.get("final_settle", {}).get(
            "microwave_lever_joint"
        )
        if turn_mechanism is None or final_mechanism is None:
            post_release_change = float("inf")
        else:
            post_release_change = abs(float(final_mechanism) - float(turn_mechanism))
        stages = [change["stage"] for change in diagnostics["stage_changes"]]
        try:
            prealign_before_pregrasp = stages.index(
                "knob_safe_wrist_prealign"
            ) < stages.index("knob_pregrasp")
        except ValueError:
            prealign_before_pregrasp = False
        precontact_stages = {
            "knob_safe_waypoint",
            "knob_safe_wrist_prealign",
            "knob_pregrasp",
            "knob_grasp",
        }
        checks.update(
            gripper_opening_at_most_30_percent=bool(
                command_max <= 30.0 + 1e-6 and measured_max <= 30.0 + 1e-6
            ),
            load_segment_freezes_joints_1_to_4=bool(
                non_wrist_drift <= np.deg2rad(5.0)
                and expert.get("other_joint_command_error_rad") == 0.0
            ),
            one_declared_wrist_turn=bool(
                len(expert.get("commanded_wrist_deltas_rad", ())) == 1
            ),
            prealigns_before_approach=prealign_before_pregrasp,
            approach_is_contact_free=precontact_stages.isdisjoint(
                diagnostics["contact_diagnostics"]
            ),
            release_does_not_move_knob=bool(post_release_change <= np.deg2rad(5.0)),
        )
        metrics.update(
            maximum_knob_gripper_command_pct=command_max,
            maximum_knob_gripper_measured_pct=measured_max,
            load_non_wrist_joint_drift_rad=non_wrist_drift,
            post_release_knob_change_rad=post_release_change,
        )
    elif task_id in _CONTACT_STAGE_PREFIXES:
        contact_roll, contact_found = _stage_roll_delta(
            diagnostics, _CONTACT_STAGE_PREFIXES[task_id]
        )
        load_roll, load_found = _stage_roll_delta(
            diagnostics, _LOAD_STAGE_PREFIXES[task_id]
        )
        checks.update(
            contact_wrist_near_initial=bool(
                contact_found and contact_roll <= np.deg2rad(20.0)
            ),
            load_wrist_stays_vertical=bool(load_found and load_roll < np.deg2rad(45.0)),
        )
        if task_id == "open_door":
            checks.update(
                moving_jaw_alone_hooks_handle=(
                    _stages_use_only_contact_geom_prefix(
                        diagnostics,
                        ("door_moving_jaw_hook_",),
                        "moving_jaw_",
                    )
                ),
                fixed_jaw_alone_sweeps_panel=(
                    _stages_use_only_contact_geom_prefix(
                        diagnostics,
                        ("door_closed_jaw_panel_",),
                        "fixed_jaw_",
                    )
                ),
            )
        elif task_id == "pull_drawer":
            checks["moving_jaw_alone_hooks_drawer"] = (
                _stages_use_only_contact_geom_prefix(
                    diagnostics,
                    (
                        "drawer_moving_jaw_hook_contact",
                        "drawer_handle_hook",
                        "drawer_hook_pull",
                    ),
                    "moving_jaw_",
                )
            )
        metrics.update(
            maximum_contact_wrist_delta_rad=contact_roll,
            maximum_load_wrist_delta_rad=load_roll,
        )
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}


def run_task_probe(
    task_id: str,
    *,
    output_path: Path | None = None,
    save_individual_views: bool = True,
    initial_pose: MicrowavePose | None = None,
) -> dict[str, Any]:
    spec = get_task(task_id)
    env = make_env(spec.initial_pose if initial_pose is None else initial_pose)
    recorder = ProbeRecorder(
        env.model,
        output_path,
        save_individual_views=save_individual_views,
    )
    started = perf_counter()
    try:
        expert = execute_expert(env, spec, recorder)
        result = {
            "success": expert["evaluation"]["success"],
            "task_id": task_id,
            "instruction": spec.instruction,
            "expert": expert,
        }
    except Exception as error:
        result = {
            "success": False,
            "task_id": task_id,
            "instruction": spec.instruction,
            "error_stage": recorder.stage,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        result["diagnostics"] = recorder.close()
        result["duration_s"] = perf_counter() - started
        env.close()
    if "expert" in result:
        result["action_norms"] = _action_norm_evaluation(
            task_id, result["expert"], result["diagnostics"]
        )
        result["execution_checks_passed"] = bool(
            result["success"] is True and result["action_norms"]["passed"] is True
        )
    else:
        result["execution_checks_passed"] = False
    if output_path is not None:
        output_path.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


__all__ = ["ProbeRecorder", "run_task_probe"]
