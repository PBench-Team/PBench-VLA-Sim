"""S2 expert probes with synchronized three-camera video evidence."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.assets.microwave.model import MicrowavePose
from tasks.common.arm import JOINTS
from tasks.common.cadence import BASE_CONTROL_HZ
from tasks.common.scene_base import TaskCameraRenderer
from tasks.microwave.catalog import get_task
from tasks.microwave.config import (
    EpisodeProfile,
    MicrowaveEpisodeConfig,
    sample_episode_config,
)
from tasks.microwave.environment import make_env
from tasks.microwave.expert import (
    DOOR_EXPERT_FINAL_RANGE_RAD,
    execute_expert,
    knob_endpoint_error_limit_rad,
)


DRAWER_TO_DOOR_MAX_SHOULDER_PAN_RAD = np.deg2rad(58.0)
DRAWER_TO_DOOR_MAX_WRIST_FLEX_RAD = np.deg2rad(75.0)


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
        tiramisu_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision"
        )
        self.tiramisu_geom = None if tiramisu_geom < 0 else tiramisu_geom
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
        # Contacts are scanned once per physics substep, so resolve the names once.
        self.geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            for geom in range(model.ngeom)
        ]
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
        self.stage_joint_extrema: dict[str, dict[str, dict[str, float]]] = {}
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
                fps=BASE_CONTROL_HZ,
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

    def observe_substep(self, data: mujoco.MjData) -> None:
        """Audit contacts at the physics rate.

        The door contact pairs settle within a few milliseconds, so a contact can
        both form and resolve inside one 30 Hz control tick. Sampling only at the
        tick boundary leaves stage gates such as ``fixed_jaw_alone_sweeps_panel``
        with no evidence that the sweep ever touched the panel.
        """
        self._observe_contacts(data)

    def _observe_contacts(self, data: mujoco.MjData) -> None:
        force = np.zeros(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            pair_ids = {int(contact.geom1), int(contact.geom2)}
            mujoco.mj_contactForce(self.model, data, index, force)
            normal_force = abs(float(force[0]))
            penetration = max(0.0, -float(contact.dist))
            first = self.geom_names[int(contact.geom1)]
            second = self.geom_names[int(contact.geom2)]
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
                and self.tiramisu_geom is not None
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
        stage_joint_extrema = self.stage_joint_extrema.setdefault(
            self.stage,
            {
                name: {"minimum": float("inf"), "maximum": float("-inf")}
                for name in self.joint_addresses
            },
        )
        for name, value in positions.items():
            self.joint_extrema[name]["minimum"] = min(
                self.joint_extrema[name]["minimum"], value
            )
            self.joint_extrema[name]["maximum"] = max(
                self.joint_extrema[name]["maximum"], value
            )
            stage_joint_extrema[name]["minimum"] = min(
                stage_joint_extrema[name]["minimum"], value
            )
            stage_joint_extrema[name]["maximum"] = max(
                stage_joint_extrema[name]["maximum"], value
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
        if self.renderer is not None:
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
            "stage_joint_extrema": self.stage_joint_extrema,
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
    "open_door": (
        "door_moving_jaw_hook_pull",
        "door_closed_jaw_panel_sweep",
        "door_closed_jaw_panel_feedback",
    ),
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


def _phase_stage_names(
    diagnostics: dict[str, Any], step_index: int, task_id: str
) -> set[str]:
    stages = [change["stage"] for change in diagnostics["stage_changes"]]
    marker = f"phase_{step_index}_{task_id}"
    try:
        start = stages.index(marker) + 1
    except ValueError:
        return set()
    end = next(
        (
            index
            for index in range(start, len(stages))
            if stages[index].startswith("phase_")
        ),
        len(stages),
    )
    return set(stages[start:end])


def _phase_touches_lever(diagnostics: dict[str, Any], phase_stages: set[str]) -> bool:
    return any(
        "microwave_lever" in pair_name
        for stage, stage_diagnostics in diagnostics["contact_diagnostics"].items()
        if stage in phase_stages
        for pair_name in stage_diagnostics["pairs"]
    )


_PHASE_TARGET_JOINT = {
    "open_door": "microwave_right_door_joint",
    "close_door": "microwave_right_door_joint",
    "pull_drawer": "microwave_drawer_joint",
    "push_drawer": "microwave_drawer_joint",
    "turn_knob_left_to_right": "microwave_lever_joint",
    "turn_knob_right_to_left": "microwave_lever_joint",
    "place_tiramisu_in_drawer": None,
}
_JOINT_CONTACT_TOKEN = {
    "microwave_right_door_joint": "microwave_door",
    "microwave_drawer_joint": "microwave_drawer",
    "microwave_lever_joint": "microwave_lever",
}
_NON_TARGET_POSITION_TOLERANCE = {
    "microwave_right_door_joint": float(np.deg2rad(1.0)),
    "microwave_drawer_joint": 0.001,
    "microwave_lever_joint": float(np.deg2rad(1.0)),
}
_CONTACT_FREE_STAGE_PREFIXES = (
    "door_handle_transfer_clearance",
    "door_handle_branch_convergence",
    "door_handle_waypoint",
    "door_close_transfer_clearance",
    "door_close_waypoint",
    "drawer_handle_above",
    "drawer_push_clearance",
    "knob_safe_waypoint",
    "knob_safe_wrist_prealign",
    "knob_pregrasp",
    "knob_axis_align_",
    "knob_grasp",
    "drawer_to_door_lateral_clearance",
)


def _phase_baseline_positions(
    diagnostics: dict[str, Any], marker: str
) -> dict[str, float] | None:
    terminals = diagnostics["stage_terminal_joint_positions"]
    stages = [change["stage"] for change in diagnostics["stage_changes"]]
    try:
        marker_index = stages.index(marker)
    except ValueError:
        return None
    for stage in reversed(stages[:marker_index]):
        if stage in terminals:
            return terminals[stage]
    return terminals.get("initial")


def _maximum_joint_deviation(
    diagnostics: dict[str, Any],
    stages: set[str],
    joint_name: str,
    baseline: float,
) -> float:
    maximum = 0.0
    for stage, extrema_by_joint in diagnostics["stage_joint_extrema"].items():
        if stage not in stages:
            continue
        extrema = extrema_by_joint[joint_name]
        maximum = max(
            maximum,
            abs(float(extrema["minimum"]) - baseline),
            abs(float(extrema["maximum"]) - baseline),
        )
    return maximum


def _stage_contacts_match_geom_prefix(
    diagnostics: dict[str, Any], stage_prefixes: tuple[str, ...], geom_prefix: str
) -> bool:
    for stage, stage_diagnostics in diagnostics["contact_diagnostics"].items():
        if not any(stage.startswith(prefix) for prefix in stage_prefixes):
            continue
        if any(
            not pair_name.split("|", maxsplit=1)[0].startswith(geom_prefix)
            for pair_name in stage_diagnostics["pairs"]
        ):
            return False
    return True


def _safety_evaluation(
    task_id: str,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate zero-tolerance safety gates even when expert execution aborts."""

    spec = get_task(task_id)
    contacts = diagnostics["contact_diagnostics"]
    checks: dict[str, bool] = {
        "robot_table_contact_free": bool(
            diagnostics["maximum_robot_table_force_n"] == 0.0
            and diagnostics["maximum_robot_table_penetration_m"] == 0.0
        ),
        "non_gripper_microwave_contact_free": bool(
            diagnostics["maximum_forbidden_robot_microwave_force_n"] == 0.0
            and diagnostics["maximum_forbidden_robot_microwave_penetration_m"] == 0.0
        ),
        "premature_static_jaw_tiramisu_contact_free": bool(
            diagnostics["maximum_premature_static_jaw_tiramisu_force_n"] == 0.0
            and diagnostics["maximum_premature_static_jaw_tiramisu_penetration_m"]
            == 0.0
        ),
        "approach_stages_contact_free": not any(
            any(stage.startswith(prefix) for prefix in _CONTACT_FREE_STAGE_PREFIXES)
            for stage in contacts
        ),
        "door_hook_uses_only_moving_jaw": _stage_contacts_match_geom_prefix(
            diagnostics,
            ("door_moving_jaw_hook_",),
            "moving_jaw_",
        ),
        "door_panel_uses_only_fixed_jaw": _stage_contacts_match_geom_prefix(
            diagnostics,
            ("door_closed_jaw_panel_",),
            "fixed_jaw_",
        ),
        "drawer_hook_uses_only_moving_jaw": _stage_contacts_match_geom_prefix(
            diagnostics,
            (
                "drawer_moving_jaw_hook_contact",
                "drawer_handle_hook",
                "drawer_hook_pull",
            ),
            "moving_jaw_",
        ),
    }
    metrics: dict[str, Any] = {}
    assigned_stages: set[str] = set()
    ordered_stages = [change["stage"] for change in diagnostics["stage_changes"]]
    for step_index, atom in enumerate(spec.steps):
        marker = f"phase_{step_index}_{atom}"
        phase_stages = _phase_stage_names(diagnostics, step_index, atom)
        if marker not in ordered_stages:
            continue
        assigned_stages.update(phase_stages)
        target_joint = _PHASE_TARGET_JOINT[atom]
        target_token = (
            None if target_joint is None else _JOINT_CONTACT_TOKEN[target_joint]
        )
        target_only_contact = all(
            target_token is not None and target_token in pair_name
            for stage, stage_diagnostics in contacts.items()
            if stage in phase_stages
            for pair_name in stage_diagnostics["pairs"]
        )
        checks[f"phase_{step_index}_{atom}_target_only_contact"] = target_only_contact

        baseline = _phase_baseline_positions(diagnostics, marker)
        if baseline is None:
            continue
        for joint_name, tolerance in _NON_TARGET_POSITION_TOLERANCE.items():
            if joint_name == target_joint:
                continue
            deviation = _maximum_joint_deviation(
                diagnostics,
                phase_stages,
                joint_name,
                float(baseline[joint_name]),
            )
            key = f"phase_{step_index}_{atom}_{joint_name}_deviation"
            metrics[key] = deviation
            passive_drift_waived = bool(
                deviation > tolerance
                and spec.task_index == 10
                and (step_index, atom)
                in {
                    (2, "close_door"),
                    (3, "turn_knob_left_to_right"),
                }
                and joint_name == "microwave_drawer_joint"
                and target_only_contact
            )
            metrics[f"{key}_passive_drift_waived"] = passive_drift_waived
            checks[f"{key}_within_limit"] = bool(
                deviation <= tolerance or passive_drift_waived
            )

        if atom.startswith("turn_knob_"):
            precontact_stages = {
                stage
                for stage in phase_stages
                if stage.startswith(
                    (
                        "knob_safe_waypoint",
                        "knob_safe_wrist_prealign",
                        "knob_pregrasp",
                        "knob_axis_align_",
                        "knob_grasp",
                    )
                )
            }
            precontact_change = _maximum_joint_deviation(
                diagnostics,
                precontact_stages,
                "microwave_lever_joint",
                float(baseline["microwave_lever_joint"]),
            )
            metrics[f"phase_{step_index}_precontact_knob_change_rad"] = (
                precontact_change
            )
            checks[f"phase_{step_index}_precontact_knob_change_within_limit"] = bool(
                precontact_change <= np.deg2rad(1.0)
            )

            load_terminal = diagnostics["stage_terminal_joint_positions"].get(
                "knob_load_settle"
            )
            release_stages: set[str] = set()
            if "knob_load_settle" in ordered_stages:
                load_index = ordered_stages.index("knob_load_settle")
                release_stages = {
                    stage
                    for stage in phase_stages
                    if ordered_stages.index(stage) > load_index
                }
            if release_stages and load_terminal is None:
                post_release_change = float("inf")
            elif load_terminal is None:
                post_release_change = 0.0
            else:
                post_release_change = _maximum_joint_deviation(
                    diagnostics,
                    release_stages,
                    "microwave_lever_joint",
                    float(load_terminal["microwave_lever_joint"]),
                )
            metrics[f"phase_{step_index}_post_release_knob_change_rad"] = (
                post_release_change
            )
            checks[f"phase_{step_index}_post_release_knob_change_within_limit"] = bool(
                post_release_change <= np.deg2rad(5.0)
            )

    checks["contacts_belong_to_declared_phase"] = all(
        stage in assigned_stages for stage in contacts
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
    }


def _action_norm_evaluation(
    task_id: str,
    expert: dict[str, Any],
    diagnostics: dict[str, Any],
    *,
    episode_task_id: str | None = None,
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
    step_index = int(expert.get("step_index", 0))
    phase_stages = _phase_stage_names(diagnostics, step_index, task_id)
    if task_id.startswith("turn_knob_"):
        endpoint_error_limit_rad = knob_endpoint_error_limit_rad(
            episode_task_id or task_id
        )
        knob_endpoint = expert.get("knob_endpoint", {})
        stable_endpoint_error = float(
            knob_endpoint.get("maximum_stable_error_rad", float("inf"))
        )
        stable_endpoint_samples = knob_endpoint.get("stable_samples_rad", ())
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
        precontact_mechanism = mechanism_terminals.get("knob_grasp", {}).get(
            "microwave_lever_joint"
        )
        initial_mechanism = expert.get("initial_lever_angle_rad")
        if precontact_mechanism is None or initial_mechanism is None:
            precontact_change = float("inf")
        else:
            precontact_change = abs(
                float(precontact_mechanism) - float(initial_mechanism)
            )
        turn_mechanism = mechanism_terminals.get("knob_load_settle", {}).get(
            "microwave_lever_joint"
        )
        final_mechanism = mechanism_terminals.get("final_settle", {}).get(
            "microwave_lever_joint"
        )
        requested_endpoint = expert.get("requested_knob_final_angle_rad")
        if final_mechanism is None or requested_endpoint is None:
            final_endpoint_error = float("inf")
        else:
            final_endpoint_error = abs(
                float(final_mechanism) - float(requested_endpoint)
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
            approach_does_not_move_knob=bool(precontact_change <= np.deg2rad(1.0)),
            release_does_not_move_knob=bool(post_release_change <= np.deg2rad(5.0)),
            knob_endpoint_has_stable_samples=bool(len(stable_endpoint_samples) == 3),
            knob_endpoint_error_within_limit=bool(
                stable_endpoint_error <= endpoint_error_limit_rad
            ),
            final_settle_knob_endpoint_error_within_limit=bool(
                final_endpoint_error <= endpoint_error_limit_rad
            ),
        )
        metrics.update(
            maximum_knob_gripper_command_pct=command_max,
            maximum_knob_gripper_measured_pct=measured_max,
            load_non_wrist_joint_drift_rad=non_wrist_drift,
            precontact_knob_change_rad=precontact_change,
            post_release_knob_change_rad=post_release_change,
            knob_endpoint_error_rad=stable_endpoint_error,
            final_settle_knob_endpoint_error_rad=final_endpoint_error,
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
            final_door_angle = float(expert.get("final_door_angle_rad", float("inf")))
            stable_door_angle = (
                diagnostics["stage_terminal_joint_positions"]
                .get("final_settle", {})
                .get("microwave_right_door_joint")
            )
            requested_door_angle = expert.get("requested_final_door_angle_rad")
            if stable_door_angle is None or requested_door_angle is None:
                stable_door_error = float("inf")
            else:
                stable_door_angle = float(stable_door_angle)
                stable_door_error = abs(stable_door_angle - float(requested_door_angle))
            stages = [change["stage"] for change in diagnostics["stage_changes"]]
            try:
                handle_pull_before_panel_sweep = stages.index(
                    "door_moving_jaw_hook_pull_0"
                ) < stages.index("door_closed_jaw_panel_sweep_0")
            except ValueError:
                handle_pull_before_panel_sweep = False
            precontact_stages = {
                "door_handle_transfer_clearance",
                "door_handle_branch_convergence",
                "door_handle_waypoint",
            }
            initial_door_angle = float(
                expert["completion_evaluation"]["initial_position"]
            )
            waypoint_door_angle = (
                diagnostics["stage_terminal_joint_positions"]
                .get("door_handle_waypoint", {})
                .get("microwave_right_door_joint")
            )
            premature_door_motion = (
                float("inf")
                if waypoint_door_angle is None
                else abs(float(waypoint_door_angle) - initial_door_angle)
            )
            checks.update(
                handle_approach_is_contact_free=precontact_stages.isdisjoint(
                    diagnostics["contact_diagnostics"]
                ),
                handle_is_pulled_before_panel_sweep=handle_pull_before_panel_sweep,
                handle_approach_does_not_move_door=bool(
                    premature_door_motion <= np.deg2rad(1.0)
                ),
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
                final_door_angle_in_95_to_125_degree_band=bool(
                    DOOR_EXPERT_FINAL_RANGE_RAD[0]
                    <= final_door_angle
                    <= DOOR_EXPERT_FINAL_RANGE_RAD[1]
                ),
                final_settle_door_angle_in_95_to_125_degree_band=bool(
                    stable_door_angle is not None
                    and DOOR_EXPERT_FINAL_RANGE_RAD[0]
                    <= stable_door_angle
                    <= DOOR_EXPERT_FINAL_RANGE_RAD[1]
                ),
                final_settle_door_target_error_within_limit=bool(
                    stable_door_error <= np.deg2rad(4.0)
                ),
            )
            metrics["handle_approach_door_motion_rad"] = premature_door_motion
            metrics["final_door_angle_rad"] = final_door_angle
            metrics["final_settle_door_angle_rad"] = stable_door_angle
            metrics["final_settle_door_target_error_rad"] = stable_door_error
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
    if not task_id.startswith("turn_knob_"):
        lever_change = float(expert.get("lever_change_rad", float("inf")))
        checks.update(
            lever_contact_free=not _phase_touches_lever(diagnostics, phase_stages),
            lever_state_unchanged=bool(lever_change <= np.deg2rad(1.0)),
        )
        metrics["lever_change_rad"] = lever_change
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}


def _composite_action_norm_evaluation(
    expert: dict[str, Any],
    diagnostics: dict[str, Any],
    *,
    episode_task_id: str,
) -> dict[str, Any]:
    phases = []
    for phase in expert["phases"]:
        evaluation = _action_norm_evaluation(
            phase["task_id"],
            phase,
            diagnostics,
            episode_task_id=episode_task_id,
        )
        phases.append(
            {
                "step_index": phase["step_index"],
                "task_id": phase["task_id"],
                **evaluation,
            }
        )
    stage_names = [change["stage"] for change in diagnostics["stage_changes"]]
    phase_markers = [
        stage_names.index(f"phase_{phase['step_index']}_{phase['task_id']}")
        for phase in phases
    ]
    last_phase_marker = max(phase_markers, default=-1)
    transition_checks = {
        "no_intermediate_home_return": not any(
            stage.startswith("return_home") for stage in stage_names[:last_phase_marker]
        ),
        "no_legacy_drawer_home_transition": (
            "transition_push_drawer_to_close_door" not in stage_names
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
    task_ids = [phase["task_id"] for phase in phases]
    for index, (previous, current) in enumerate(zip(task_ids, task_ids[1:])):
        if (previous, current) != ("push_drawer", "close_door"):
            continue
        close_marker = f"phase_{index + 1}_close_door"
        ordered_stages = (
            "drawer_push_retreat_back",
            close_marker,
            "door_close_transfer_clearance",
            "door_close_waypoint",
            "door_close_contact",
        )
        try:
            transition_ordered = all(
                first < second
                for first, second in zip(
                    (stage_names.index(stage) for stage in ordered_stages),
                    (stage_names.index(stage) for stage in ordered_stages[1:]),
                )
            )
        except ValueError:
            transition_ordered = False
        transition_stages = {
            "drawer_to_door_lateral_clearance",
            "door_close_transfer_clearance",
            "door_close_waypoint",
        }
        transition_contact_free = transition_stages.isdisjoint(
            diagnostics["contact_diagnostics"]
        )
        terminals = diagnostics["stage_terminal_joint_positions"]
        baseline = terminals.get("drawer_push_retreat_back", {}).get(
            "microwave_right_door_joint"
        )
        observed = [
            terminals.get(stage, {}).get("microwave_right_door_joint")
            for stage in transition_stages
            if stage in terminals
        ]
        if baseline is None or not observed:
            transition_door_motion = float("inf")
        else:
            transition_door_motion = max(
                abs(float(value) - float(baseline))
                for value in observed
                if value is not None
            )
        robot_extrema = diagnostics["stage_robot_joint_extrema"]
        posture_extrema = [
            robot_extrema[stage]
            for stage in transition_stages
            if stage in robot_extrema
        ]
        if posture_extrema:
            maximum_shoulder_pan = max(
                extrema["shoulder_pan"]["maximum"] for extrema in posture_extrema
            )
            maximum_wrist_flex = max(
                extrema["wrist_flex"]["maximum"] for extrema in posture_extrema
            )
        else:
            maximum_shoulder_pan = float("inf")
            maximum_wrist_flex = float("inf")
        transition_checks.update(
            drawer_to_door_transition_ordered=transition_ordered,
            drawer_to_door_transition_contact_free=transition_contact_free,
            drawer_to_door_transition_does_not_move_door=bool(
                transition_door_motion <= np.deg2rad(1.0)
            ),
            drawer_to_door_transition_matches_data_posture_envelope=bool(
                maximum_shoulder_pan <= DRAWER_TO_DOOR_MAX_SHOULDER_PAN_RAD
                and maximum_wrist_flex <= DRAWER_TO_DOOR_MAX_WRIST_FLEX_RAD
            ),
        )
        metrics["drawer_to_door_transition_door_motion_rad"] = transition_door_motion
        metrics["drawer_to_door_transition_maximum_shoulder_pan_rad"] = (
            maximum_shoulder_pan
        )
        metrics["drawer_to_door_transition_maximum_wrist_flex_rad"] = maximum_wrist_flex
    checks = {
        f"phase_{phase['step_index']}_{phase['task_id']}": phase["passed"]
        for phase in phases
    }
    checks.update(transition_checks)
    return {
        "passed": bool(phases) and all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "phases": phases,
    }


def run_task_probe(
    task_id: str,
    *,
    output_path: Path | None = None,
    save_individual_views: bool = True,
    initial_pose: MicrowavePose | None = None,
    episode_config: MicrowaveEpisodeConfig | None = None,
    profile: EpisodeProfile = "baseline",
    seed: int = 0,
) -> dict[str, Any]:
    spec = get_task(task_id)
    task_id = spec.task_id
    config = (
        sample_episode_config(task_id, seed, profile)
        if episode_config is None
        else episode_config
    )
    if config.task_id != task_id:
        raise ValueError("episode config task does not match the requested probe")
    if initial_pose is not None:
        config = replace(config, initial_pose=initial_pose)
    env = make_env(episode_config=config)
    recorder = ProbeRecorder(
        env.model,
        output_path,
        save_individual_views=save_individual_views,
    )
    started = perf_counter()
    try:
        expert = execute_expert(env, spec, recorder, config)
        result = {
            "success": expert["evaluation"]["success"],
            "task_id": task_id,
            "task_index": spec.task_index,
            "steps": list(spec.steps),
            "instruction": spec.instruction,
            "episode_config": config.to_dict(),
            "expert": expert,
        }
    except Exception as error:
        result = {
            "success": False,
            "task_id": task_id,
            "task_index": spec.task_index,
            "steps": list(spec.steps),
            "instruction": spec.instruction,
            "episode_config": config.to_dict(),
            "error_stage": recorder.stage,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        result["diagnostics"] = recorder.close()
        result["duration_s"] = perf_counter() - started
        env.close()
    result["safety"] = _safety_evaluation(task_id, result["diagnostics"])
    if "expert" in result:
        if spec.is_long_horizon:
            result["action_norms"] = _composite_action_norm_evaluation(
                result["expert"],
                result["diagnostics"],
                episode_task_id=task_id,
            )
        else:
            result["action_norms"] = _action_norm_evaluation(
                task_id, result["expert"], result["diagnostics"]
            )
        result["execution_checks_passed"] = bool(
            result["success"] is True
            and result["action_norms"]["passed"] is True
            and result["safety"]["passed"] is True
        )
    else:
        result["execution_checks_passed"] = False
    if output_path is not None:
        output_path.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


__all__ = ["ProbeRecorder", "run_task_probe"]
