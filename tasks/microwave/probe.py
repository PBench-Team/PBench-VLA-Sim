"""S2 expert probes with synchronized three-camera video evidence."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.common.scene_base import TaskCameraRenderer
from tasks.microwave.catalog import get_task
from tasks.microwave.environment import make_env
from tasks.microwave.expert import execute_expert


class ProbeRecorder:
    def __init__(self, model: mujoco.MjModel, output_path: Path | None):
        self.model = model
        self.output_path = output_path
        self.stage = "initial"
        self.control_frames = 0
        self.video_frames = 0
        self.stage_changes: list[dict[str, Any]] = []
        self.maximum_robot_microwave_force_n = 0.0
        self.maximum_robot_microwave_penetration_m = 0.0
        self.maximum_premature_static_jaw_tiramisu_force_n = 0.0
        self.maximum_premature_static_jaw_tiramisu_penetration_m = 0.0
        self.contact_diagnostics: dict[str, dict[str, Any]] = {}
        self.tiramisu_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "tiramisu_collision"
        )
        fixed_jaw_body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
        )
        self.static_jaw_geoms = {
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == fixed_jaw_body
            and model.geom_contype[geom] != 0
        }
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
        self.renderer: TaskCameraRenderer | None = None
        self.writers: dict[str, Any] = {}
        self.video_paths: dict[str, str] = {}
        if output_path is None:
            return
        import imageio

        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.renderer = TaskCameraRenderer(model)
        paths = {
            "preview": output_path,
            "wrist": output_path.with_name(f"{output_path.stem}_wrist.mp4"),
            "left_rear": output_path.with_name(f"{output_path.stem}_left_rear.mp4"),
            "right_rear": output_path.with_name(f"{output_path.stem}_right_rear.mp4"),
        }
        for role, path in paths.items():
            self.writers[role] = imageio.get_writer(
                path, fps=25, codec="libx264", quality=7
            )
            self.video_paths[role] = str(path)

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
            if (
                self.stage
                in {"tiramisu_top_down_pregrasp", "tiramisu_top_down_grasp"}
                and self.tiramisu_geom in pair_ids
                and pair_ids.intersection(self.static_jaw_geoms)
            ):
                mujoco.mj_contactForce(self.model, data, index, force)
                self.maximum_premature_static_jaw_tiramisu_force_n = max(
                    self.maximum_premature_static_jaw_tiramisu_force_n,
                    abs(float(force[0])),
                )
                self.maximum_premature_static_jaw_tiramisu_penetration_m = max(
                    self.maximum_premature_static_jaw_tiramisu_penetration_m,
                    max(0.0, -float(contact.dist)),
                )
            first = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
            ) or ""
            second = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
            ) or ""
            first_microwave = first.startswith("microwave_")
            second_microwave = second.startswith("microwave_")
            if first_microwave == second_microwave:
                continue
            other = second if first_microwave else first
            if other in {"table", "ground"}:
                continue
            mujoco.mj_contactForce(self.model, data, index, force)
            normal_force = abs(float(force[0]))
            penetration = max(0.0, -float(contact.dist))
            self.maximum_robot_microwave_force_n = max(
                self.maximum_robot_microwave_force_n, normal_force
            )
            self.maximum_robot_microwave_penetration_m = max(
                self.maximum_robot_microwave_penetration_m,
                penetration,
            )
            microwave = first if first_microwave else second
            stage = self.contact_diagnostics.setdefault(
                self.stage,
                {"maximum_force_n": 0.0, "maximum_penetration_m": 0.0, "pairs": {}},
            )
            stage["maximum_force_n"] = max(stage["maximum_force_n"], normal_force)
            stage["maximum_penetration_m"] = max(
                stage["maximum_penetration_m"], penetration
            )
            pair = stage["pairs"].setdefault(
                f"{other}|{microwave}",
                {"maximum_force_n": 0.0, "maximum_penetration_m": 0.0},
            )
            pair["maximum_force_n"] = max(pair["maximum_force_n"], normal_force)
            pair["maximum_penetration_m"] = max(
                pair["maximum_penetration_m"], penetration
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
                self.writers[role].append_data(image)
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
            "maximum_premature_static_jaw_tiramisu_force_n": (
                self.maximum_premature_static_jaw_tiramisu_force_n
            ),
            "maximum_premature_static_jaw_tiramisu_penetration_m": (
                self.maximum_premature_static_jaw_tiramisu_penetration_m
            ),
            "contact_diagnostics": self.contact_diagnostics,
            "joint_extrema": self.joint_extrema,
            "stage_terminal_joint_positions": self.stage_terminal_joint_positions,
        }


def run_task_probe(task_id: str, *, output_path: Path | None = None) -> dict[str, Any]:
    spec = get_task(task_id)
    env = make_env(spec.initial_pose)
    recorder = ProbeRecorder(env.model, output_path)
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
    if output_path is not None:
        output_path.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


__all__ = ["ProbeRecorder", "run_task_probe"]
