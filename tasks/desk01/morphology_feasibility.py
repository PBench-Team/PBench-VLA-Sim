"""Generate and validate controlled SO101 morphology proxies on DESK01.

This is an experiment-only runner.  It deliberately leaves the production
DESK01 APIs and the ``so101-sim-policy-v1`` contract unchanged.  Each stage
temporarily points the DESK01 scene builder at one generated robot XML in the
current process, then restores the authoritative robot path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import mujoco
import numpy as np
import pyarrow.parquet as pq
from imageio_ffmpeg import count_frames_and_secs
from PIL import Image, ImageDraw
from so101_nexus_core import get_so101_menagerie_model_path

from tasks.assets.desk import model as desk_model
from tasks.common.arm import Arm, JOINTS
from tasks.common.eef_pose import EefPoseHelper
from tasks.common.recorder import (
    ACTION_KEY,
    EEF_ACTION_KEY,
    EEF_STATE_KEY,
    STATE_KEY,
    VIDEO_KEYS,
    validate_episode_files,
)
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD
from tasks.desk01.catalog import get_scene
from tasks.desk01.environment import make_env
from tasks.desk01.expert.collection import collect
from tasks.desk01.expert.config import CollectionConfig
from tasks.desk01.layout import instantiate_scene
from tasks.desk01.probe import run_probe
from tasks.desk01.validation import validate_instance_physics

SCHEMA = "so101-morphology-feasibility-v1"
MODEL_SCHEMA = "so101-morphology-variant-v1"
MODELING_MODE = "kinematic_proxy_v1"
ARM_JOINTS = JOINTS[:5]
REFERENCE_SCENE = "D2"
REFERENCE_TASK_INDEX = 0
SMOKE_SEED = 300000
SMOKE_ATTEMPTS = 5
SMOKE_PLANNING_RATE_MINIMUM = 0.80
FULL_ATTEMPTS = 30
DATASET_EPISODES = 3
DATASET_MAX_ATTEMPTS = 30
IK_SAMPLES = 32
IK_SEED = 20260812
IK_RESIDUAL_LIMIT_M = 0.0015
DRIVE_ERROR_LIMIT_RAD = 0.02
DRIVE_FORCE_FRACTION_LIMIT = 0.80
RELIABILITY_PREPARED_MINIMUM = 20
RELIABILITY_SUCCESS_AT_2 = 0.80
SENTINEL_VARIANTS = {"so101_ref", "combo_interp", "combo_extra"}
VARIANT_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class MorphologyVariant:
    """One fixed point in the first SO101 morphology experiment."""

    variant_id: str
    link_scale: float
    wrist_offset_local_x_m: float
    joint_range_scale: float
    role: str

    def __post_init__(self) -> None:
        if not VARIANT_ID_PATTERN.fullmatch(self.variant_id):
            raise ValueError(f"invalid variant_id {self.variant_id!r}")
        values = (
            self.link_scale,
            self.wrist_offset_local_x_m,
            self.joint_range_scale,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("morphology parameters must be finite")
        if self.link_scale <= 0.0 or self.joint_range_scale <= 0.0:
            raise ValueError("scale parameters must be positive")
        if abs(self.wrist_offset_local_x_m) > 0.020:
            raise ValueError("wrist offset exceeds the proxy-v1 safety envelope")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "modeling_mode": MODELING_MODE}


VARIANTS: tuple[MorphologyVariant, ...] = (
    MorphologyVariant("so101_ref", 1.00, 0.000, 1.000, "reference"),
    MorphologyVariant("link_short", 0.90, 0.000, 1.000, "ofat_train"),
    MorphologyVariant("link_long", 1.10, 0.000, 1.000, "ofat_train"),
    MorphologyVariant("wrist_left", 1.00, -0.010, 1.000, "ofat_train"),
    MorphologyVariant("wrist_right", 1.00, 0.010, 1.000, "ofat_train"),
    MorphologyVariant("range_narrow", 1.00, 0.000, 0.850, "ofat_train"),
    MorphologyVariant("range_wide", 1.00, 0.000, 1.150, "ofat_train"),
    MorphologyVariant("combo_interp", 1.03, 0.003, 0.955, "heldout_interp"),
    MorphologyVariant("combo_extra", 1.15, 0.015, 0.800, "heldout_extra"),
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _json_safe(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                _json_safe(payload),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _name_id(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    identifier = mujoco.mj_name2id(model, obj, name)
    if identifier < 0:
        raise ValueError(f"model is missing {obj.name}:{name}")
    return int(identifier)


def _joint_addresses(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_ids = np.array(
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS],
        dtype=int,
    )
    actuator_ids = np.array(
        [_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in JOINTS],
        dtype=int,
    )
    qpos_addresses = model.jnt_qposadr[joint_ids].astype(int)
    return joint_ids, actuator_ids, qpos_addresses


def _source_geometry(source_xml: Path) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(str(source_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    shoulder = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_lift")
    elbow = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex")
    wrist = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex")
    gripper_body = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    tcp = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    camera = _name_id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    joint_ids, actuator_ids, _ = _joint_addresses(model)
    return {
        "upper_arm_length_m": float(
            np.linalg.norm(data.xanchor[elbow] - data.xanchor[shoulder])
        ),
        "forearm_length_m": float(
            np.linalg.norm(data.xanchor[wrist] - data.xanchor[elbow])
        ),
        "gripper_body_pos": model.body_pos[gripper_body].tolist(),
        "tcp_local_pos": model.site_pos[tcp].tolist(),
        "tcp_local_quat": model.site_quat[tcp].tolist(),
        "camera_local_pos": model.cam_pos[camera].tolist(),
        "camera_local_quat": model.cam_quat[camera].tolist(),
        "joint_ranges": {
            name: model.jnt_range[joint].tolist()
            for name, joint in zip(JOINTS, joint_ids, strict=True)
        },
        "actuator_ctrlranges": {
            name: model.actuator_ctrlrange[actuator].tolist()
            for name, actuator in zip(JOINTS, actuator_ids, strict=True)
        },
        "body_mass": model.body_mass.tolist(),
        "body_inertia": model.body_inertia.tolist(),
        "actuator_gainprm": model.actuator_gainprm.tolist(),
        "actuator_biasprm": model.actuator_biasprm.tolist(),
        "actuator_forcerange": model.actuator_forcerange.tolist(),
    }


def _add_spacer(
    body: Any,
    *,
    name: str,
    start: np.ndarray,
    end: np.ndarray,
    radius_m: float,
) -> None:
    if float(np.linalg.norm(end - start)) < 1e-8:
        return
    fromto = np.concatenate((start, end)).tolist()
    body.add_geom(
        name=f"{name}_visual",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius_m, 0.0, 0.0],
        mass=0.0,
        contype=0,
        conaffinity=0,
        group=2,
        rgba=[0.72, 0.74, 0.78, 1.0],
    )
    body.add_geom(
        name=f"{name}_collision",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius_m, 0.0, 0.0],
        mass=0.0,
        contype=1,
        conaffinity=1,
        condim=3,
        group=3,
        friction=[0.6, 0.005, 0.0001],
        rgba=[0.72, 0.74, 0.78, 0.15],
    )


def _patch_spec(
    spec: mujoco.MjSpec,
    variant: MorphologyVariant,
    *,
    source_xml: Path,
) -> None:
    spec.modelname = f"so101_{variant.variant_id}"
    spec.compiler.meshdir = str((source_xml.parent / "assets").resolve())
    # MuJoCo may otherwise fill this from a process-global resource cache, making
    # equivalent serializations differ depending on generation order.
    for mesh in spec.meshes:
        mesh.content_type = "model/stl"

    for body_name, spacer_name, radius_m in (
        ("lower_arm", "morph_upper_arm_spacer", 0.014),
        ("wrist", "morph_forearm_spacer", 0.014),
    ):
        child = spec.body(body_name)
        old_position = np.asarray(child.pos, dtype=float).copy()
        new_position = old_position * variant.link_scale
        child.pos = new_position
        if variant.link_scale > 1.0:
            parent_name = "upper_arm" if body_name == "lower_arm" else "lower_arm"
            _add_spacer(
                spec.body(parent_name),
                name=spacer_name,
                start=old_position,
                end=new_position,
                radius_m=radius_m,
            )

    gripper = spec.body("gripper")
    old_gripper_position = np.asarray(gripper.pos, dtype=float).copy()
    new_gripper_position = old_gripper_position.copy()
    new_gripper_position[0] += variant.wrist_offset_local_x_m
    gripper.pos = new_gripper_position
    if variant.wrist_offset_local_x_m != 0.0:
        _add_spacer(
            spec.body("wrist"),
            name="morph_wrist_offset_spacer",
            start=old_gripper_position,
            end=new_gripper_position,
            radius_m=0.009,
        )

    if variant.joint_range_scale != 1.0:
        for index, name in enumerate(ARM_JOINTS):
            joint = spec.joint(name)
            actuator = spec.actuator(name)
            joint_range = np.asarray(joint.range, dtype=float)
            ctrlrange = np.asarray(actuator.ctrlrange, dtype=float)
            effective = np.array(
                [max(joint_range[0], ctrlrange[0]), min(joint_range[1], ctrlrange[1])]
            )
            home = float(ROBOT_INITIAL_QPOS_RAD[index])
            new_range = home + variant.joint_range_scale * (effective - home)
            if not new_range[0] <= home <= new_range[1]:
                raise ValueError(f"{variant.variant_id}:{name} excludes shared home")
            joint.range = new_range
            actuator.ctrlrange = new_range


def inspect_variant_model(
    model: mujoco.MjModel,
    variant: MorphologyVariant,
    source_geometry: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "bodies": ["base", "upper_arm", "lower_arm", "wrist", "gripper"],
        "joints": list(JOINTS),
        "actuators": list(JOINTS),
        "sites": ["gripperframe"],
        "cameras": ["wrist_cam"],
        "geoms": ["fixed_jaw_box4", "moving_jaw_box2"],
    }
    object_types = {
        "bodies": mujoco.mjtObj.mjOBJ_BODY,
        "joints": mujoco.mjtObj.mjOBJ_JOINT,
        "actuators": mujoco.mjtObj.mjOBJ_ACTUATOR,
        "sites": mujoco.mjtObj.mjOBJ_SITE,
        "cameras": mujoco.mjtObj.mjOBJ_CAMERA,
        "geoms": mujoco.mjtObj.mjOBJ_GEOM,
    }
    ids = {
        group: {
            name: _name_id(model, object_types[group], name) for name in names
        }
        for group, names in required.items()
    }
    joint_ids, actuator_ids, qpos_addresses = _joint_addresses(model)
    data = mujoco.MjData(model)
    data.qpos[qpos_addresses] = ROBOT_INITIAL_QPOS_RAD
    data.ctrl[actuator_ids] = ROBOT_INITIAL_QPOS_RAD
    mujoco.mj_forward(model, data)

    shoulder = ids["joints"]["shoulder_lift"]
    elbow = ids["joints"]["elbow_flex"]
    wrist = ids["joints"]["wrist_flex"]
    upper_length = float(np.linalg.norm(data.xanchor[elbow] - data.xanchor[shoulder]))
    forearm_length = float(np.linalg.norm(data.xanchor[wrist] - data.xanchor[elbow]))
    expected_upper = source_geometry["upper_arm_length_m"] * variant.link_scale
    expected_forearm = source_geometry["forearm_length_m"] * variant.link_scale
    gripper_body = ids["bodies"]["gripper"]
    gripper_delta = (
        model.body_pos[gripper_body]
        - np.asarray(source_geometry["gripper_body_pos"], dtype=float)
    )
    home_in_joint_ranges = bool(
        np.all(ROBOT_INITIAL_QPOS_RAD >= model.jnt_range[joint_ids, 0] - 1e-12)
        and np.all(ROBOT_INITIAL_QPOS_RAD <= model.jnt_range[joint_ids, 1] + 1e-12)
    )
    home_in_ctrlranges = bool(
        np.all(
            ROBOT_INITIAL_QPOS_RAD
            >= model.actuator_ctrlrange[actuator_ids, 0] - 1e-12
        )
        and np.all(
            ROBOT_INITIAL_QPOS_RAD
            <= model.actuator_ctrlrange[actuator_ids, 1] + 1e-12
        )
    )
    positive_inertia = bool(
        np.all(model.body_mass[1:] > 0.0)
        and np.all(model.body_inertia[1:] > 0.0)
    )
    finite = bool(
        np.isfinite(model.body_pos).all()
        and np.isfinite(model.body_mass).all()
        and np.isfinite(model.body_inertia).all()
        and np.isfinite(model.jnt_range).all()
        and np.isfinite(model.actuator_ctrlrange).all()
        and np.isfinite(data.qpos).all()
    )
    tcp = ids["sites"]["gripperframe"]
    camera = ids["cameras"]["wrist_cam"]
    local_transforms_unchanged = bool(
        np.allclose(model.site_pos[tcp], source_geometry["tcp_local_pos"])
        and np.allclose(model.site_quat[tcp], source_geometry["tcp_local_quat"])
        and np.allclose(model.cam_pos[camera], source_geometry["camera_local_pos"])
        and np.allclose(model.cam_quat[camera], source_geometry["camera_local_quat"])
    )
    gripper_range_unchanged = bool(
        np.allclose(
            model.jnt_range[joint_ids[5]], source_geometry["joint_ranges"]["gripper"]
        )
        and np.allclose(
            model.actuator_ctrlrange[actuator_ids[5]],
            source_geometry["actuator_ctrlranges"]["gripper"],
        )
    )
    dynamics_unchanged = bool(
        np.allclose(model.body_mass, source_geometry["body_mass"])
        and np.allclose(model.body_inertia, source_geometry["body_inertia"])
        and np.allclose(model.actuator_gainprm, source_geometry["actuator_gainprm"])
        and np.allclose(model.actuator_biasprm, source_geometry["actuator_biasprm"])
        and np.allclose(
            model.actuator_forcerange,
            source_geometry["actuator_forcerange"],
        )
    )
    expected_spacers = []
    if variant.link_scale > 1.0:
        expected_spacers.extend(
            f"{stem}_{kind}"
            for stem in ("morph_upper_arm_spacer", "morph_forearm_spacer")
            for kind in ("visual", "collision")
        )
    if variant.wrist_offset_local_x_m != 0.0:
        expected_spacers.extend(
            f"morph_wrist_offset_spacer_{kind}"
            for kind in ("visual", "collision")
        )
    spacer_ids = {
        name: _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in expected_spacers
    }
    passed = bool(
        (model.nq, model.nv, model.nu) == (6, 6, 6)
        and home_in_joint_ranges
        and home_in_ctrlranges
        and positive_inertia
        and finite
        and local_transforms_unchanged
        and gripper_range_unchanged
        and dynamics_unchanged
        # MjSpec's canonical XML serializer rounds numeric attributes; the
        # compiled anchor contract is therefore checked to micrometre precision.
        and abs(upper_length - expected_upper) <= 1e-6
        and abs(forearm_length - expected_forearm) <= 1e-6
        and np.allclose(
            gripper_delta,
            [variant.wrist_offset_local_x_m, 0.0, 0.0],
            atol=1e-10,
        )
    )
    return {
        "passed": passed,
        "dimensions": {"nq": model.nq, "nv": model.nv, "nu": model.nu},
        "required_ids": ids,
        "home_in_joint_ranges": home_in_joint_ranges,
        "home_in_ctrlranges": home_in_ctrlranges,
        "positive_mass_and_inertia": positive_inertia,
        "finite": finite,
        "local_tcp_camera_transforms_unchanged": local_transforms_unchanged,
        "gripper_range_unchanged": gripper_range_unchanged,
        "mass_inertia_gains_force_limits_unchanged": dynamics_unchanged,
        "spacer_geom_ids": spacer_ids,
        "upper_arm_length_m": upper_length,
        "forearm_length_m": forearm_length,
        "expected_upper_arm_length_m": expected_upper,
        "expected_forearm_length_m": expected_forearm,
        "wrist_offset_local_m": gripper_delta.tolist(),
        "joint_ranges": {
            name: model.jnt_range[joint].tolist()
            for name, joint in zip(JOINTS, joint_ids, strict=True)
        },
        "actuator_ctrlranges": {
            name: model.actuator_ctrlrange[actuator].tolist()
            for name, actuator in zip(JOINTS, actuator_ids, strict=True)
        },
    }


def generate_variant_model(
    variant: MorphologyVariant,
    output_dir: Path,
    *,
    source_xml: Path | None = None,
) -> dict[str, Any]:
    source_xml = (
        get_so101_menagerie_model_path() if source_xml is None else source_xml
    ).resolve()
    source_geometry = _source_geometry(source_xml)
    spec = mujoco.MjSpec.from_file(str(source_xml))
    _patch_spec(spec, variant, source_xml=source_xml)
    output_dir.mkdir(parents=True, exist_ok=False)
    xml_path = output_dir / "so101.xml"
    xml_path.write_text(spec.to_xml(), encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    inspection = inspect_variant_model(model, variant, source_geometry)
    manifest = {
        "schema": MODEL_SCHEMA,
        "variant": variant.to_dict(),
        "source_robot_xml": str(source_xml),
        "source_robot_xml_sha256": _sha256_path(source_xml),
        "variant_robot_xml_sha256": _sha256_path(xml_path),
        "mujoco_version": mujoco.__version__,
        "source_geometry": source_geometry,
        "compiled_inspection": inspection,
        "physics_fidelity": {
            "publication_ready": False,
            "mass_inertia": "unchanged_from_source",
            "actuator_gains_and_force_limits": "unchanged_from_source",
            "proxy_spacers": "massless_visual_and_collision_capsules",
        },
        "wrist_offset_frame": "wrist_parent_local_x",
    }
    _write_json(output_dir / "variant.json", manifest)
    (output_dir / "sha256.txt").write_text(
        f"{manifest['variant_robot_xml_sha256']}  so101.xml\n",
        encoding="utf-8",
    )
    return manifest


@contextmanager
def use_desk_robot_xml(robot_xml: Path) -> Iterator[None]:
    """Temporarily override DESK01's robot include in this process only."""
    previous = desk_model.ROBOT_XML
    desk_model.ROBOT_XML = robot_xml.resolve()
    try:
        yield
    finally:
        desk_model.ROBOT_XML = previous


def _warning_counts(data: mujoco.MjData) -> list[int]:
    return [
        int(data.warning[index].number)
        for index in range(int(mujoco.mjtWarning.mjNWARNING))
    ]


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    result: set[int] = set()
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                result.add(body)
                break
            cursor = int(model.body_parentid[cursor])
    return result


def _robot_environment_contact_count(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_bodies: set[int],
) -> int:
    return sum(
        (int(model.geom_bodyid[contact.geom1]) in robot_bodies)
        != (int(model.geom_bodyid[contact.geom2]) in robot_bodies)
        for contact in data.contact
    )


def _drive_to_target(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_ids: np.ndarray,
    target: np.ndarray,
    *,
    ramp_seconds: float = 1.5,
    hold_seconds: float = 0.5,
    robot_bodies: set[int] | None = None,
) -> dict[str, Any]:
    start = data.ctrl[actuator_ids].copy()
    ramp_steps = max(1, int(round(ramp_seconds / model.opt.timestep)))
    hold_steps = max(1, int(round(hold_seconds / model.opt.timestep)))
    peak_force = np.zeros(len(actuator_ids), dtype=float)
    peak_qvel = 0.0
    max_contacts = 0
    finite = True
    for step in range(1, ramp_steps + 1):
        fraction = step / ramp_steps
        data.ctrl[actuator_ids] = (1.0 - fraction) * start + fraction * target
        mujoco.mj_step(model, data)
        peak_force = np.maximum(peak_force, np.abs(data.actuator_force[actuator_ids]))
        peak_qvel = max(peak_qvel, float(np.max(np.abs(data.qvel))))
        max_contacts = max(
            max_contacts,
            int(data.ncon)
            if robot_bodies is None
            else _robot_environment_contact_count(model, data, robot_bodies),
        )
        finite = finite and bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    for _ in range(hold_steps):
        mujoco.mj_step(model, data)
        peak_force = np.maximum(peak_force, np.abs(data.actuator_force[actuator_ids]))
        peak_qvel = max(peak_qvel, float(np.max(np.abs(data.qvel))))
        max_contacts = max(
            max_contacts,
            int(data.ncon)
            if robot_bodies is None
            else _robot_environment_contact_count(model, data, robot_bodies),
        )
        finite = finite and bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    return {
        "peak_force": peak_force,
        "peak_qvel_rad_s": peak_qvel,
        "max_contacts": max_contacts,
        "finite": finite,
    }


def run_drive_gate(robot_xml: Path) -> dict[str, Any]:
    scene = get_scene(REFERENCE_SCENE)
    instance = instantiate_scene(
        scene,
        SMOKE_SEED,
        task_index=REFERENCE_TASK_INDEX,
        sampling_mode="fixed_boxes",
    )
    with use_desk_robot_xml(robot_xml):
        env = make_env(scene, instance=instance)
    try:
        model, data = env.model, env.data
        joint_ids, actuator_ids, qpos_addresses = _joint_addresses(model)
        robot_bodies = _robot_body_ids(model)
        home = ROBOT_INITIAL_QPOS_RAD.astype(float)
        settle_max_contacts = 0
        for _ in range(250):
            mujoco.mj_step(model, data)
            settle_max_contacts = max(
                settle_max_contacts,
                _robot_environment_contact_count(model, data, robot_bodies),
            )
        settle_error = float(np.max(np.abs(data.qpos[qpos_addresses] - home)))

        effective_lo = np.maximum(
            model.jnt_range[joint_ids, 0], model.actuator_ctrlrange[actuator_ids, 0]
        )
        effective_hi = np.minimum(
            model.jnt_range[joint_ids, 1], model.actuator_ctrlrange[actuator_ids, 1]
        )
        drive_pose = np.array([0.0, -1.0, 0.0, 0.0, 0.0, home[5]], dtype=float)
        if np.any(drive_pose < effective_lo) or np.any(drive_pose > effective_hi):
            raise ValueError("shared collision-free drive pose is outside variant range")
        tests: list[tuple[str, np.ndarray, float]] = []
        for index, name in enumerate(ARM_JOINTS):
            span = effective_hi[index] - effective_lo[index]
            for direction, label in ((-1.0, "minus"), (1.0, "plus")):
                margin = (
                    drive_pose[index] - effective_lo[index]
                    if direction < 0.0
                    else effective_hi[index] - drive_pose[index]
                )
                if margin < 0.02:
                    continue
                delta = min(0.15, 0.10 * span, 0.50 * margin)
                target = drive_pose.copy()
                target[index] += direction * delta
                tests.append((f"{name}_{label}", target, 1.5))
        target = drive_pose.copy()
        target[5] = effective_hi[5]
        # The source gripper needs a five-second rate-limited full stroke to stay
        # below 80% of its force limit.  The arm-joint timing gate remains two
        # seconds; this explicit exception replaces a misleading quarter stroke.
        tests.append(("gripper_full_open_close", target, 5.0))

        rows: list[dict[str, Any]] = []
        force_denominator = np.maximum(
            np.max(np.abs(model.actuator_forcerange[actuator_ids]), axis=1), 1e-12
        )
        for name, target, ramp_seconds in tests:
            env.reset()
            data.qpos[qpos_addresses] = drive_pose
            data.qvel[:] = 0.0
            data.ctrl[actuator_ids] = drive_pose
            mujoco.mj_forward(model, data)
            pretest_contacts = 0
            for _ in range(250):
                mujoco.mj_step(model, data)
                pretest_contacts = max(
                    pretest_contacts,
                    _robot_environment_contact_count(model, data, robot_bodies),
                )
            outward = _drive_to_target(
                model,
                data,
                actuator_ids,
                target,
                ramp_seconds=ramp_seconds,
                robot_bodies=robot_bodies,
            )
            target_error = float(np.max(np.abs(data.qpos[qpos_addresses] - target)))
            returned = _drive_to_target(
                model,
                data,
                actuator_ids,
                drive_pose,
                ramp_seconds=ramp_seconds,
                robot_bodies=robot_bodies,
            )
            return_error = float(
                np.max(np.abs(data.qpos[qpos_addresses] - drive_pose))
            )
            peak_force = np.maximum(outward["peak_force"], returned["peak_force"])
            peak_force_fraction = float(np.max(peak_force / force_denominator))
            max_contacts = max(
                pretest_contacts,
                outward["max_contacts"],
                returned["max_contacts"],
            )
            warnings = _warning_counts(data)
            passed = bool(
                outward["finite"]
                and returned["finite"]
                and target_error <= DRIVE_ERROR_LIMIT_RAD
                and return_error <= DRIVE_ERROR_LIMIT_RAD
                and peak_force_fraction < DRIVE_FORCE_FRACTION_LIMIT
                and max_contacts == 0
                and not any(warnings)
            )
            rows.append(
                {
                    "name": name,
                    "passed": passed,
                    "target": target.tolist(),
                    "ramp_seconds": ramp_seconds,
                    "hold_seconds": 0.5,
                    "target_error_rad": target_error,
                    "return_to_drive_pose_error_rad": return_error,
                    "peak_force": peak_force.tolist(),
                    "peak_force_fraction": peak_force_fraction,
                    "peak_qvel_rad_s": max(
                        outward["peak_qvel_rad_s"], returned["peak_qvel_rad_s"]
                    ),
                    "max_robot_environment_contacts": max_contacts,
                    "warning_counts": warnings,
                }
            )
        env.reset()
        final_home_contacts = 0
        for _ in range(250):
            mujoco.mj_step(model, data)
            final_home_contacts = max(
                final_home_contacts,
                _robot_environment_contact_count(model, data, robot_bodies),
            )
        final_home_error = float(np.max(np.abs(data.qpos[qpos_addresses] - home)))
        return {
            "passed": bool(
                settle_error <= DRIVE_ERROR_LIMIT_RAD
                and settle_max_contacts == 0
                and final_home_error <= DRIVE_ERROR_LIMIT_RAD
                and final_home_contacts == 0
                and rows
                and all(row["passed"] for row in rows)
            ),
            "environment": "desk01_D2_fixed_boxes",
            "physics_timestep_s": float(model.opt.timestep),
            "shared_reset_home": home.tolist(),
            "collision_free_drive_pose": drive_pose.tolist(),
            "settle_error_rad": settle_error,
            "settle_max_robot_environment_contacts": settle_max_contacts,
            "final_home_error_rad": final_home_error,
            "final_home_max_robot_environment_contacts": final_home_contacts,
            "tests": rows,
            "limits": {
                "arm_ramp_plus_hold_seconds": 2.0,
                "gripper_full_stroke_ramp_plus_hold_seconds": 5.5,
                "tracking_error_rad": DRIVE_ERROR_LIMIT_RAD,
                "force_fraction": DRIVE_FORCE_FRACTION_LIMIT,
            },
        }
    finally:
        env.close()


def run_kinematics_gate(robot_xml: Path) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    data = mujoco.MjData(model)
    arm = Arm(model, data)
    effective_lo = np.maximum(
        model.jnt_range[arm.jids[:5], 0], model.actuator_ctrlrange[arm.aids[:5], 0]
    )
    effective_hi = np.minimum(
        model.jnt_range[arm.jids[:5], 1], model.actuator_ctrlrange[arm.aids[:5], 1]
    )
    normalized = np.random.default_rng(IK_SEED).uniform(0.2, 0.8, size=(IK_SAMPLES, 5))
    samples: list[dict[str, Any]] = []
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    for index, fraction in enumerate(normalized):
        target_q = effective_lo + fraction * (effective_hi - effective_lo)
        data.qpos[arm.qadr[:5]] = target_q
        data.qpos[arm.qadr[5]] = ROBOT_INITIAL_QPOS_RAD[5]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        target_position = data.site_xpos[arm.tcp].copy()
        mujoco.mj_jacSite(
            model,
            data,
            jacobian_position,
            jacobian_rotation,
            arm.tcp,
        )
        singular_values = np.linalg.svd(
            jacobian_position[:, arm.dadr[:5]], compute_uv=False
        )
        condition = (
            float(singular_values[0] / singular_values[-1])
            if singular_values[-1] > 1e-12
            else float("inf")
        )
        solution, residual = arm.solve_ik(
            target_position,
            ROBOT_INITIAL_QPOS_RAD,
            roll=float(target_q[4]),
        )
        within_limits = bool(
            np.all(solution >= effective_lo - 1e-10)
            and np.all(solution <= effective_hi + 1e-10)
        )
        margin = float(np.min(np.minimum(solution - effective_lo, effective_hi - solution)))
        passed = bool(
            math.isfinite(residual)
            and residual <= IK_RESIDUAL_LIMIT_M
            and within_limits
        )
        samples.append(
            {
                "sample_index": index,
                "passed": passed,
                "residual_m": residual,
                "jacobian_condition": condition,
                "joint_limit_margin_rad": margin,
            }
        )
    successes = sum(int(sample["passed"]) for sample in samples)
    success_rate = successes / len(samples)
    finite_conditions = [
        sample["jacobian_condition"]
        for sample in samples
        if math.isfinite(sample["jacobian_condition"])
    ]
    return {
        "passed": success_rate >= 0.95,
        "samples": len(samples),
        "successes": successes,
        "success_rate": success_rate,
        "max_residual_m": max(sample["residual_m"] for sample in samples),
        "minimum_joint_limit_margin_rad": min(
            sample["joint_limit_margin_rad"] for sample in samples
        ),
        "jacobian_condition_p95": (
            float(np.percentile(finite_conditions, 95.0))
            if finite_conditions
            else float("inf")
        ),
        "residual_limit_m": IK_RESIDUAL_LIMIT_M,
        "sample_rows": samples,
    }


def _save_render_evidence(output_dir: Path) -> dict[str, Any]:
    scene = get_scene(REFERENCE_SCENE)
    instance = instantiate_scene(
        scene,
        SMOKE_SEED,
        task_index=REFERENCE_TASK_INDEX,
        sampling_mode="fixed_boxes",
    )
    env = make_env(scene, instance=instance)
    try:
        images = env.render_cameras()
    finally:
        env.close()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: dict[str, str] = {}
    panels: list[tuple[str, Image.Image]] = []
    for key, array in images.items():
        image = Image.fromarray(np.asarray(array, dtype=np.uint8))
        path = output_dir / f"{key}.png"
        image.save(path)
        image_paths[key] = str(path)
        panels.append((key, image))
    panel_width = max(image.width for _, image in panels)
    panel_height = max(image.height for _, image in panels)
    contact_sheet = Image.new(
        "RGB", (panel_width * len(panels), panel_height + 28), color=(245, 245, 245)
    )
    draw = ImageDraw.Draw(contact_sheet)
    for index, (name, image) in enumerate(panels):
        x = index * panel_width
        contact_sheet.paste(image, (x, 28))
        draw.text((x + 8, 7), name, fill=(20, 20, 20))
    contact_sheet_path = output_dir / "contact_sheet.png"
    contact_sheet.save(contact_sheet_path)
    return {
        "passed": bool(
            images
            and all(
                np.asarray(image).shape == (480, 640, 3)
                and np.isfinite(np.asarray(image)).all()
                for image in images.values()
            )
        ),
        "images": image_paths,
        "contact_sheet": str(contact_sheet_path),
        "visual_review_required": True,
        "manual_visual_review": "pending",
    }


def _git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.decode("utf-8", errors="replace")

    try:
        status = run("status", "--porcelain=v1")
        diff = run("diff", "--binary")
        return {
            "path": str(repo),
            "head": run("rev-parse", "HEAD").strip(),
            "status": status.splitlines(),
            "tracked_diff_sha256": _sha256_bytes(diff.encode("utf-8")),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"path": str(repo), "error": repr(exc)}


def _experiment_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "models": output_dir / "models",
        "results": output_dir / "results",
        "logs": output_dir / "logs",
        "renders": output_dir / "renders",
    }


def _require_initialized(output_dir: Path) -> dict[str, Any]:
    experiment_path = output_dir / "experiment.json"
    if not experiment_path.is_file():
        raise FileNotFoundError(f"missing initialized experiment: {experiment_path}")
    experiment = json.loads(experiment_path.read_text())
    if experiment.get("schema") != SCHEMA:
        raise ValueError(f"unsupported experiment schema in {experiment_path}")
    source_xml = Path(experiment["source_robot_xml"])
    if (
        not source_xml.is_file()
        or _sha256_path(source_xml) != experiment["source_robot_xml_sha256"]
        or _tree_sha256(source_xml.parent / "assets")
        != experiment["source_asset_tree_sha256"]
    ):
        raise RuntimeError("authoritative SO101 source XML/assets changed after init")
    return experiment


def _require_model_identity(output_dir: Path, variant: MorphologyVariant) -> dict[str, Any]:
    model_dir = output_dir / "models" / variant.variant_id
    manifest_path = model_dir / "variant.json"
    model_path = model_dir / "so101.xml"
    checksum_path = model_dir / "sha256.txt"
    matching_build_rows = [
        row
        for row in _read_jsonl(output_dir / "results" / "build.jsonl")
        if row.get("variant_id") == variant.variant_id
    ]
    if len(matching_build_rows) != 1 or not matching_build_rows[0].get("passed"):
        raise RuntimeError(
            f"missing unique passed initial build record for {variant.variant_id}"
        )
    trusted_manifest = matching_build_rows[0].get("manifest")
    if not isinstance(trusted_manifest, dict):
        raise RuntimeError(f"initial build manifest is missing for {variant.variant_id}")
    trusted_hash = trusted_manifest.get("variant_robot_xml_sha256")
    if _sha256_path(model_path) != trusted_hash:
        raise RuntimeError(
            f"variant model does not match initial build hash: {model_path}"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest != trusted_manifest:
        raise RuntimeError(f"variant manifest changed after initial build: {manifest_path}")
    expected_checksum = f"{trusted_hash}  so101.xml\n"
    if checksum_path.read_text() != expected_checksum:
        raise RuntimeError(f"variant checksum record changed after init: {checksum_path}")
    return trusted_manifest


def _failure_category(stage: str, payload: dict[str, Any]) -> str:
    if stage in {"build", "render"}:
        return "embodiment_invalid"
    if stage == "scene":
        return "workspace_mismatch"
    if stage in {"kinematics", "smoke_plan"}:
        return "planner_or_ik"
    if (
        stage == "d2_dynamic"
        and "prepared" in payload
        and payload["prepared"] < RELIABILITY_PREPARED_MINIMUM
    ):
        return "workspace_mismatch"
    if stage == "dataset":
        return "dataset_integrity"
    return "controller_or_contact"


def _record_failure(
    output_dir: Path,
    *,
    variant_id: str,
    stage: str,
    reason: str,
    payload: dict[str, Any],
    blocking: bool = True,
) -> None:
    _append_jsonl(
        output_dir / "failures.jsonl",
        {
            "variant_id": variant_id,
            "stage": stage,
            "category": _failure_category(stage, payload),
            "blocking": bool(blocking and variant_id != "combo_extra"),
            "reason": reason,
            "payload": payload,
        },
    )


def init_experiment(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty {output_dir}")
    paths = _experiment_paths(output_dir)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    (output_dir / "failures.jsonl").touch(exist_ok=False)
    _write_json(output_dir / "dataset_paths.json", [])
    source_xml = get_so101_menagerie_model_path().resolve()
    workspace_root = Path(__file__).resolve().parents[3]
    project_root = Path(__file__).resolve().parents[2]
    experiment = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "modeling_mode": MODELING_MODE,
        "source_robot_xml": str(source_xml),
        "source_robot_xml_sha256": _sha256_path(source_xml),
        "source_asset_tree_sha256": _tree_sha256(source_xml.parent / "assets"),
        "variants": [variant.to_dict() for variant in VARIANTS],
        "contracts": {
            "topology": "5R_plus_1_gripper",
            "joint_order": list(JOINTS),
            "action": "6d_absolute_joint_position_radian",
            "eef_action": "base_frame_tcp_pose_fk_of_absolute_joint_target",
            "adaptive_expert": True,
            "frozen_vla_in_scope": False,
        },
        "thresholds": {
            "drive_error_rad": DRIVE_ERROR_LIMIT_RAD,
            "drive_force_fraction": DRIVE_FORCE_FRACTION_LIMIT,
            "ik_residual_m": IK_RESIDUAL_LIMIT_M,
            "smoke_planning_rate": SMOKE_PLANNING_RATE_MINIMUM,
            "d2_prepared_minimum": RELIABILITY_PREPARED_MINIMUM,
            "d2_success_at_2": RELIABILITY_SUCCESS_AT_2,
        },
    }
    _write_json(output_dir / "experiment.json", experiment)
    _write_json(
        output_dir / "source_state.json",
        {
            "mujoco_version": mujoco.__version__,
            "so101_vla_project": _git_state(project_root),
            "so101_nexus_mujoco": _git_state(workspace_root / "so101-nexus-mujoco"),
            "source_files_sha256": {
                path.relative_to(project_root).as_posix(): _sha256_path(path)
                for path in (
                    Path(__file__).resolve(),
                    project_root / "tasks/assets/desk/model.py",
                    project_root / "tasks/common/arm.py",
                    project_root / "tasks/common/eef_pose.py",
                    project_root / "tasks/common/recorder.py",
                    project_root / "tasks/common/scene_base.py",
                    project_root / "tasks/desk01/environment.py",
                    project_root / "tasks/desk01/probe.py",
                    project_root / "tasks/desk01/expert/collection.py",
                    project_root / "tasks/desk01/expert/config.py",
                )
            },
        },
    )
    build_path = paths["results"] / "build.jsonl"
    if build_path.exists():
        raise FileExistsError(build_path)
    for variant in VARIANTS:
        row: dict[str, Any] = {"variant_id": variant.variant_id, "stage": "build"}
        try:
            manifest = generate_variant_model(
                variant,
                paths["models"] / variant.variant_id,
                source_xml=source_xml,
            )
            row.update(
                {
                    "passed": bool(manifest["compiled_inspection"]["passed"]),
                    "model_xml": str(paths["models"] / variant.variant_id / "so101.xml"),
                    "manifest": manifest,
                }
            )
            if not row["passed"]:
                _record_failure(
                    output_dir,
                    variant_id=variant.variant_id,
                    stage="build",
                    reason="compiled model invariants failed",
                    payload=manifest["compiled_inspection"],
                )
        except Exception as exc:
            row.update({"passed": False, "exception": repr(exc)})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="build",
                reason=repr(exc),
                payload={},
            )
        _append_jsonl(build_path, row)
    _write_summary(output_dir)
    return experiment


def smoke_experiment(output_dir: Path) -> list[dict[str, Any]]:
    _require_initialized(output_dir)
    paths = _experiment_paths(output_dir)
    result_path = paths["results"] / "smoke.jsonl"
    if result_path.exists():
        raise FileExistsError(f"smoke stage already exists: {result_path}")
    build_rows = {row["variant_id"]: row for row in _read_jsonl(paths["results"] / "build.jsonl")}
    scene = get_scene(REFERENCE_SCENE)
    instance = instantiate_scene(
        scene,
        SMOKE_SEED,
        task_index=REFERENCE_TASK_INDEX,
        sampling_mode="fixed_boxes",
    )
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        row: dict[str, Any] = {"variant_id": variant.variant_id, "stage": "smoke"}
        build = build_rows.get(variant.variant_id)
        if not build or not build.get("passed"):
            row.update({"passed": False, "skipped": True, "reason": "build_failed"})
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        robot_xml = paths["models"] / variant.variant_id / "so101.xml"
        try:
            _require_model_identity(output_dir, variant)
        except Exception as exc:
            row.update(
                {"passed": False, "reason": "model_identity_failed", "exception": repr(exc)}
            )
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="build",
                reason=repr(exc),
                payload={},
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue

        scene_report = None
        render = None
        try:
            with use_desk_robot_xml(robot_xml):
                scene_report = validate_instance_physics(
                    instance,
                    scene=scene,
                    settle_steps=250,
                ).to_dict()
        except Exception as exc:
            row["scene_exception"] = repr(exc)
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="scene",
                reason=repr(exc),
                payload={},
            )
        try:
            with use_desk_robot_xml(robot_xml):
                render = _save_render_evidence(paths["renders"] / variant.variant_id)
        except Exception as exc:
            row["render_exception"] = repr(exc)
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="render",
                reason=repr(exc),
                payload={},
            )
        row.update({"scene": scene_report, "render": render})
        if scene_report is None or not scene_report["passed"]:
            if scene_report is not None:
                _record_failure(
                    output_dir,
                    variant_id=variant.variant_id,
                    stage="scene",
                    reason="scene gate failed",
                    payload=scene_report,
                )
            row.update({"passed": False, "reason": "scene_failed"})
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        if render is None or not render["passed"]:
            if render is not None:
                _record_failure(
                    output_dir,
                    variant_id=variant.variant_id,
                    stage="render",
                    reason="render gate failed",
                    payload=render,
                )
            row.update({"passed": False, "reason": "render_failed"})
            _append_jsonl(result_path, row)
            rows.append(row)
            continue

        try:
            drive = run_drive_gate(robot_xml)
        except Exception as exc:
            row.update({"passed": False, "drive_exception": repr(exc)})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="drive",
                reason=repr(exc),
                payload={},
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        row["drive"] = drive
        if not drive["passed"]:
            row.update({"passed": False, "reason": "drive_failed"})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="drive",
                reason="drive gate failed",
                payload=drive,
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue

        try:
            kinematics = run_kinematics_gate(robot_xml)
        except Exception as exc:
            row.update({"passed": False, "kinematics_exception": repr(exc)})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="kinematics",
                reason=repr(exc),
                payload={},
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        row["kinematics"] = kinematics
        if not kinematics["passed"]:
            row.update({"passed": False, "reason": "kinematics_failed"})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="kinematics",
                reason="kinematics gate failed",
                payload=kinematics,
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue

        try:
            with use_desk_robot_xml(robot_xml):
                plan_log = paths["logs"] / f"{variant.variant_id}_d2_fixed_plan.jsonl"
                plan = run_probe(
                    scene_id=REFERENCE_SCENE,
                    task_index=REFERENCE_TASK_INDEX,
                    seed=SMOKE_SEED,
                    attempts=SMOKE_ATTEMPTS,
                    sampling_mode="fixed_boxes",
                    plan_only=True,
                    output=plan_log,
                )
        except Exception as exc:
            row.update({"passed": False, "plan_exception": repr(exc)})
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="smoke_plan",
                reason=repr(exc),
                payload={},
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        row["plan"] = plan
        plan_passed = bool(
            plan["prepared"] >= math.ceil(
                SMOKE_ATTEMPTS * SMOKE_PLANNING_RATE_MINIMUM
            )
            and plan["planning_rate"] >= SMOKE_PLANNING_RATE_MINIMUM
        )
        row["passed"] = plan_passed
        row["technical_passed"] = plan_passed
        if not plan_passed:
            row["reason"] = "smoke_plan_failed"
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="smoke_plan",
                reason="smoke plan gate failed",
                payload=plan,
            )
        _append_jsonl(result_path, row)
        rows.append(row)
    _write_summary(output_dir)
    return rows


def approve_visual_review(
    output_dir: Path,
    *,
    reviewer: str,
    notes: str = "",
    rejected_variant_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Record human review for every variant eligible to enter the full stage."""
    _require_initialized(output_dir)
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("--reviewer must be non-empty")
    known_variant_ids = {variant.variant_id for variant in VARIANTS}
    rejected = set(rejected_variant_ids)
    unknown_rejections = rejected - known_variant_ids
    if unknown_rejections:
        raise ValueError(
            f"unknown rejected variants: {sorted(unknown_rejections)}"
        )
    review_path = output_dir / "visual_review.json"
    if review_path.exists():
        raise FileExistsError(f"visual review already exists: {review_path}")
    smoke_rows = {
        row["variant_id"]: row
        for row in _read_jsonl(output_dir / "results" / "smoke.jsonl")
    }
    if len(smoke_rows) != len(VARIANTS):
        raise RuntimeError("visual approval requires a complete smoke stage")
    evidence = []
    for variant in VARIANTS:
        smoke = smoke_rows[variant.variant_id]
        if not smoke.get("passed"):
            evidence.append(
                {
                    "variant_id": variant.variant_id,
                    "approved": False,
                    "status": "not_applicable_smoke_failed",
                }
            )
            continue
        manifest = _require_model_identity(output_dir, variant)
        render = smoke.get("render")
        if not render or not render.get("passed"):
            raise RuntimeError(f"missing render evidence for {variant.variant_id}")
        relative_path = Path("renders") / variant.variant_id / "contact_sheet.png"
        contact_sheet = output_dir / relative_path
        if not contact_sheet.is_file():
            raise FileNotFoundError(contact_sheet)
        approved = variant.variant_id not in rejected
        evidence.append(
            {
                "variant_id": variant.variant_id,
                "contact_sheet": relative_path.as_posix(),
                "sha256": _sha256_path(contact_sheet),
                "variant_robot_xml_sha256": manifest["variant_robot_xml_sha256"],
                "approved": approved,
                "status": (
                    "approved_by_reviewer" if approved else "rejected_by_reviewer"
                ),
            }
        )
    if not any(item["approved"] for item in evidence):
        raise RuntimeError("no smoke-passing variant is eligible for visual approval")
    review = {
        "schema": SCHEMA,
        "approved": True,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer,
        "notes": notes,
        "rejected_variant_ids": sorted(rejected),
        "criteria": [
            "no_visible_link_break",
            "no_severe_geometry_intersection",
            "all_three_camera_views_in_frame",
        ],
        "evidence": evidence,
    }
    _write_json(review_path, review)
    _write_summary(output_dir)
    return review


def _require_visual_review(output_dir: Path) -> dict[str, Any]:
    review_path = output_dir / "visual_review.json"
    if not review_path.is_file():
        raise RuntimeError(
            "full stage requires explicit visual approval via approve-visuals"
        )
    review = json.loads(review_path.read_text())
    if review.get("schema") != SCHEMA or review.get("approved") is not True:
        raise RuntimeError(f"visual review is not approved: {review_path}")
    evidence = review.get("evidence", [])
    if len(evidence) != len(VARIANTS):
        raise RuntimeError("visual review evidence is incomplete")
    evidence_ids = [item.get("variant_id") for item in evidence]
    expected_ids = {variant.variant_id for variant in VARIANTS}
    if len(set(evidence_ids)) != len(VARIANTS) or set(evidence_ids) != expected_ids:
        raise RuntimeError("visual review evidence has duplicate or unknown variants")
    smoke_rows = {
        row["variant_id"]: row
        for row in _read_jsonl(output_dir / "results" / "smoke.jsonl")
    }
    smoke_passed = {
        variant_id for variant_id, row in smoke_rows.items() if row.get("passed")
    }
    actual_approved = {
        item["variant_id"] for item in evidence if item.get("approved") is True
    }
    if not actual_approved or not actual_approved <= smoke_passed:
        raise RuntimeError("visual approvals are inconsistent with smoke results")
    for item in evidence:
        smoke_passed_for_variant = item["variant_id"] in smoke_passed
        if smoke_passed_for_variant and not isinstance(item.get("approved"), bool):
            raise RuntimeError("smoke-passing variant lacks a visual decision")
        if not smoke_passed_for_variant and item.get("approved") is not False:
            raise RuntimeError("smoke-failed variant cannot be visually approved")
    return review


def _require_variant_visual_evidence(
    output_dir: Path,
    variant: MorphologyVariant,
    review: dict[str, Any],
) -> dict[str, Any]:
    item = next(
        evidence
        for evidence in review["evidence"]
        if evidence["variant_id"] == variant.variant_id
    )
    if item.get("approved") is not True:
        raise RuntimeError(f"variant is not visually approved: {variant.variant_id}")
    contact_sheet = output_dir / item["contact_sheet"]
    if not contact_sheet.is_file() or _sha256_path(contact_sheet) != item["sha256"]:
        raise RuntimeError(f"visual evidence changed after approval: {contact_sheet}")
    manifest = _require_model_identity(output_dir, variant)
    if item.get("variant_robot_xml_sha256") != manifest["variant_robot_xml_sha256"]:
        raise RuntimeError("visual approval is bound to a different variant model")
    return manifest


def _wrap_angle_difference(values: np.ndarray) -> np.ndarray:
    return (values + np.pi) % (2.0 * np.pi) - np.pi


def audit_dataset(dataset_dir: Path, robot_xml: Path) -> dict[str, Any]:
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    episodes = {
        int(row["episode_index"]): row
        for row in _read_jsonl(dataset_dir / "meta" / "episodes.jsonl")
    }
    checksums = {
        int(row["episode_index"]): row["sha256"]
        for row in _read_jsonl(dataset_dir / "meta" / "video_checksums.jsonl")
    }
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    data = mujoco.MjData(model)
    arm = Arm(model, data)
    helper = EefPoseHelper(model, arm)
    effective_lo = np.maximum(
        model.jnt_range[arm.jids, 0], model.actuator_ctrlrange[arm.aids, 0]
    )
    effective_hi = np.minimum(
        model.jnt_range[arm.jids, 1], model.actuator_ctrlrange[arm.aids, 1]
    )
    rows: list[dict[str, Any]] = []
    for episode_index, episode in sorted(episodes.items()):
        name = f"episode_{episode_index:06d}"
        parquet_path = dataset_dir / "data" / "chunk-000" / f"{name}.parquet"
        table = pq.read_table(
            parquet_path,
            columns=[STATE_KEY, ACTION_KEY, EEF_STATE_KEY, EEF_ACTION_KEY],
        )
        state = np.asarray(table[STATE_KEY].to_pylist(), dtype=float)
        action = np.asarray(table[ACTION_KEY].to_pylist(), dtype=float)
        eef_state = np.asarray(table[EEF_STATE_KEY].to_pylist(), dtype=float)
        eef_action = np.asarray(table[EEF_ACTION_KEY].to_pylist(), dtype=float)
        finite = bool(
            np.isfinite(state).all()
            and np.isfinite(action).all()
            and np.isfinite(eef_state).all()
            and np.isfinite(eef_action).all()
        )
        actions_in_range = bool(
            np.all(action >= effective_lo - 1e-5)
            and np.all(action <= effective_hi + 1e-5)
        )
        maximum_eef_error = 0.0
        for observed_joints, commanded_joints, observed_eef, commanded_eef in zip(
            state,
            action,
            eef_state,
            eef_action,
            strict=True,
        ):
            expected_state = helper.pose_from_joints(data, observed_joints)
            expected_action = helper.pose_from_joints(data, commanded_joints)
            state_error = np.concatenate(
                (
                    expected_state[:3] - observed_eef[:3],
                    _wrap_angle_difference(expected_state[3:6] - observed_eef[3:6]),
                    expected_state[6:] - observed_eef[6:],
                )
            )
            action_error = np.concatenate(
                (
                    expected_action[:3] - commanded_eef[:3],
                    _wrap_angle_difference(expected_action[3:6] - commanded_eef[3:6]),
                    expected_action[6:] - commanded_eef[6:],
                )
            )
            maximum_eef_error = max(
                maximum_eef_error,
                float(np.max(np.abs(state_error))),
                float(np.max(np.abs(action_error))),
            )
        files = validate_episode_files(
            dataset_dir,
            episode_index,
            int(episode["length"]),
            checksums[episode_index],
        )
        preview_path = (
            dataset_dir / "videos" / "chunk-000" / "preview" / f"{name}.mp4"
        )
        preview_frames, _ = count_frames_and_secs(str(preview_path))
        preview_hash = _sha256_path(preview_path)
        preview_passed = bool(
            int(preview_frames) == int(episode["length"])
            and preview_hash == checksums[episode_index].get("preview")
        )
        passed = bool(
            finite
            and actions_in_range
            and maximum_eef_error <= 1e-4
            and preview_passed
            and all(files["video_frames"][key] == int(episode["length"]) for key in VIDEO_KEYS)
        )
        rows.append(
            {
                "episode_index": episode_index,
                "passed": passed,
                "frames": int(episode["length"]),
                "finite": finite,
                "actions_in_range": actions_in_range,
                "maximum_eef_fk_error": maximum_eef_error,
                "file_validation": files,
                "preview_validation": {
                    "passed": preview_passed,
                    "frames": int(preview_frames),
                    "sha256": preview_hash,
                },
            }
        )
    return {
        "passed": bool(
            int(info["total_episodes"]) == DATASET_EPISODES
            and len(rows) == DATASET_EPISODES
            and all(row["passed"] for row in rows)
        ),
        "total_episodes": int(info["total_episodes"]),
        "episodes": rows,
    }


def _dataset_embodiment_metadata(
    variant: MorphologyVariant,
    model_manifest: dict[str, Any],
    *,
    dataset_proof_status: str,
) -> dict[str, Any]:
    return {
        "schema": MODEL_SCHEMA,
        "embodiment_id": variant.variant_id,
        "variant": variant.to_dict(),
        "source_robot_xml_sha256": model_manifest["source_robot_xml_sha256"],
        "variant_robot_xml_sha256": model_manifest["variant_robot_xml_sha256"],
        "compiled_inspection": model_manifest["compiled_inspection"],
        "action_semantics": "6d_absolute_joint_position_target_radian",
        "eef_action_semantics": (
            "base_frame_tcp_pose_fk_of_absolute_joint_position_target; "
            "not_an_independently_executed_cartesian_command"
        ),
        "physics_fidelity": model_manifest["physics_fidelity"],
        "dataset_proof_status": dataset_proof_status,
    }


def full_experiment(output_dir: Path, dataset_root: Path) -> list[dict[str, Any]]:
    _require_initialized(output_dir)
    visual_review = _require_visual_review(output_dir)
    paths = _experiment_paths(output_dir)
    result_path = paths["results"] / "full.jsonl"
    if result_path.exists():
        raise FileExistsError(f"full stage already exists: {result_path}")
    smoke_rows = {
        row["variant_id"]: row for row in _read_jsonl(paths["results"] / "smoke.jsonl")
    }
    if len(smoke_rows) != len(VARIANTS):
        raise RuntimeError("full stage requires a complete smoke stage")
    dataset_root.mkdir(parents=True, exist_ok=True)
    timestamp = output_dir.name.split("_", 1)[0]
    rows: list[dict[str, Any]] = []
    dataset_paths: list[dict[str, Any]] = []
    for variant in VARIANTS:
        row: dict[str, Any] = {"variant_id": variant.variant_id, "stage": "full"}
        if not smoke_rows[variant.variant_id].get("passed"):
            row.update({"passed": False, "skipped": True, "reason": "smoke_failed"})
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        review_item = next(
            item
            for item in visual_review["evidence"]
            if item["variant_id"] == variant.variant_id
        )
        if review_item.get("approved") is not True:
            row.update(
                {
                    "passed": False,
                    "skipped": True,
                    "reason": "visual_review_rejected",
                }
            )
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="render",
                reason="visual review rejected",
                payload=review_item,
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        robot_xml = paths["models"] / variant.variant_id / "so101.xml"
        try:
            approved_manifest = _require_variant_visual_evidence(
                output_dir, variant, visual_review
            )
        except Exception as exc:
            row.update(
                {
                    "passed": False,
                    "skipped": True,
                    "reason": "visual_or_model_identity_failed",
                    "exception": repr(exc),
                }
            )
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage="render",
                reason=repr(exc),
                payload={},
            )
            _append_jsonl(result_path, row)
            rows.append(row)
            continue
        active_stage = "d2_dynamic"
        dataset_dir: Path | None = None
        dataset_entry: dict[str, Any] | None = None
        model_manifest: dict[str, Any] | None = approved_manifest
        collection_completed = False
        try:
            with use_desk_robot_xml(robot_xml):
                d2_log = paths["logs"] / f"{variant.variant_id}_d2_dynamic.jsonl"
                d2 = run_probe(
                    scene_id="D2",
                    task_index=0,
                    seed=300000,
                    attempts=FULL_ATTEMPTS,
                    sampling_mode="initial_clearance_guided",
                    plan_only=False,
                    max_grasp_attempts=2,
                    target_success_rate=RELIABILITY_SUCCESS_AT_2,
                    minimum_samples=RELIABILITY_PREPARED_MINIMUM,
                    output=d2_log,
                )
                d1 = None
                if variant.variant_id in SENTINEL_VARIANTS:
                    d1_log = paths["logs"] / f"{variant.variant_id}_d1_dynamic.jsonl"
                    try:
                        d1 = run_probe(
                            scene_id="D1",
                            task_index=0,
                            seed=200000,
                            attempts=FULL_ATTEMPTS,
                            sampling_mode="initial_clearance_guided",
                            plan_only=False,
                            max_grasp_attempts=2,
                            target_success_rate=RELIABILITY_SUCCESS_AT_2,
                            minimum_samples=RELIABILITY_PREPARED_MINIMUM,
                            output=d1_log,
                        )
                    except Exception as exc:
                        d1 = {"non_blocking": True, "exception": repr(exc)}
                        _record_failure(
                            output_dir,
                            variant_id=variant.variant_id,
                            stage="d1_sentinel",
                            reason=repr(exc),
                            payload=d1,
                            blocking=False,
                        )
                d2_passed = bool(
                    d2["prepared"] >= RELIABILITY_PREPARED_MINIMUM
                    and d2["success_at_2_rate"] is not None
                    and d2["success_at_2_rate"] >= RELIABILITY_SUCCESS_AT_2
                )
                dataset_dir = dataset_root / f"{timestamp}_morph_{variant.variant_id}_pilot"
                dataset = None
                row.update({"d2_dynamic": d2, "d1_sentinel": d1, "dataset": None})
                if d2_passed:
                    active_stage = "dataset"
                    if dataset_dir.exists() and any(dataset_dir.iterdir()):
                        raise FileExistsError(f"refusing to overwrite {dataset_dir}")
                    dataset_entry = {
                        "variant_id": variant.variant_id,
                        "path": str(dataset_dir),
                        "status": "collecting",
                        "usable": False,
                    }
                    dataset_paths.append(dataset_entry)
                    _write_json(output_dir / "dataset_paths.json", dataset_paths)
                    manifest = collect(
                        CollectionConfig(
                            output_dir=dataset_dir,
                            episodes=DATASET_EPISODES,
                            max_attempts=DATASET_MAX_ATTEMPTS,
                            seed=300000,
                            sampling_mode="initial_clearance_guided",
                            scene_ids=("D2",),
                            task_indices=(0,),
                            settle_steps=250,
                            max_grasp_attempts=2,
                            target_expert_success_rate=RELIABILITY_SUCCESS_AT_2,
                            minimum_reliability_samples=RELIABILITY_PREPARED_MINIMUM,
                            no_preview_videos=False,
                            overwrite=False,
                        )
                    )
                    collection_completed = True
                    audit = audit_dataset(dataset_dir, robot_xml)
                    dataset_status = "passed" if audit["passed"] else "audit_failed"
                    embodiment = _dataset_embodiment_metadata(
                        variant,
                        model_manifest,
                        dataset_proof_status=dataset_status,
                    )
                    _write_json(dataset_dir / "meta" / "embodiment.json", embodiment)
                    _write_json(
                        dataset_dir / "meta" / "validation_report.json",
                        {
                            "schema": SCHEMA,
                            "passed": audit["passed"],
                            "status": dataset_status,
                            "audit": audit,
                        },
                    )
                    dataset = {
                        "path": str(dataset_dir),
                        "collection_manifest": manifest,
                        "audit": audit,
                        "passed": audit["passed"],
                    }
                    dataset_entry.update(
                        {"status": dataset_status, "usable": bool(audit["passed"])}
                    )
                    _write_json(output_dir / "dataset_paths.json", dataset_paths)
            row["dataset"] = dataset
            row["passed"] = bool(d2_passed and dataset is not None and dataset["passed"])
            if not d2_passed:
                _record_failure(
                    output_dir,
                    variant_id=variant.variant_id,
                    stage="d2_dynamic",
                    reason="D2 reliability gate failed",
                    payload=d2,
                )
            elif dataset is None or not dataset["passed"]:
                _record_failure(
                    output_dir,
                    variant_id=variant.variant_id,
                    stage="dataset",
                    reason="dataset proof failed",
                    payload={} if dataset is None else dataset,
                )
        except Exception as exc:
            row.update({"passed": False, "exception": repr(exc)})
            if dataset_dir is not None:
                row["dataset_path"] = str(dataset_dir)
            failed_status = "audit_exception" if collection_completed else "partial_failed"
            if dataset_entry is not None:
                dataset_entry.update({"status": failed_status, "usable": False})
                _write_json(output_dir / "dataset_paths.json", dataset_paths)
            if (
                dataset_dir is not None
                and dataset_dir.exists()
                and model_manifest is not None
            ):
                _write_json(
                    dataset_dir / "meta" / "embodiment.json",
                    _dataset_embodiment_metadata(
                        variant,
                        model_manifest,
                        dataset_proof_status=failed_status,
                    ),
                )
                _write_json(
                    dataset_dir / "meta" / "validation_report.json",
                    {
                        "schema": SCHEMA,
                        "passed": False,
                        "status": failed_status,
                        "exception": repr(exc),
                    },
                )
            _record_failure(
                output_dir,
                variant_id=variant.variant_id,
                stage=active_stage,
                reason=repr(exc),
                payload={},
            )
        _append_jsonl(result_path, row)
        rows.append(row)
    _write_json(output_dir / "dataset_paths.json", dataset_paths)
    _write_summary(output_dir)
    return rows


def _write_summary(output_dir: Path) -> dict[str, Any]:
    paths = _experiment_paths(output_dir)
    stage_rows = {
        stage: {row["variant_id"]: row for row in _read_jsonl(paths["results"] / f"{stage}.jsonl")}
        for stage in ("build", "smoke", "full")
    }
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        variants[variant.variant_id] = {
            stage: rows.get(variant.variant_id) for stage, rows in stage_rows.items()
        }
    full_passed = {
        variant_id
        for variant_id, row in stage_rows["full"].items()
        if row.get("passed")
    }
    feasibility_checks = {
        "reference": "so101_ref" in full_passed,
        "one_link_variant": bool(full_passed & {"link_short", "link_long"}),
        "one_wrist_variant": bool(full_passed & {"wrist_left", "wrist_right"}),
        "one_range_variant": bool(full_passed & {"range_narrow", "range_wide"}),
        "combo_interp": "combo_interp" in full_passed,
    }
    visual_review_path = output_dir / "visual_review.json"
    visual_review = (
        json.loads(visual_review_path.read_text())
        if visual_review_path.is_file()
        else {"approved": False, "status": "pending"}
    )
    summary = {
        "schema": SCHEMA,
        "variants": variants,
        "full_passed_variants": sorted(full_passed),
        "feasibility_checks": feasibility_checks,
        "visual_review": visual_review,
        "feasibility_demonstrated": bool(
            visual_review.get("approved") is True
            and stage_rows["full"]
            and all(feasibility_checks.values())
        ),
        "combo_extra_is_non_gating": True,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and validate controlled SO101 morphology variants"
    )
    parser.add_argument(
        "command", choices=("init", "smoke", "approve-visuals", "full")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--reviewer")
    parser.add_argument("--review-notes", default="")
    parser.add_argument(
        "--reject-variant",
        action="append",
        default=[],
        choices=[variant.variant_id for variant in VARIANTS],
        help="repeat to reject a smoke-passing variant during visual review",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    output_dir = args.output_dir.resolve()
    if args.command == "full" and args.dataset_root is None:
        raise ValueError("--dataset-root is required for full")
    if args.command == "approve-visuals" and args.reviewer is None:
        raise ValueError("--reviewer is required for approve-visuals")
    if args.command != "approve-visuals" and args.reject_variant:
        raise ValueError("--reject-variant is only valid for approve-visuals")
    if args.command == "init":
        result: Any = init_experiment(output_dir)
    elif args.command == "smoke":
        result = smoke_experiment(output_dir)
    elif args.command == "approve-visuals":
        result = approve_visual_review(
            output_dir,
            reviewer=args.reviewer,
            notes=args.review_notes,
            rejected_variant_ids=args.reject_variant,
        )
    elif args.command == "full":
        result = full_experiment(output_dir, args.dataset_root.resolve())
    print(
        json.dumps(
            _json_safe(result),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "MODELING_MODE",
    "MorphologyVariant",
    "VARIANTS",
    "approve_visual_review",
    "audit_dataset",
    "generate_variant_model",
    "init_experiment",
    "run_drive_gate",
    "run_kinematics_gate",
    "smoke_experiment",
    "use_desk_robot_xml",
]
