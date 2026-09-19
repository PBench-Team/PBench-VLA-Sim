"""Physics validation for toaster task0-task9 initial states.

The checks in this module deliberately run without a renderer.  They are the
cheap, deterministic part of the S2 gate: reset one catalog instance, let it
settle for 1000 MuJoCo steps, and verify that the bread and mechanisms remain
in their contracted state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from tasks.toaster_v2.catalog import (
    TASKS,
    TaskSpec,
    get_task,
    initial_profile_for,
)
from tasks.toaster_v2.environment import DEFAULT_SCENE, make_env
from tasks.toaster_v2.instance import (
    BREAD_FREE_JOINT_BY_ID,
    BREAD_GEOM_BY_ID,
    ROCKER_JOINT_NAME,
    SLIDER_JOINT_NAME,
    SWITCH_JOINT_BY_COLOR,
    ToasterInstance,
    instance_for_task,
)
from tasks.toaster_v2.layout import layout_id_for_scene

DEFAULT_SETTLE_STEPS = 1000
MAX_BREAD_TRANSLATION_M = 0.002
MAX_TILT_DRIFT_DEG = 2.0
MAX_BREAD_PENETRATION_M = 0.005
MIN_TOP_AXIS_ROBOT_ALIGNMENT = 0.98
MECHANISM_ENDPOINT_TOLERANCE = 1e-4
TILTED_AXIS_THRESHOLD_DEG = 1.0


def _as_float_list(values: np.ndarray) -> list[float]:
    return [float(value) for value in values]


def _local_z_axis(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Return local +Z expressed in world coordinates."""

    w, x, y, z = (float(value) for value in quaternion_wxyz)
    axis = np.array(
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 0.0 else axis


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _inclination_deg(axis: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))


def _robot_alignment(axis: np.ndarray) -> float | None:
    horizontal_norm = float(math.hypot(float(axis[0]), float(axis[1])))
    if horizontal_norm <= math.sin(math.radians(TILTED_AXIS_THRESHOLD_DEG)):
        return None
    return float(-axis[1] / horizontal_norm)


def _joint_id(model: Any, name: str) -> int:
    import mujoco

    joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
    if joint_id < 0:
        raise KeyError(f"MuJoCo joint {name!r} is missing")
    return joint_id


def _joint_value(model: Any, data: Any, name: str) -> float:
    joint_id = _joint_id(model, name)
    return float(data.qpos[int(model.jnt_qposadr[joint_id])])


def _joint_endpoint(model: Any, name: str, *, upper: bool) -> float:
    joint_id = _joint_id(model, name)
    return float(model.jnt_range[joint_id, int(upper)])


def _bread_pose(model: Any, data: Any, bread: str) -> tuple[np.ndarray, np.ndarray]:
    joint_id = _joint_id(model, BREAD_FREE_JOINT_BY_ID[bread])
    qpos_address = int(model.jnt_qposadr[joint_id])
    return (
        data.qpos[qpos_address : qpos_address + 3].copy(),
        data.qpos[qpos_address + 3 : qpos_address + 7].copy(),
    )


def _bread_penetrations(model: Any, data: Any) -> dict[str, float]:
    import mujoco

    geom_to_bread = {
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)): bread
        for bread, geom_name in BREAD_GEOM_BY_ID.items()
    }
    penetrations = {bread: 0.0 for bread in BREAD_GEOM_BY_ID}
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        depth = max(0.0, -float(contact.dist))
        for geom_id in (int(contact.geom1), int(contact.geom2)):
            bread = geom_to_bread.get(geom_id)
            if bread is not None:
                penetrations[bread] = max(penetrations[bread], depth)
    return penetrations


@dataclass(frozen=True)
class BreadStabilityReport:
    bread_id: str
    initial_position_m: tuple[float, float, float]
    final_position_m: tuple[float, float, float]
    translation_m: float
    initial_top_axis: tuple[float, float, float]
    final_top_axis: tuple[float, float, float]
    initial_inclination_deg: float
    final_inclination_deg: float
    tilt_drift_deg: float
    initial_top_axis_robot_alignment: float | None
    final_top_axis_robot_alignment: float | None
    initial_max_penetration_m: float
    maximum_observed_penetration_m: float
    passed: bool
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bread_id": self.bread_id,
            "initial_position_m": list(self.initial_position_m),
            "final_position_m": list(self.final_position_m),
            "translation_m": self.translation_m,
            "initial_top_axis": list(self.initial_top_axis),
            "final_top_axis": list(self.final_top_axis),
            "initial_inclination_deg": self.initial_inclination_deg,
            "final_inclination_deg": self.final_inclination_deg,
            "tilt_drift_deg": self.tilt_drift_deg,
            "initial_top_axis_robot_alignment": (
                self.initial_top_axis_robot_alignment
            ),
            "final_top_axis_robot_alignment": self.final_top_axis_robot_alignment,
            "initial_max_penetration_m": self.initial_max_penetration_m,
            "maximum_observed_penetration_m": (
                self.maximum_observed_penetration_m
            ),
            "passed": self.passed,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class MechanismStabilityReport:
    name: str
    endpoint: str
    expected_value: float
    initial_value: float
    final_value: float
    drift: float
    initial_at_endpoint: bool
    final_at_endpoint: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "expected_value": self.expected_value,
            "initial_value": self.initial_value,
            "final_value": self.final_value,
            "drift": self.drift,
            "initial_at_endpoint": self.initial_at_endpoint,
            "final_at_endpoint": self.final_at_endpoint,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class InstanceValidationReport:
    task_id: str | None
    initial_profile: str | None
    settle_steps: int
    finite_at_reset: bool
    finite_after_settle: bool
    bread: dict[str, BreadStabilityReport]
    mechanisms: dict[str, MechanismStabilityReport]
    maximum_bread_translation_m: float
    maximum_tilt_drift_deg: float
    maximum_initial_bread_penetration_m: float
    maximum_observed_bread_penetration_m: float
    passed: bool
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "initial_profile": self.initial_profile,
            "settle_steps": self.settle_steps,
            "thresholds": {
                "maximum_bread_translation_m": MAX_BREAD_TRANSLATION_M,
                "maximum_tilt_drift_deg": MAX_TILT_DRIFT_DEG,
                "maximum_bread_penetration_m": MAX_BREAD_PENETRATION_M,
                "minimum_top_axis_robot_alignment": (
                    MIN_TOP_AXIS_ROBOT_ALIGNMENT
                ),
                "mechanism_endpoint_tolerance": MECHANISM_ENDPOINT_TOLERANCE,
            },
            "finite_at_reset": self.finite_at_reset,
            "finite_after_settle": self.finite_after_settle,
            "bread": {
                bread: report.to_dict() for bread, report in self.bread.items()
            },
            "mechanisms": {
                name: report.to_dict() for name, report in self.mechanisms.items()
            },
            "maximum_bread_translation_m": self.maximum_bread_translation_m,
            "maximum_tilt_drift_deg": self.maximum_tilt_drift_deg,
            "maximum_initial_bread_penetration_m": (
                self.maximum_initial_bread_penetration_m
            ),
            "maximum_observed_bread_penetration_m": (
                self.maximum_observed_bread_penetration_m
            ),
            "passed": self.passed,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class ValidationSuiteReport:
    reports: tuple[InstanceValidationReport, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "task_count": len(self.reports),
            "reports": [report.to_dict() for report in self.reports],
        }


def _finite_state(data: Any) -> bool:
    arrays = (data.qpos, data.qvel, data.qacc, data.ctrl)
    return all(bool(np.all(np.isfinite(values))) for values in arrays)


def _mechanism_expectations(
    model: Any, instance: ToasterInstance
) -> dict[str, tuple[str, str, float]]:
    white_pressed = instance.switch_state == "white_pressed"
    switch_endpoint = "white_pressed" if white_pressed else "black_pressed"
    slider_up = instance.slider_state == "up"
    return {
        "rocker": (
            ROCKER_JOINT_NAME,
            switch_endpoint,
            _joint_endpoint(model, ROCKER_JOINT_NAME, upper=white_pressed),
        ),
        "black_button": (
            SWITCH_JOINT_BY_COLOR["black"],
            switch_endpoint,
            _joint_endpoint(
                model, SWITCH_JOINT_BY_COLOR["black"], upper=white_pressed
            ),
        ),
        "white_button": (
            SWITCH_JOINT_BY_COLOR["white"],
            switch_endpoint,
            _joint_endpoint(
                model, SWITCH_JOINT_BY_COLOR["white"], upper=white_pressed
            ),
        ),
        "slider": (
            SLIDER_JOINT_NAME,
            instance.slider_state,
            _joint_endpoint(model, SLIDER_JOINT_NAME, upper=slider_up),
        ),
    }


def validate_instance(
    instance: ToasterInstance,
    *,
    task_id: str | None = None,
    initial_profile: str | None = None,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
    scene: Any = DEFAULT_SCENE,
) -> InstanceValidationReport:
    """Reset and settle one instance, returning a JSON-safe S2 report."""

    if not isinstance(instance, ToasterInstance):
        raise TypeError("instance must be a ToasterInstance")
    if not isinstance(settle_steps, int) or isinstance(settle_steps, bool):
        raise TypeError("settle_steps must be an integer")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")

    import mujoco

    env = make_env(scene, instance=instance)
    try:
        model, data = env.model, env.data
        finite_at_reset = _finite_state(data)
        initial_poses = {
            bread: _bread_pose(model, data, bread)
            for bread in BREAD_FREE_JOINT_BY_ID
        }
        initial_penetrations = _bread_penetrations(model, data)
        maximum_penetrations = dict(initial_penetrations)
        mechanism_expectations = _mechanism_expectations(model, instance)
        initial_mechanisms = {
            name: _joint_value(model, data, joint_name)
            for name, (joint_name, _, _) in mechanism_expectations.items()
        }

        for _ in range(settle_steps):
            mujoco.mj_step(model, data)
            observed = _bread_penetrations(model, data)
            for bread, depth in observed.items():
                maximum_penetrations[bread] = max(
                    maximum_penetrations[bread], depth
                )

        finite_after_settle = _finite_state(data)
        bread_reports: dict[str, BreadStabilityReport] = {}
        failures: list[str] = []
        for bread in BREAD_FREE_JOINT_BY_ID:
            initial_position, initial_quaternion = initial_poses[bread]
            final_position, final_quaternion = _bread_pose(model, data, bread)
            initial_axis = _local_z_axis(initial_quaternion)
            final_axis = _local_z_axis(final_quaternion)
            initial_inclination = _inclination_deg(initial_axis)
            final_inclination = _inclination_deg(final_axis)
            tilt_drift = _angle_deg(initial_axis, final_axis)
            translation = float(np.linalg.norm(final_position - initial_position))
            initial_alignment = _robot_alignment(initial_axis)
            final_alignment = _robot_alignment(final_axis)
            bread_failures: list[str] = []
            if translation > MAX_BREAD_TRANSLATION_M:
                bread_failures.append("translation_exceeds_limit")
            if tilt_drift > MAX_TILT_DRIFT_DEG:
                bread_failures.append("tilt_drift_exceeds_limit")
            if initial_alignment is not None and (
                initial_alignment < MIN_TOP_AXIS_ROBOT_ALIGNMENT
            ):
                bread_failures.append("initial_top_axis_not_facing_robot")
            if initial_alignment is not None and (
                final_alignment is None
                or final_alignment < MIN_TOP_AXIS_ROBOT_ALIGNMENT
            ):
                bread_failures.append("final_top_axis_not_facing_robot")
            if initial_penetrations[bread] > MAX_BREAD_PENETRATION_M:
                bread_failures.append("initial_penetration_exceeds_limit")
            if maximum_penetrations[bread] > MAX_BREAD_PENETRATION_M:
                bread_failures.append("observed_penetration_exceeds_limit")
            bread_reports[bread] = BreadStabilityReport(
                bread_id=bread,
                initial_position_m=tuple(_as_float_list(initial_position)),
                final_position_m=tuple(_as_float_list(final_position)),
                translation_m=translation,
                initial_top_axis=tuple(_as_float_list(initial_axis)),
                final_top_axis=tuple(_as_float_list(final_axis)),
                initial_inclination_deg=initial_inclination,
                final_inclination_deg=final_inclination,
                tilt_drift_deg=tilt_drift,
                initial_top_axis_robot_alignment=initial_alignment,
                final_top_axis_robot_alignment=final_alignment,
                initial_max_penetration_m=initial_penetrations[bread],
                maximum_observed_penetration_m=maximum_penetrations[bread],
                passed=not bread_failures,
                failures=tuple(bread_failures),
            )
            failures.extend(f"bread.{bread}.{item}" for item in bread_failures)

        mechanism_reports: dict[str, MechanismStabilityReport] = {}
        for name, (
            joint_name,
            endpoint,
            expected_value,
        ) in mechanism_expectations.items():
            initial_value = initial_mechanisms[name]
            final_value = _joint_value(model, data, joint_name)
            initial_at_endpoint = (
                abs(initial_value - expected_value) <= MECHANISM_ENDPOINT_TOLERANCE
            )
            final_at_endpoint = (
                abs(final_value - expected_value) <= MECHANISM_ENDPOINT_TOLERANCE
            )
            mechanism_passed = initial_at_endpoint and final_at_endpoint
            mechanism_reports[name] = MechanismStabilityReport(
                name=name,
                endpoint=endpoint,
                expected_value=expected_value,
                initial_value=initial_value,
                final_value=final_value,
                drift=abs(final_value - initial_value),
                initial_at_endpoint=initial_at_endpoint,
                final_at_endpoint=final_at_endpoint,
                passed=mechanism_passed,
            )
            if not initial_at_endpoint:
                failures.append(f"mechanism.{name}.wrong_initial_endpoint")
            if not final_at_endpoint:
                failures.append(f"mechanism.{name}.endpoint_not_held")

        if not finite_at_reset:
            failures.append("non_finite_state_at_reset")
        if not finite_after_settle:
            failures.append("non_finite_state_after_settle")

        return InstanceValidationReport(
            task_id=task_id,
            initial_profile=initial_profile,
            settle_steps=settle_steps,
            finite_at_reset=finite_at_reset,
            finite_after_settle=finite_after_settle,
            bread=bread_reports,
            mechanisms=mechanism_reports,
            maximum_bread_translation_m=max(
                report.translation_m for report in bread_reports.values()
            ),
            maximum_tilt_drift_deg=max(
                report.tilt_drift_deg for report in bread_reports.values()
            ),
            maximum_initial_bread_penetration_m=max(initial_penetrations.values()),
            maximum_observed_bread_penetration_m=max(maximum_penetrations.values()),
            passed=not failures,
            failures=tuple(failures),
        )
    finally:
        env.close()


def validate_task(
    task: str | TaskSpec,
    *,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
    scene: Any = DEFAULT_SCENE,
    episode: int | None = None,
) -> InstanceValidationReport:
    """Validate the initial profile this cell was recorded with."""

    spec = get_task(task) if isinstance(task, str) else task
    if not isinstance(spec, TaskSpec):
        raise TypeError("task must be a toaster task id or TaskSpec")
    profile = initial_profile_for(
        layout_id_for_scene(scene), spec.task_id, episode=episode
    )
    return validate_instance(
        instance_for_task(spec, scene=scene, episode=episode),
        task_id=spec.task_id,
        initial_profile=profile,
        settle_steps=settle_steps,
        scene=scene,
    )


def validate_all(
    tasks: Iterable[str | TaskSpec] | None = None,
    *,
    settle_steps: int = DEFAULT_SETTLE_STEPS,
    scene: Any = DEFAULT_SCENE,
) -> ValidationSuiteReport:
    """Validate task0-task9, or an explicitly selected subset."""

    selected = TASKS if tasks is None else tuple(tasks)
    reports = tuple(
        validate_task(task, settle_steps=settle_steps, scene=scene)
        for task in selected
    )
    return ValidationSuiteReport(
        reports=reports,
        passed=bool(reports) and all(report.passed for report in reports),
    )


__all__ = [
    "DEFAULT_SETTLE_STEPS",
    "MAX_BREAD_PENETRATION_M",
    "MAX_BREAD_TRANSLATION_M",
    "MAX_TILT_DRIFT_DEG",
    "MECHANISM_ENDPOINT_TOLERANCE",
    "MIN_TOP_AXIS_ROBOT_ALIGNMENT",
    "BreadStabilityReport",
    "InstanceValidationReport",
    "MechanismStabilityReport",
    "ValidationSuiteReport",
    "validate_all",
    "validate_instance",
    "validate_task",
]
