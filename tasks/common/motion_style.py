"""脚本专家的逐 episode 运动风格：时长、速度上限、停顿、接近与放置几何、夹爪开口。

分布（``MotionStyleSpec``）由各任务专家按自己的真机遥操数据维护，这里只负责采样和执行。
每条 episode 用一条与布局 RNG 隔离的流采样一次；规划、动态资格验证、重试与录制使用同一组参数，
采样结果写入 manifest。几何参数是「偏好值」，任务专家在碰撞或 IK 不可行时逐级退回到保守值。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from tasks.common.cadence import BASE_CONTROL_HZ, CONTROL_TICKS_PER_SAMPLE

MOTION_STYLE_VERSION = "human_timing_geometry_v5"

# 风格分布的全部键；lognormal 为 (median, sigma_log, low, high)，单位 s、m/s、°/s、m；
# normal 为 (mean, std, low, high)，单位 °。
_LOGNORMAL_KEYS = (
    "start_idle_s",
    "end_idle_s",
    "transit_s",
    "descend_s",
    "lift_s",
    "transport_s",
    "descend_place_s",
    "release_s",
    "retreat_s",
    "home_s",
    "pause_s",
    "transit_eef_m_s",
    "descend_eef_m_s",
    "lift_eef_m_s",
    "transport_eef_m_s",
    "descend_place_eef_m_s",
    "home_eef_m_s",
    "transit_joint_deg_s",
    "transport_joint_deg_s",
    "home_joint_deg_s",
    "carry_rise_m",
    "release_rise_m",
    "release_open_delta_deg",
)
_NORMAL_KEYS = (
    "approach_tilt_deg",
    "place_tilt_deg",
    "open_gripper_deg",
    "lift_tilt_deg",
)
# 逐物体停顿的位置：移向物块到其上方悬停（transit）、合爪前（descend）、合爪后抬起前（lift）、
# 放置前在落点上方悬停（descend_place）、松爪后撤离前（retreat）；搬运途中不停。
PAUSE_FAMILIES = ("transit", "descend", "lift", "descend_place", "retreat")


# MotionStyleSpec.duration_scale 可缩放的采样时长。
SCALED_DURATIONS = frozenset({"start_idle_s", "end_idle_s", "descend_place_s"})


@dataclass(frozen=True)
class MotionStyleSpec:
    """One task's motion-style distributions (owned by the task's expert).

    ``lognormal`` and ``normal`` cover ``_LOGNORMAL_KEYS`` / ``_NORMAL_KEYS`` in that
    sampling order; ``azimuth_classes`` are the outward / lateral / inward shares of the
    final approach direction; ``pause_probability`` gives each ``PAUSE_FAMILIES`` entry's
    per-object pause probability; ``duration_scale`` scales the sampled start / end idle
    and placing alignment (``SCALED_DURATIONS``) to undo how S3 measures them.
    """

    task: str
    lognormal: Mapping[str, tuple[float, float, float, float]]
    normal: Mapping[str, tuple[float, float, float, float]]
    azimuth_classes: tuple[float, float, float]
    pause_probability: Mapping[str, float]
    duration_scale: Mapping[str, float]

    def __post_init__(self) -> None:
        if tuple(self.lognormal) != _LOGNORMAL_KEYS:
            raise ValueError(f"{self.task}: lognormal keys must be {_LOGNORMAL_KEYS}")
        if tuple(self.normal) != _NORMAL_KEYS:
            raise ValueError(f"{self.task}: normal keys must be {_NORMAL_KEYS}")
        if tuple(self.pause_probability) != PAUSE_FAMILIES:
            raise ValueError(f"{self.task}: pause families must be {PAUSE_FAMILIES}")
        if not set(self.duration_scale) <= SCALED_DURATIONS:
            raise ValueError(
                f"{self.task}: duration_scale keys must be in {SCALED_DURATIONS}"
            )


@dataclass(frozen=True)
class MotionStyle:
    """One episode's sampled motion parameters (SI units; angles in rad)."""

    task: str
    start_idle_s: float
    end_idle_s: float
    transit_s: float
    descend_s: float
    lift_s: float
    transport_s: float
    descend_place_s: float
    release_s: float
    retreat_s: float
    home_s: float
    transit_eef_m_s: float
    descend_eef_m_s: float
    lift_eef_m_s: float
    transport_eef_m_s: float
    descend_place_eef_m_s: float
    home_eef_m_s: float
    transit_joint_rad_s: float
    transport_joint_rad_s: float
    home_joint_rad_s: float
    approach_tilt_rad: float
    approach_azimuth_rad: float
    place_tilt_rad: float
    place_azimuth_rad: float
    carry_rise_m: float
    release_rise_m: float
    open_gripper_rad: float
    release_open_delta_rad: float
    lift_tilt_rad: float
    pause_seed: int

    def to_dict(self) -> dict[str, float | str]:
        return {"version": MOTION_STYLE_VERSION, **asdict(self)}


def _lognormal(
    rng: np.random.Generator, spec: tuple[float, float, float, float]
) -> float:
    median, sigma, low, high = spec
    return float(np.clip(median * math.exp(sigma * rng.standard_normal()), low, high))


def _normal(rng: np.random.Generator, spec: tuple[float, float, float, float]) -> float:
    mean, std, low, high = spec
    return float(np.clip(mean + std * rng.standard_normal(), low, high))


def _azimuth(rng: np.random.Generator, classes: tuple[float, float, float]) -> float:
    """Horizontal direction of the final approach relative to the radial (0 = outward)."""
    outward, lateral, _ = classes
    u = rng.random()
    if u < outward:
        degrees = rng.uniform(-45.0, 45.0)
    elif u < outward + lateral:
        degrees = rng.choice((-1.0, 1.0)) * rng.uniform(45.0, 135.0)
    else:
        degrees = 180.0 + rng.uniform(-45.0, 45.0)
    return math.radians(float(degrees))


def sample_motion_style(rng: np.random.Generator, spec: MotionStyleSpec) -> MotionStyle:
    """Draw every parameter once, in a fixed order, from ``rng``."""
    ln = {
        key: _lognormal(rng, value) * spec.duration_scale.get(key, 1.0)
        for key, value in spec.lognormal.items()
    }
    nm = {key: _normal(rng, value) for key, value in spec.normal.items()}
    approach_azimuth = _azimuth(rng, spec.azimuth_classes)
    place_azimuth = _azimuth(rng, spec.azimuth_classes)
    return MotionStyle(
        task=spec.task,
        start_idle_s=ln["start_idle_s"],
        end_idle_s=ln["end_idle_s"],
        transit_s=ln["transit_s"],
        descend_s=ln["descend_s"],
        lift_s=ln["lift_s"],
        transport_s=ln["transport_s"],
        descend_place_s=ln["descend_place_s"],
        release_s=ln["release_s"],
        retreat_s=ln["retreat_s"],
        home_s=ln["home_s"],
        transit_eef_m_s=ln["transit_eef_m_s"],
        descend_eef_m_s=ln["descend_eef_m_s"],
        lift_eef_m_s=ln["lift_eef_m_s"],
        transport_eef_m_s=ln["transport_eef_m_s"],
        descend_place_eef_m_s=ln["descend_place_eef_m_s"],
        home_eef_m_s=ln["home_eef_m_s"],
        transit_joint_rad_s=math.radians(ln["transit_joint_deg_s"]),
        transport_joint_rad_s=math.radians(ln["transport_joint_deg_s"]),
        home_joint_rad_s=math.radians(ln["home_joint_deg_s"]),
        approach_tilt_rad=math.radians(nm["approach_tilt_deg"]),
        approach_azimuth_rad=approach_azimuth,
        place_tilt_rad=math.radians(nm["place_tilt_deg"]),
        place_azimuth_rad=place_azimuth,
        carry_rise_m=ln["carry_rise_m"],
        release_rise_m=ln["release_rise_m"],
        open_gripper_rad=math.radians(nm["open_gripper_deg"]),
        release_open_delta_rad=math.radians(ln["release_open_delta_deg"]),
        lift_tilt_rad=math.radians(nm["lift_tilt_deg"]),
        pause_seed=int(rng.integers(2**31)),
    )


def object_pauses(
    spec: MotionStyleSpec, style: MotionStyle, index: int
) -> dict[str, float]:
    """Pause lengths (0 = no pause) of the ``index``-th object of an episode.

    Each object draws its own pauses from ``(pause_seed, index)``, so the objects of
    one episode hesitate at different places while every replay of the episode
    (planning, qualification, retry, recording) gets the same pauses.
    """
    if style.task != spec.task:
        raise ValueError(f"style of {style.task!r} paused with the {spec.task!r} spec")
    rng = np.random.default_rng([style.pause_seed, int(index)])
    pauses = {}
    for family, probability in spec.pause_probability.items():
        draw = rng.random()
        length = _lognormal(rng, spec.lognormal["pause_s"])
        pauses[family] = length if draw < probability else 0.0
    return pauses


def oblique_direction(tilt_rad: float, azimuth_rad: float, radial_xy) -> np.ndarray:
    """Unit motion direction of a descent: down, tilted toward ``azimuth`` from the radial."""
    radial = np.asarray(radial_xy, dtype=float)[:2]
    norm = float(np.linalg.norm(radial))
    radial = np.array([1.0, 0.0]) if norm < 1e-9 else radial / norm
    c, s = math.cos(azimuth_rad), math.sin(azimuth_rad)
    horizontal = np.array(
        [c * radial[0] - s * radial[1], s * radial[0] + c * radial[1]]
    )
    return np.array(
        [*(math.sin(tilt_rad) * horizontal), -math.cos(tilt_rad)], dtype=float
    )


def jaw_plane_direction(
    tilt_rad: float, azimuth_rad: float, radial_xy, pinch_axis
) -> np.ndarray:
    """Oblique descent direction kept in the jaw plane with the full sampled tilt.

    A horizontal component along the pinch axis would land one jaw on the block top,
    so the tilt leans along the jaw plane's horizontal direction, on the side nearest
    the sampled azimuth.  Projecting instead would shrink the tilt by |cos| of the
    azimuth–jaw angle (sim 10° vs real 22° mean in the v1 pilot).
    """
    sampled = oblique_direction(tilt_rad, azimuth_rad, radial_xy)[:2]
    axis = np.asarray(pinch_axis, dtype=float)[:2]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return oblique_direction(tilt_rad, azimuth_rad, radial_xy)
    jaw = np.array([-axis[1], axis[0]]) / norm
    side = float(np.dot(sampled, jaw))
    if abs(side) < 1e-9:
        side = float(np.dot(np.asarray(radial_xy, dtype=float)[:2], jaw)) or 1.0
    horizontal = math.copysign(math.sin(tilt_rad), side) * jaw
    return np.array([*horizontal, -math.cos(tilt_rad)], dtype=float)


def arc_ease(alpha: float, launch: float) -> float:
    """Horizontal (and yaw) progress along a transport arc at Bezier parameter ``alpha``.

    Smoothstep plus ``launch``·α(1−α)²: the slope is ``launch`` at the start, so the arc
    leaves along the tilted lift, and zero at the end, so it still arrives straight down
    onto the lower.  Monotonic for ``launch`` in [0, 3].
    """
    return alpha * alpha * (3.0 - 2.0 * alpha) + launch * alpha * (1.0 - alpha) ** 2


def arc_launch(
    tilt_rad: float, z0: float, control_z: float, horizontal_m: float
) -> float:
    """``arc_ease`` launch that starts the arc ``tilt_rad`` from vertical (its height is
    the quadratic Bezier ``z0`` → ``control_z`` → end)."""
    if horizontal_m < 1e-6 or tilt_rad <= 0.0:
        return 0.0
    rise = 2.0 * max(control_z - z0, 0.0)
    return float(np.clip(math.tan(tilt_rad) * rise / horizontal_m, 0.0, 3.0))


def tilted_lift_offset(tilt_rad: float, rise_m: float, toward_xy) -> np.ndarray:
    """Lift displacement ``rise_m`` up, leaning ``tilt_rad`` toward ``toward_xy``."""
    direction = np.asarray(toward_xy, dtype=float)[:2]
    norm = float(np.linalg.norm(direction))
    horizontal = np.zeros(2) if norm < 1e-9 else direction / norm
    return np.array([*(rise_m * math.tan(tilt_rad) * horizontal), rise_m])


def transport_arc_targets(
    start_pad: np.ndarray,
    end_pad: np.ndarray,
    peak_z: float,
    *,
    tilt_rad: float,
    step_m: float,
    yaw_start: float = 0.0,
    yaw_delta: float = 0.0,
    yaw_step_rad: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    """``(pad target, pinch-axis yaw)`` nodes of a transport arc from ``start_pad`` (not
    included) to ``end_pad`` (included).

    The pad height is the quadratic Bezier ``z0`` → control → ``z1`` peaking at
    ``peak_z``; xy and the yaw follow ``arc_ease`` with the launch of ``tilt_rad``, so
    the arc leaves along the (tilted) lift and arrives straight down onto the lower.
    Nodes are at most ``step_m`` of horizontal-plus-vertical travel (and
    ``yaw_step_rad`` of yaw) apart, at least four segments.
    """
    start_pad = np.asarray(start_pad, dtype=float)
    end_pad = np.asarray(end_pad, dtype=float)
    z0, z1 = float(start_pad[2]), float(end_pad[2])
    peak = max(float(peak_z), z0, z1)
    control_z = peak + math.sqrt((peak - z0) * (peak - z1))
    horizontal = float(np.linalg.norm(end_pad[:2] - start_pad[:2]))
    launch = arc_launch(tilt_rad, z0, control_z, horizontal)
    length = horizontal + 2.0 * peak - z0 - z1
    segments = max(4, math.ceil(length / step_m))
    if yaw_step_rad is not None:
        segments = max(segments, math.ceil(abs(yaw_delta) / yaw_step_rad))
    nodes = []
    for index in range(1, segments + 1):
        alpha = index / segments
        ease = arc_ease(alpha, launch)
        target = (1.0 - ease) * start_pad + ease * end_pad
        target[2] = (
            (1.0 - alpha) ** 2 * z0
            + 2.0 * alpha * (1.0 - alpha) * control_z
            + alpha**2 * z1
        )
        nodes.append((target, yaw_start + ease * yaw_delta))
    return nodes


# ---------------- time laws

PROFILE_GRID = 2001
CRUISE_RAMP_UP = 0.15
CRUISE_RAMP_DOWN = 0.45


def _profile_table(kind: str) -> tuple[np.ndarray, float]:
    tau = np.linspace(0.0, 1.0, PROFILE_GRID)
    if kind == "min_jerk":
        speed = 30.0 * tau**2 * (1.0 - tau) ** 2
    elif kind == "early_peak":
        # 人类移向物块：速度峰值约在 30 % 处，之后减速接近目标（beta(1.8, 2.87) 形状）。
        speed = tau**0.8 * (1.0 - tau) ** 1.87
    elif kind == "cruise":
        # 人类搬运：sin² 加速到 15 %，匀速，最后 45 % sin² 慢慢减速；峰值/均值 1.43
        # （真机 transport 段 1.36–1.47、峰值约在 26 %，单峰的 early_peak 为 1.75）。
        # 弧线搬运直接接下放，减速段太短时柔顺手臂会冲过落点再回弹。
        speed = np.where(
            tau < CRUISE_RAMP_UP,
            np.sin(0.5 * np.pi * tau / CRUISE_RAMP_UP) ** 2,
            np.where(
                tau > 1.0 - CRUISE_RAMP_DOWN,
                np.sin(0.5 * np.pi * (1.0 - tau) / CRUISE_RAMP_DOWN) ** 2,
                1.0,
            ),
        )
    elif kind == "linear":
        speed = np.ones_like(tau)
    else:
        raise ValueError(f"unknown profile {kind!r}")
    position = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]))))
    position /= position[-1]
    peak_factor = float(np.max(np.gradient(position, tau)))
    return position, peak_factor


_PROFILES = {
    kind: _profile_table(kind)
    for kind in ("min_jerk", "early_peak", "cruise", "linear")
}


def profile_peak_factor(kind: str) -> float:
    """Peak speed / mean speed of a time law."""
    return _PROFILES[kind][1]


def profile_position(kind: str, tau: np.ndarray | float) -> np.ndarray:
    """Normalized path position s(τ) in [0, 1] for τ in [0, 1]."""
    position, _ = _PROFILES[kind]
    return np.interp(tau, np.linspace(0.0, 1.0, PROFILE_GRID), position)


def segment_frames(
    *,
    duration_s: float,
    profile: str,
    joint_delta_rad: float = 0.0,
    joint_speed_rad_s: float = math.inf,
    eef_length_m: float = 0.0,
    eef_speed_m_s: float = math.inf,
    minimum_frames: int = 1,
) -> int:
    """Control ticks for a move: the sampled duration, stretched to respect the speed caps."""
    peak = profile_peak_factor(profile)
    seconds = max(
        duration_s,
        peak * joint_delta_rad / joint_speed_rad_s,
        peak * eef_length_m / eef_speed_m_s,
    )
    return max(minimum_frames, math.ceil(seconds * BASE_CONTROL_HZ))


# ---------------- styled moves (stage families shared by the scripted experts)

# 真机分段口径：transit / transport 在离抓取、放置点 3 cm 处结束。descend 在其上方 3.5 cm、
# lower 在 2.5 cm 处切开：上面一段并入前一次移动（移向物块、搬运是一笔），下面是慢速对准段；
# 悬停停顿落在切分点。真机抓取前的悬停在 3 cm 以上（transit 停顿 0.15 / 0.39），放置前的悬停
# 在 3 cm 以下（descend_place 0.02 / 0.24，transport 段从不停顿）。
STYLE_SPLIT_RISE_M = 0.035
STYLE_PLACE_SPLIT_RISE_M = 0.025
# 只在前一段末端与 descend / lower 起点方向连续（关节空间转角余弦不低于这个值）时切分合并：
# 圆滑后的下探、弧线末端的竖直放下。退回 box 路径时水平搬运接竖直进盒有约 90° 拐角，并进
# 巡航后拐角以搬运速度通过，柔顺手臂转过头会擦小盒盒壁，所以仍整段慢速。
STYLE_SPLIT_MIN_JOIN_COS = 0.7
STYLE_POST_RELEASE_CLOSE_S = 0.30
# 相邻段作为重叠子运动执行：下一段在上一段用掉 70 % 时长时开始，交界处速度不归零。
# 真机 transport 段从不停顿、transit 只有 15 % 停顿；逐段从静止起止的 v1 每个物体有 5 次停顿。
STYLE_CHAIN_OVERLAP = 0.30
# 真机 release 开口增量（leader 相对持握指令）本身包含约 10 % 的挤压差，所以增量从持握指令角
# 算起；但实际夹爪至少要离开物块这么多，否则小增量时夹爪不张开、retreat 把物块带出盒子。
STYLE_MIN_RELEASE_OPENING_RAD = math.radians(8.0)
# retreat 也接在释放之后连续执行（真机 retreat 0.75 s、停顿率 0.31；从静止重新起步时
# 仿真为 1.13 s / 0.67）；采样的 retreat 停顿仍会在释放后把链断开。
STYLE_CHAINED_FAMILIES = frozenset(
    {"approach", "descend", "lift", "lower", "release", "retreat"}
)
# 松爪与下放末段重叠（真机放下时手臂还在动，release 段停顿只有 10 %）：释放作为一次带这点
# 上抬的子运动并进链式运动，夹爪指令从持握值连续张开到采样开口，不在原地停住追挤压量。
STYLE_RELEASE_RISE_M = 0.005
# 持握时指令角比实际夹爪角低 10–15°（挤压量），指令追过这段时夹爪不动，再叠加下放末段就是一次
# 停顿（v4 ttt 放置前停顿率 0.57，真机 0.24）。松爪路程的前 5 % 里指令先追到实际角，之后夹爪
# 随指令张开。
STYLE_RELEASE_GAP_SHARE = 0.05
# 真机放下最后一个物体后在回 home 途中快速合爪：开始合爪约在 release 后路程的 55 %
# （ttt 中位 0.55、desk 0.62），2–3 % 路程内合上；不在原地停下合爪，也不拖到 home 才合。
HOME_CLOSE_PROGRESS = (0.50, 0.60)


def gripper_ramp_path(
    start: np.ndarray,
    path: list[np.ndarray],
    progress: tuple[float, float],
    target: float | None = None,
    *,
    settle: bool = False,
) -> list[np.ndarray]:
    """``path`` with the gripper held at ``start``'s opening until ``progress[0]`` of
    the arm-joint path length and at ``target`` (default: the path's final gripper)
    from ``progress[1]`` on; nodes are inserted on the path, the arm path is kept.

    The ramp is linear in path length.  With ``settle`` it is ``1 - (1 - u)^(1/3)``
    of the window share ``u``: the arm's ``min_jerk`` tail covers the remaining path
    as ``(1 - t)^3``, so the gripper keeps a finite speed when the arm comes to rest
    (``STYLE_GRIPPER_SETTLE_NODES`` nodes, denser towards the end)."""
    points = [
        np.asarray(start, dtype=float),
        *(np.asarray(q, dtype=float) for q in path),
    ]
    lengths = np.linalg.norm(np.diff(np.array(points)[:, :5], axis=0), axis=1)
    total = float(lengths.sum())
    if total < 1e-9:
        return [np.asarray(q, dtype=float) for q in path]
    opened = float(points[0][5])
    closed = float(points[-1][5]) if target is None else float(target)
    span = max((progress[1] - progress[0]) * total, 1e-12)
    shares = (
        np.linspace(0.0, 1.0, STYLE_GRIPPER_SETTLE_NODES + 1)
        if settle
        else np.array([0.0, 1.0])
    )
    # 节点处的窗口内路程比例 u = 1 - (1 - share)^3（settle）或 u = share（线性）。
    windows = 1.0 - (1.0 - shares) ** 3 if settle else shares
    marks = progress[0] * total + windows * span
    result: list[np.ndarray] = []
    travelled = 0.0
    for index, length in enumerate(lengths):
        first, second = points[index], points[index + 1]
        for mark in marks:
            if travelled + 1e-12 < mark < travelled + length - 1e-12:
                result.append(first + (mark - travelled) / length * (second - first))
        result.append(second.copy())
        travelled += length
    cumulative = 0.0
    previous = points[0]
    for q in result:
        cumulative += float(np.linalg.norm(q[:5] - previous[:5]))
        previous = q
        share = float(np.interp(cumulative, marks, shares))
        q[5] = opened + share * (closed - opened)
    return result


def gripper_closing_path(start: np.ndarray, path: list[np.ndarray]) -> list[np.ndarray]:
    """``path`` (ending with the closed gripper) with the gripper held at ``start``'s
    opening until ``HOME_CLOSE_PROGRESS[0]`` of the arm-joint path length and closed by
    ``HOME_CLOSE_PROGRESS[1]``; nodes are inserted on the path, the arm path is kept."""
    return gripper_ramp_path(start, path, HOME_CLOSE_PROGRESS)


_EXTENT_STEP_RAD = 0.05


def _path_extent(arm, path: list[np.ndarray]) -> tuple[float, float]:
    """(largest single-joint travel, rigid TCP path length) along joint waypoints."""
    arm_path = np.array([np.asarray(q, dtype=float)[:5] for q in path])
    joint_travel = float(np.max(np.sum(np.abs(np.diff(arm_path, axis=0)), axis=0)))
    tcp = np.array([arm.rigid_tcp(q) for q in arm_path])
    return joint_travel, float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1)))


def _peak_eef_length(arm, path: list[np.ndarray], profile: str) -> float:
    """TCP length whose ``profile`` peak speed equals the real peak along ``path``.

    The time law runs on joint arc length, so the TCP speed peaks where the profile
    speed times the local TCP / joint length ratio peaks (joint-linear path sampled
    every ``_EXTENT_STEP_RAD``), not at ``profile_peak_factor`` times the mean: with
    the chord length the desk transport peaked at 1.24 times the sampled cap."""
    arm_path = np.array([np.asarray(q, dtype=float)[:5] for q in path])
    dense = [arm_path[:1]]
    for first, second in itertools.pairwise(arm_path):
        steps = max(
            1, math.ceil(float(np.max(np.abs(second - first))) / _EXTENT_STEP_RAD)
        )
        dense.append(
            first + np.linspace(0.0, 1.0, steps + 1)[1:, None] * (second - first)
        )
    points = np.concatenate(dense)
    joint = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = float(joint.sum())
    if total < 1e-9:
        return 0.0
    tcp = np.array([arm.rigid_tcp(q) for q in points])
    ratio = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / np.maximum(joint, 1e-12)
    mid = (np.cumsum(joint) - 0.5 * joint) / total
    position, _ = _PROFILES[profile]
    speed = np.gradient(position, 1.0 / (PROFILE_GRID - 1))
    local = ratio[np.minimum(np.searchsorted(mid, position), len(ratio) - 1)]
    return float(np.max(local * speed)) * total / profile_peak_factor(profile)


def styled_move_frames(
    arm,
    family: str,
    path: list[np.ndarray],
    style: MotionStyle,
) -> tuple[int, str]:
    """Control ticks and time law of one styled move (sampled duration, speed caps)."""
    joint, eef = _path_extent(arm, path)
    near = min(eef, _SPLIT_RISE.get(family, STYLE_SPLIT_RISE_M))
    if family in ("descend", "lower"):
        # 切分点以上（未切分时）按 transit / transport 速度，以下按人类对准段的时长与速度。
        slow_s, slow_eef, fast_eef = (
            (style.descend_s, style.descend_eef_m_s, style.transit_eef_m_s)
            if family == "descend"
            else (
                style.descend_place_s,
                style.descend_place_eef_m_s,
                style.transport_eef_m_s,
            )
        )
        peak = profile_peak_factor("min_jerk")
        seconds = max(slow_s, peak * near / slow_eef) + peak * (eef - near) / fast_eef
        return segment_frames(
            duration_s=seconds,
            profile="min_jerk",
            joint_delta_rad=joint,
            joint_speed_rad_s=style.transit_joint_rad_s,
        ), "min_jerk"
    if family == "lift":
        # 时长由采样的搬运峰速与路程定：真机时长随距离变，采样的 lift_s + transport_s 与
        # 峰速上限彼此独立，取两者较大值时 ttt 47 % 的物体被上限拉长，S3 搬运按距离归一后
        # 比真机长 23 %（v5e，45 条）。
        return segment_frames(
            duration_s=0.0,
            profile="cruise",
            joint_delta_rad=joint,
            joint_speed_rad_s=style.transport_joint_rad_s,
            eef_length_m=_peak_eef_length(arm, path, "cruise"),
            eef_speed_m_s=style.transport_eef_m_s,
        ), "cruise"
    if family == "approach":
        # 真机 transit 速度峰值在 20 % 处（v2 试采 min_jerk 为 54 %）。
        return segment_frames(
            duration_s=style.transit_s,
            profile="early_peak",
            joint_delta_rad=joint,
            joint_speed_rad_s=style.transit_joint_rad_s,
            eef_length_m=eef,
            eef_speed_m_s=style.transit_eef_m_s,
        ), "early_peak"
    if family == "retreat":
        return segment_frames(
            duration_s=style.retreat_s,
            profile="min_jerk",
            joint_delta_rad=joint,
            joint_speed_rad_s=style.transit_joint_rad_s,
            eef_length_m=eef,
            eef_speed_m_s=style.lift_eef_m_s,
        ), "min_jerk"
    if family == "release":
        return segment_frames(
            duration_s=style.release_s, profile="min_jerk"
        ), "min_jerk"
    if family == "post_release_close":
        return segment_frames(
            duration_s=STYLE_POST_RELEASE_CLOSE_S, profile="min_jerk"
        ), "min_jerk"
    if family == "return_home":
        return segment_frames(
            duration_s=style.home_s,
            profile="min_jerk",
            joint_delta_rad=joint,
            joint_speed_rad_s=style.home_joint_rad_s,
            eef_length_m=eef,
            eef_speed_m_s=style.home_eef_m_s,
        ), "min_jerk"
    raise ValueError(f"no styled timing for stage family {family!r}")


def pause_before(family: str, pauses: dict[str, float]) -> float:
    """Sampled pause (``object_pauses``) before a lift or retreat move."""
    return pauses.get(family, 0.0) if family in ("lift", "retreat") else 0.0


def pre_close_hold_s(pauses: dict[str, float]) -> float:
    """Sampled hesitation at the grasp pose before the gripper closes."""
    return pauses.get("descend", 0.0)


# ---------------- chained styled moves (both scripted experts)

_SPLIT_HEAD_FAMILY = {"descend": "approach", "lower": "lift"}
_SPLIT_RISE = {"descend": STYLE_SPLIT_RISE_M, "lower": STYLE_PLACE_SPLIT_RISE_M}
_HOVER_PAUSE = {"descend": "transit", "lower": "descend_place"}
# 合爪前在 descend 最后这段路程里把夹爪预收向物块宽度外侧，手臂到位时夹爪已在动。
STYLE_GRIPPER_TAIL_PROGRESS = (0.80, 1.0)
# 预收按 settle 律（gripper_ramp_path）：手臂停下时夹爪仍在合，紧接着的合爪不再
# 让手臂和夹爪同时静止（v4 试采 descend 停顿率 0.64，真机 0.28，结构性约 0.55）。
STYLE_GRIPPER_SETTLE_NODES = 8
# 预收量占「张开 → 刚好避开物块」的比例：只要手臂减速时夹爪在动即可，收得多了斜向下探时
# 夹爪会先碰到物块上沿把它推偏（desk D5 771001）。
STYLE_PRE_CLOSE_SHARE = 0.25


def split_at_rise(
    arm, points: list[np.ndarray], rise_m: float = STYLE_SPLIT_RISE_M
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split joint waypoints ``points`` (start first) where the rigid TCP comes down
    through ``rise_m`` above the final TCP for the last time.

    Returns ``(head, tail)`` without the start: the head ends at the split point and
    the tail runs from there to the end.  The head is empty when the move starts
    below the split height or the head would carry no arm motion.
    """
    nodes = [np.asarray(q, dtype=float) for q in points]
    goal_z = float(arm.rigid_tcp(nodes[-1][:5])[2]) + rise_m
    for index in range(len(nodes) - 1, 0, -1):
        first, second = nodes[index - 1], nodes[index]
        if float(arm.rigid_tcp(first[:5])[2]) < goal_z:
            continue
        low, high = 0.0, 1.0
        for _ in range(24):
            middle = 0.5 * (low + high)
            point = (1.0 - middle) * first + middle * second
            if float(arm.rigid_tcp(point[:5])[2]) >= goal_z:
                low = middle
            else:
                high = middle
        split = (1.0 - low) * first + low * second
        head = [*nodes[1:index], split]
        travel = np.diff(np.array([nodes[0], *head])[:, :5], axis=0)
        if float(np.sum(np.linalg.norm(travel, axis=1))) < 1e-4:
            break
        return head, nodes[index:]
    return [], nodes[1:]


def release_rise_path(
    arm,
    drop_q: np.ndarray,
    above_q: np.ndarray,
    opened_rad: float,
    held_rad: float | None = None,
    actual_rad: float | None = None,
) -> list[np.ndarray]:
    """Release path: ``drop_q`` moved toward ``above_q`` (the retreat) until the rigid
    TCP is ``STYLE_RELEASE_RISE_M`` higher, with the gripper opening to ``opened_rad``.

    With the measured (squeezed) opening ``actual_rad`` above the held command
    ``held_rad``, the command reaches it within the first ``STYLE_RELEASE_GAP_SHARE``
    of the path."""
    drop = np.asarray(drop_q, dtype=float)
    above = np.asarray(above_q, dtype=float)
    rise = float(arm.rigid_tcp(above[:5])[2] - arm.rigid_tcp(drop[:5])[2])
    share = min(1.0, STYLE_RELEASE_RISE_M / rise) if rise > 1e-4 else 0.1
    target = drop.copy()
    target[:5] = drop[:5] + share * (above[:5] - drop[:5])
    target[5] = opened_rad
    if held_rad is None or actual_rad is None or not held_rad < actual_rad < opened_rad:
        return [target]
    gap = drop.copy()
    gap[:5] = drop[:5] + STYLE_RELEASE_GAP_SHARE * (target[:5] - drop[:5])
    gap[5] = actual_rad
    return [gap, target]


def _arm_travel(start: np.ndarray, path: list[np.ndarray]) -> float:
    travel = np.diff(np.array([start, *path])[:, :5], axis=0)
    return float(np.sum(np.linalg.norm(travel, axis=1)))


def _join_cos(before: np.ndarray, corner: np.ndarray, path: list[np.ndarray]) -> float:
    """Arm-joint turn cosine where a move ending ``before`` → ``corner`` continues into
    ``path``; 1 when either side has no direction."""
    incoming = (np.asarray(corner) - np.asarray(before))[:5]
    outgoing = next(
        (
            (np.asarray(q) - np.asarray(corner))[:5]
            for q in path
            if float(np.linalg.norm((np.asarray(q) - np.asarray(corner))[:5])) > 1e-6
        ),
        None,
    )
    if outgoing is None or float(np.linalg.norm(incoming)) < 1e-6:
        return 1.0
    return float(
        incoming @ outgoing / (np.linalg.norm(incoming) * np.linalg.norm(outgoing))
    )


def _aligned(frames: int) -> int:
    every = CONTROL_TICKS_PER_SAMPLE
    return ((frames + every - 1) // every) * every


def regroup_near_target(
    arm,
    start: np.ndarray,
    moves: list[tuple[str, list[np.ndarray], str]],
    pauses: dict[str, float],
) -> list[tuple[str, list[np.ndarray], str, float]]:
    """``(family, path, label)`` moves regrouped at ``_SPLIT_RISE``, as
    ``(family, path, label, pause_before_s)``.

    The part of a descend (lower) more than 3.5 (2.5) cm above its end joins
    the preceding approach (lift) move under that move's time law; the rest is the
    slow descend (lower), preceded by the sampled transit (descend_place) hover.  The
    split needs a preceding approach (lift) that joins it without a corner
    (``STYLE_SPLIT_MIN_JOIN_COS``); otherwise the move stays whole and the hover
    precedes all of it.
    """
    result: list[list] = []
    previous = np.asarray(start, dtype=float)
    before = previous
    for family, path, label in moves:
        path = [np.asarray(q, dtype=float) for q in path]
        head_family = _SPLIT_HEAD_FAMILY.get(family)
        if head_family is not None and _arm_travel(previous, path) > 1e-6:
            head, tail = split_at_rise(arm, [previous, *path], _SPLIT_RISE[family])
            if (
                head
                and tail
                and result
                and result[-1][0] == head_family
                and _join_cos(before, previous, path) >= STYLE_SPLIT_MIN_JOIN_COS
            ):
                result[-1][1].extend(head)
                hover = pauses.get(_HOVER_PAUSE[family], 0.0)
                result.append([family, tail, label, hover])
                before, previous = path[-2] if len(path) > 1 else previous, path[-1]
                continue
        # 没切开（起点已低于切分高度或拐角太急）时，悬停停顿放在整段之前。
        hover = pauses.get(_HOVER_PAUSE.get(family, ""), 0.0)
        result.append([family, path, label, hover])
        before, previous = path[-2] if len(path) > 1 else previous, path[-1]
    return [tuple(item) for item in result]


def run_styled_chain(
    arm,
    moves: list[tuple[str, list[np.ndarray], str]],
    style: MotionStyle,
    pauses: dict[str, float],
    on_enter=None,
    edge_is_clear: Callable[[str, np.ndarray, np.ndarray], bool] | None = None,
) -> dict[str, int]:
    """Run ``(family, path, label)`` styled moves from ``arm.target``.

    Moves are regrouped (``regroup_near_target``) and run as overlapping
    submovements (``arm.move_chain``); a sampled hover splits the chain.  A move
    without arm motion cannot ride on the arm arc length, so then every move runs
    alone.  ``on_enter(previous_family, family, label, frames)`` fires when the
    reference reaches a move of ``frames`` control ticks.  ``move_chain`` rounds a corner only where ``edge_is_clear(family,
    start, goal)`` passes every edge of the blend under the rules of each family it
    runs on.  Returns the move frames summed per family (the overlap makes the sum an
    upper bound of the elapsed ticks).
    """
    start = np.asarray(arm.target, dtype=float).copy()
    regrouped = regroup_near_target(arm, start, moves, pauses)
    runs: list[list[tuple[str, list[np.ndarray], str, float]]] = [[]]
    previous = start
    alone = False
    for family, path, label, pause_s in regrouped:
        if pause_s > 0.0 and runs[-1]:
            runs.append([])
        runs[-1].append((family, path, label, pause_s))
        alone = alone or _arm_travel(previous, path) < 1e-6
        previous = path[-1]
    if alone:
        runs = [[move] for run in runs for move in run]
    totals: dict[str, int] = {}
    last_family: str | None = None
    for run in runs:
        pause_s = run[0][3]
        if pause_s > 0.0:
            arm.hold_frames(_aligned(round(pause_s * BASE_CONTROL_HZ)))
        chained = []
        cursor = np.asarray(arm.target, dtype=float).copy()
        for family, path, _, _ in run:
            count, profile = styled_move_frames(arm, family, [cursor, *path], style)
            chained.append((path, _aligned(count), profile))
            totals[family] = totals.get(family, 0) + _aligned(count)
            cursor = path[-1]
        entered = [last_family, *(family for family, *_ in run)]

        def enter(index: int, run=run, entered=entered, chained=chained) -> None:
            if on_enter is not None:
                on_enter(
                    entered[index], run[index][0], run[index][2], chained[index][1]
                )

        def blend_is_clear(indices: tuple[int, ...], curve, run=run) -> bool:
            assert edge_is_clear is not None
            return all(
                edge_is_clear(run[index][0], first, second)
                for index in indices
                for first, second in itertools.pairwise(curve)
            )

        arm.move_chain(
            chained,
            STYLE_CHAIN_OVERLAP,
            enter,
            blend_is_clear if edge_is_clear is not None else None,
        )
        last_family = run[-1][0]
    return totals


__all__ = [
    "HOME_CLOSE_PROGRESS",
    "MOTION_STYLE_VERSION",
    "PAUSE_FAMILIES",
    "STYLE_CHAINED_FAMILIES",
    "STYLE_CHAIN_OVERLAP",
    "STYLE_GRIPPER_TAIL_PROGRESS",
    "STYLE_MIN_RELEASE_OPENING_RAD",
    "STYLE_PLACE_SPLIT_RISE_M",
    "STYLE_PRE_CLOSE_SHARE",
    "STYLE_RELEASE_RISE_M",
    "STYLE_SPLIT_MIN_JOIN_COS",
    "STYLE_SPLIT_RISE_M",
    "MotionStyle",
    "MotionStyleSpec",
    "arc_ease",
    "arc_launch",
    "gripper_closing_path",
    "gripper_ramp_path",
    "jaw_plane_direction",
    "object_pauses",
    "oblique_direction",
    "pause_before",
    "pre_close_hold_s",
    "profile_peak_factor",
    "profile_position",
    "regroup_near_target",
    "release_rise_path",
    "run_styled_chain",
    "sample_motion_style",
    "segment_frames",
    "split_at_rise",
    "styled_move_frames",
    "tilted_lift_offset",
    "transport_arc_targets",
]
