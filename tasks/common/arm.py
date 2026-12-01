"""SO101 机械臂的脚本化控制层：IK、逼近、夹持与分帧推进。

与任务无关，只认识机器人自身的关节、TCP site 和夹爪 pad；抓取目标一律由调用方
以 body 名传入。
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import mujoco
import numpy as np

from tasks.common.cadence import (
    ACTION_HOLD_CONTROL_TICKS,
    BASE_CONTROL_HZ,
    frames,
    physics_steps,
)

SAG_SHIFT_FADE_DEG = 10.0


def sag_shift_weight(arm_rad: np.ndarray) -> np.ndarray:
    """Fade gravity-sag compensation near home (``[..., >=4]`` -> ``[0, 1]``)."""
    from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD

    away = np.abs(
        np.asarray(arm_rad, dtype=float)[..., :4] - ROBOT_INITIAL_QPOS_RAD[:4]
    ).max(axis=-1)
    return np.clip(np.degrees(away) / SAG_SHIFT_FADE_DEG, 0.0, 1.0)

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
REST = np.array([0.0, -1.5707963, 1.5707963, 0.66, 0.0, -1.1])
# Default resolved-rate jog: 2-tick steps at 67 mm/s.
JOG_FRAMES = 2
JOG_STEP_M = 0.004 / 0.060 * JOG_FRAMES / BASE_CONTROL_HZ
GOTO_FRAMES = frames(0.5)
CLOSE_MAX_FRAMES = frames(1.2)
CONTACT_CONFIRM_FRAMES = frames(0.12)
REST_SETTLE_FRAMES = frames(0.6)
# move_chain stops the reference at waypoints where the arm-joint path turns back (more
# than about 100 degrees, e.g. carry end -> lower at cos -0.2 to -0.7); milder corners,
# including near-orthogonal ones such as lift -> wrist roll, keep the continuous stroke.
PATH_STOP_CORNER_COS = -0.15
# Every other knot is passed on a tangent quadratic blend reaching at most this far
# (arm-joint norm) and half of each adjacent segment into both legs: a polyline knot
# turned at speed is a velocity step that the compliant arm shows as jitter.  The blend
# leaves the collision-checked polyline, so a real corner is cut only where the caller's
# check passes; elsewhere the reference keeps the knot.
PATH_BLEND_RAD = 0.10
PATH_BLEND_SAMPLES = 6
# Knots with an arm-joint turn cosine at least this are collinear (nodes inserted on a
# segment, e.g. a gripper ramp): their blend stays on the segment and needs no check.
PATH_COLLINEAR_COS = 1.0 - 1e-9
# Planned corner rounding (``round_corner``): larger cuts first.
CORNER_ROUND_REACH_RAD = (0.35, 0.20, 0.10)
CORNER_ROUND_NODES = 8
# Jaw geoms whose separation is the gripper opening (fixed pad and moving pad).
PAD_REFERENCE_GEOMS = ("fixed_jaw_box4", "moving_jaw_box2")


def _sharp_corners(points: np.ndarray, lengths: np.ndarray) -> set[int]:
    """Knots (indices into ``points``) where consecutive moving segments turn sharply."""
    corners: set[int] = set()
    previous = None
    for index, length in enumerate(lengths):
        if length < 1e-9:
            continue
        direction = (points[index + 1] - points[index]) / length
        if previous is not None and float(direction @ previous) < PATH_STOP_CORNER_COS:
            corners.add(index)
        previous = direction
    return corners


def _blend_knots(
    points: np.ndarray,
    keep: set[int],
    is_clear: Callable[[int, np.ndarray], bool] | None = None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Polyline with interior knots not in ``keep`` replaced by a tangent quadratic
    Bezier; returns the points and the new index of each original knot.

    A collinear knot is always blended.  Any other knot is blended only when
    ``is_clear(knot, curve)`` accepts the curve (start on the incoming segment, end on
    the outgoing one); without ``is_clear`` it stays a polyline corner.
    """
    lengths = np.linalg.norm(np.diff(points[:, :5], axis=0), axis=1)
    result = [points[0]]
    index_map = {0: 0}
    for index in range(1, len(points) - 1):
        before, after = lengths[index - 1], lengths[index]
        corner = points[index]
        curve = None
        if index not in keep and before >= 1e-9 and after >= 1e-9:
            start = corner + min(0.5, PATH_BLEND_RAD / before) * (
                points[index - 1] - corner
            )
            end = corner + min(0.5, PATH_BLEND_RAD / after) * (
                points[index + 1] - corner
            )
            curve = np.array(
                [
                    (1.0 - t) ** 2 * start + 2.0 * t * (1.0 - t) * corner + t**2 * end
                    for t in np.linspace(0.0, 1.0, PATH_BLEND_SAMPLES + 1)
                ]
            )
            turn = float(
                (corner - points[index - 1])[:5] @ (points[index + 1] - corner)[:5]
            ) / (before * after)
            if turn < PATH_COLLINEAR_COS and (
                is_clear is None or not is_clear(index, curve)
            ):
                curve = None
        if curve is None:
            index_map[index] = len(result)
            result.append(corner)
            continue
        index_map[index] = len(result) + PATH_BLEND_SAMPLES // 2
        result.extend(curve)
    index_map[len(points) - 1] = len(result)
    result.append(points[-1])
    return np.vstack(result), index_map


def round_corner(
    before: np.ndarray,
    corner: np.ndarray,
    after: np.ndarray,
    edge_is_clear: Callable[[np.ndarray, np.ndarray], bool],
    reaches: tuple[float, ...] = CORNER_ROUND_REACH_RAD,
    nodes: int = CORNER_ROUND_NODES,
) -> tuple[np.ndarray, ...] | None:
    """Collision-free joint-space quadratic Bezier that cuts the corner at ``corner``.

    The curve leaves the ``before`` leg and joins the ``after`` leg at most ``reach``
    rad from the corner, tangent to both, so the reference passes without a turn-back
    stop; larger cuts are tried first.  The ``before`` leg is the caller's checked
    edge, but ``after`` need not be (e.g. a point further down a checked multi-node
    descent), so the curve and its continuation to ``after`` are checked.
    """
    before, corner, after = (
        np.asarray(q, dtype=float) for q in (before, corner, after)
    )
    for reach in reaches:
        ends = []
        for leg in (before, after):
            length = float(np.linalg.norm((leg - corner)[:5]))
            ends.append(corner + (leg - corner) * min(1.0, reach / max(length, 1e-9)))
        curve = tuple(
            (1.0 - t) ** 2 * ends[0] + 2.0 * t * (1.0 - t) * corner + t**2 * ends[1]
            for t in np.linspace(0.0, 1.0, nodes + 1)
        )
        if all(
            edge_is_clear(first, second)
            for first, second in itertools.pairwise((*curve, after))
        ):
            return curve
    return None


def despike_joint_path(path: list[np.ndarray], passes: int = 3) -> list[np.ndarray]:
    """Replace interior nodes where the arm-joint path turns back by the midpoint of their
    neighbours (endpoints kept).

    Redundant-IK nodes on one straight Cartesian line can jump to another branch for a
    single node; ``move_chain`` would stop at each such spike.  Callers re-check the
    returned path for collisions.
    """
    nodes = [np.asarray(q, dtype=float).copy() for q in path]
    for _ in range(passes):
        changed = False
        for index in range(1, len(nodes) - 1):
            before = nodes[index][:5] - nodes[index - 1][:5]
            after = nodes[index + 1][:5] - nodes[index][:5]
            scale = float(np.linalg.norm(before) * np.linalg.norm(after))
            if scale > 1e-12 and float(before @ after) < PATH_STOP_CORNER_COS * scale:
                nodes[index] = 0.5 * (nodes[index - 1] + nodes[index + 1])
                changed = True
        if not changed:
            break
    return nodes


def smooth_joint_path(
    path: list[np.ndarray], passes: int = 3, weight: float = 0.5
) -> list[np.ndarray]:
    """Laplacian smoothing of interior nodes (endpoints kept).

    Node-by-node IK leaves 20-80 degree kinks between dense free-path nodes (e.g. an
    arc transport); the polyline reference turns them at speed, a velocity step the
    compliant arm shows as jitter.  Callers re-check the returned path for collisions.
    """
    nodes = [np.asarray(q, dtype=float).copy() for q in path]
    for _ in range(passes):
        nodes = [
            nodes[0],
            *(
                (1.0 - weight) * nodes[index]
                + 0.5 * weight * (nodes[index - 1] + nodes[index + 1])
                for index in range(1, len(nodes) - 1)
            ),
            nodes[-1],
        ][: len(nodes)]
    return nodes


@runtime_checkable
class RecorderProtocol(Protocol):
    """Arm 每个控制步回调的录制器契约。

    仓内有多个鸭子类型实现（视频录制、数据集写入、接触诊断等），此前只靠约定维系；
    这里把契约写明。``before_step`` / ``set_stage`` 可选，Arm 只在
    存在时调用。``before_step`` 用于把当前 observation 与即将执行的
    control 配对；``capture`` 仍然在物理推进后调用。
    """

    def capture(self, data: mujoco.MjData) -> None: ...


class Arm:
    def __init__(
        self,
        model,
        data,
        recorder: RecorderProtocol | None = None,
        *,
        action_hold_frames: int = ACTION_HOLD_CONTROL_TICKS,
        gravity_feedforward: bool = False,
    ):
        if action_hold_frames < 1:
            raise ValueError("action_hold_frames must be positive")
        self.m, self.d, self.rec = model, data, recorder
        self.action_hold_frames = int(action_hold_frames)
        self.control_tick_index = 0
        self.last_close_diagnostics = {}
        self.jids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        )
        self.aids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS]
        )
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jids])
        self.tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        cr = model.actuator_ctrlrange[self.aids]
        self.lo, self.hi = cr[:, 0].copy(), cr[:, 1].copy()
        # 编码器之后的被动连杆柔度（so101.xml 的 *_flex，与 lift/elbow/wrist 同轴）。连杆实际
        # 位形 = 舵机角 + 同轴柔度角；模型没有柔度关节时为空。
        flex = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_flex")
            for n in JOINTS
        ]
        self.flex_index = np.array([i for i, j in enumerate(flex) if j >= 0], dtype=int)
        self.flex_qadr = np.array(
            [model.jnt_qposadr[flex[i]] for i in self.flex_index], dtype=int
        )
        self.flex_dadr = np.array(
            [model.jnt_dofadr[flex[i]] for i in self.flex_index], dtype=int
        )
        self._flex_stiffness = np.array(
            [model.jnt_stiffness[flex[i]] for i in self.flex_index]
        )
        self._flex_bias = np.zeros(model.nv)
        self.pad_refs = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in PAD_REFERENCE_GEOMS
        )
        # 软舵机（kp 19）在重力下静态下垂约 1–2.5°，连杆柔度在伸展位形再让 TCP 下垂
        # 1–2 cm。开启后指令按目标位形的静态重力矩同时预偏两者：舵机角停在
        # 目标 + 重力矩 / 柔度刚度（与真机编码器读数同义），连杆实际位形停在规划位形上。
        # 停放时腕部靠在肩部上、重力矩由接触分担，预偏按 real_joints 的同一口径在离 home
        # 10° 内渐隐，回位后的编码器读数与复位初态一致。
        # target 与 pose_qpos 都是连杆实际位形；录制的动作即实际下发值。
        # 运动中再按参考速度预偏阻尼（kv + 关节阻尼）与库仑摩擦，否则 elbow（kp 14、摩擦 0.23）
        # 慢速下降时滞后约 2°，夹爪面按 4 mm 余量下探时会压到物块顶面。
        self.gravity_feedforward = bool(gravity_feedforward)
        self._kp = model.actuator_gainprm[self.aids, 0].copy()
        self._velocity_gain = (
            -model.actuator_biasprm[self.aids, 2] + model.dof_damping[self.dadr]
        ) / self._kp
        self._friction_offset = model.dof_frictionloss[self.dadr] / self._kp
        # 夹持物的重量同样让舵机与连杆下垂（30–60 g 物块在伸展位约 5 mm），由 hold_payload 计入。
        self._gripper_body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
        )
        self._payload: tuple[np.ndarray, float] | None = None
        # (control ticks left, total) while the payload fades out (hold_payload).
        self._payload_fade: tuple[int, int] | None = None
        self._payload_jac = np.zeros((3, model.nv))
        self._ff_data = mujoco.MjData(model) if gravity_feedforward else None
        self._ff_bias = np.zeros(model.nv)
        self._target = data.ctrl[self.aids].copy()
        self.pads = {}
        for tag, bn in (("static", "gripper"), ("moving", "moving_jaw_so101_v1")):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
            self.pads[tag] = [
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] == bid
                and model.geom_contype[g] != 0
                and model.geom_condim[g] == 6
            ]
        self.body_geoms_cache: dict[str, set[int]] = {}

    # ---------------- state helpers
    def qpos(self):
        """Servo (encoder) joint angles; recorded as ``observation.pos_state``."""
        return self.d.qpos[self.qadr].copy()

    def pose_qpos(self):
        """Rigid-model joint angles of the actual link pose: servo + coaxial flex."""
        q = self.qpos()
        q[self.flex_index] += self.d.qpos[self.flex_qadr]
        return q

    def _measured_target_frame(self):
        """Measured joints in the coordinates ``command`` takes as its target."""
        return self.pose_qpos() if self.gravity_feedforward else self.qpos()

    def set_rigid_qpos(self, q) -> None:
        """Write a kinematic arm pose (5 or 6 joints) with the passive flex at 0.

        Planning and collision checks work on rigid geometry; the live flex of the
        current state must not be carried over to another pose.  Caller runs mj_forward.
        """
        q = np.asarray(q, float)
        self.d.qpos[self.qadr[: len(q)]] = q
        self.d.qpos[self.flex_qadr] = 0.0

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    @property
    def target(self) -> np.ndarray:
        """Commanded joint target (rad), before any gravity feedforward."""
        if not self.gravity_feedforward:
            return self.d.ctrl[self.aids].copy()
        return self._target.copy()

    def hold_payload(self, body_name: str | None, fade_frames: int = 0) -> None:
        """Include (or with ``None`` drop) a grasped body's weight in the feedforward.

        Dropping with ``fade_frames`` fades the weight out linearly over that many
        control ticks of commanded motion (the load passes to the support while the
        gripper opens), so the command has no step; a fade under way keeps running.
        Without ``fade_frames`` the weight is dropped at once.
        """
        if body_name is None:
            if fade_frames <= 0:
                self._payload = None
                self._payload_fade = None
            elif self._payload is not None and self._payload_fade is None:
                self._payload_fade = (int(fade_frames), int(fade_frames))
            return
        self._payload_fade = None
        body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        g = self._gripper_body
        rotation = self.d.xmat[g].reshape(3, 3)
        com_local = rotation.T @ (self.d.xipos[body] - self.d.xpos[g])
        self._payload = (com_local, float(self.m.body_subtreemass[body]))

    def gravity_offset(self, q_arm) -> np.ndarray:
        """Command offset (5,) holding the links still at ``q_arm`` against gravity.

        Servo droop ``τ / kp`` plus the coaxial flex ``τ / k_flex``, faded to 0 near home.
        """
        f = self._ff_data
        if f is None:
            return np.zeros(5)
        q_arm = np.asarray(q_arm, float)[:5]
        f.qpos[:] = self.d.qpos
        f.qpos[self.qadr[:5]] = q_arm
        f.qpos[self.flex_qadr] = 0.0
        f.qvel[:] = 0.0
        mujoco.mj_kinematics(self.m, f)
        mujoco.mj_comPos(self.m, f)
        mujoco.mj_rne(self.m, f, 0, self._ff_bias)
        torque = self._ff_bias[self.dadr[:5]].copy()
        if self._payload is not None:
            com_local, mass = self._payload
            g = self._gripper_body
            com = f.xpos[g] + f.xmat[g].reshape(3, 3) @ com_local
            mujoco.mj_jac(self.m, f, self._payload_jac, None, com, g)
            share = 1.0
            if self._payload_fade is not None:
                share = self._payload_fade[0] / self._payload_fade[1]
            torque -= self._payload_jac[:, self.dadr[:5]].T @ (
                share * mass * self.m.opt.gravity
            )
        offset = torque / self._kp[:5]
        offset[self.flex_index] += torque[self.flex_index] / self._flex_stiffness
        return sag_shift_weight(q_arm) * offset

    def static_flex(self, q, model=None, data=None) -> np.ndarray:
        """Flex-joint angles where the links of rigid pose ``q`` rest when only the
        servos are held (the sag ``-τ / k_flex``), faded near home like
        ``gravity_offset``.

        Writes ``q`` with zero flex into ``data`` (default: a private scratch copy of the
        scene); ``model`` may be a copy of the arm's model with other margins.
        """
        if model is None or data is None:
            model, data = self.m, self._scratch_data()
            data.qpos[:] = self.d.qpos
        q = np.asarray(q, float)
        data.qpos[self.qadr[: len(q)]] = q
        data.qpos[self.flex_qadr] = 0.0
        if not self.flex_qadr.size:
            return np.zeros(0)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_rne(model, data, 0, self._flex_bias)
        return (
            -sag_shift_weight(q[:5])
            * self._flex_bias[self.flex_dadr]
            / self._flex_stiffness
        )

    def command(self, q, velocity=None) -> None:
        """Set the 6-joint target and write the matching actuator controls.

        ``velocity`` (rad/s, 6) is the reference speed of the target trajectory; with
        feedforward on it pre-loads the servo damping and friction of the arm joints.
        """
        q = np.asarray(q, float)
        if not self.gravity_feedforward:
            self.d.ctrl[self.aids] = q
            return
        self._target = q.copy()
        ctrl = q.copy()
        ctrl[:5] += self.gravity_offset(q)
        if velocity is not None:
            v = np.asarray(velocity, float)[:5]
            ctrl[:5] += self._velocity_gain[:5] * v + self._friction_offset[
                :5
            ] * np.sign(np.where(np.abs(v) > 1e-4, v, 0.0))
        self.d.ctrl[self.aids] = np.clip(ctrl, self.lo, self.hi)
        if self._payload_fade is not None:
            left, total = self._payload_fade
            left -= self.action_hold_frames
            self._payload_fade = (left, total) if left > 0 else None
            if left <= 0:
                self._payload = None

    def grip_rad(self, pct: float) -> float:
        return self.lo[5] + pct / 100.0 * (self.hi[5] - self.lo[5])

    def body_geoms(self, name: str) -> set[int]:
        if name not in self.body_geoms_cache:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            self.body_geoms_cache[name] = {
                g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == bid
            }
        return self.body_geoms_cache[name]

    def joint_qpos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return float(self.d.qpos[self.m.jnt_qposadr[jid]])

    # ---------------- IK (damped least squares on TCP position [+ approach axis])
    _approach_local: np.ndarray | None = None

    def approach_axis_local(self):
        """Site-frame axis along which the gripper points: direction from the
        wrist (gripper body origin) to the TCP site, expressed in site frame.
        Pose-invariant by construction."""
        if self._approach_local is None:
            saved = (self.d.qpos.copy(), self.d.qvel.copy())
            self.set_rigid_qpos(REST)
            mujoco.mj_forward(self.m, self.d)
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            d_world = self.d.site_xpos[self.tcp] - self.d.xpos[bid]
            d_world = d_world / np.linalg.norm(d_world)
            R = self.d.site_xmat[self.tcp].reshape(3, 3)
            self._approach_local = R.T @ d_world
            self.d.qpos[:], self.d.qvel[:] = saved
            mujoco.mj_forward(self.m, self.d)
        return self._approach_local

    def solve_ik(self, target, start_q, roll, approach=None, w_rot=0.05):
        """Position IK; optionally also align the gripper approach axis with
        world direction `approach` (3-vector)."""
        a_loc = self.approach_axis_local() if approach is not None else None
        saved = (self.d.qpos.copy(), self.d.qvel.copy(), self.d.ctrl.copy())
        q = np.clip(np.asarray(start_q[:5], float), self.lo[:5], self.hi[:5])
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        for _ in range(220):
            self.set_rigid_qpos(q)
            mujoco.mj_forward(self.m, self.d)
            e_p = target - self.d.site_xpos[self.tcp]
            done = np.linalg.norm(e_p) < 0.0015
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.tcp)
            Jp = jacp[:, self.dadr[:5]]
            if approach is not None:
                a_des = np.asarray(approach, float)
                a_des = a_des / np.linalg.norm(a_des)
                R = self.d.site_xmat[self.tcp].reshape(3, 3)
                a_cur = R @ a_loc
                e_r = np.cross(a_cur, a_des)
                done = done and np.linalg.norm(e_r) < 0.05
                skew = np.array(
                    [
                        [0, -a_cur[2], a_cur[1]],
                        [a_cur[2], 0, -a_cur[0]],
                        [-a_cur[1], a_cur[0], 0],
                    ]
                )
                Jr = -skew @ jacr[:, self.dadr[:5]]
                J = np.vstack([Jp, w_rot * Jr])
                err = np.concatenate([e_p, w_rot * e_r])
            else:
                J, err = Jp, e_p
            if done:
                break
            delta = J.T @ np.linalg.solve(J @ J.T + 0.08**2 * np.eye(len(err)), err)
            q = np.clip(q + delta, self.lo[:5], self.hi[:5])
            if approach is None and roll is not None:
                q[4] += 0.2 * (roll - q[4])
            q = np.clip(q, self.lo[:5], self.hi[:5])
        resid = float(np.linalg.norm(target - self.d.site_xpos[self.tcp]))
        self.d.qpos[:], self.d.qvel[:], self.d.ctrl[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return q, resid

    # ---------------- pinch-axis calibration
    def pad_axis(self):
        ps = np.mean([self.d.geom_xpos[g] for g in self.pads["static"]], axis=0)
        pm = np.mean([self.d.geom_xpos[g] for g in self.pads["moving"]], axis=0)
        v = pm - ps
        return v / (np.linalg.norm(v) + 1e-9)

    def roll_for_axis(self, u, arm_q, lo=None, hi=None, headroom=0.0, signed=False):
        """Find wrist_roll aligning the pinch axis with world direction u (3d).

        headroom > 0 prefers (among near-optimal candidates) the roll that
        leaves at least that much travel above the lower ctrl limit — useful
        when the roll must later track a swinging arc downward.
        signed=True aligns the static->moving pad direction with +u (instead
        of either sign), e.g. to guarantee the moving jaw closes from above.
        For unsigned alignment, the two pad orderings are equivalent, so the
        near-optimal candidate closest to the current wrist roll is preferred.
        """
        u = np.asarray(u, float)
        if len(u) == 2:
            u = np.array([u[0], u[1], 0.0])
        u = u / np.linalg.norm(u)
        saved = (self.d.qpos.copy(), self.d.qvel.copy(), self.d.ctrl.copy())
        lo = self.lo[4] if lo is None else lo
        hi = self.hi[4] if hi is None else hi
        cands = []
        for r in np.linspace(lo, hi, 121):
            self.set_rigid_qpos(np.array([*arm_q[:4], r]))
            mujoco.mj_forward(self.m, self.d)
            dot = float(np.dot(self.pad_axis(), u))
            cands.append((r, dot, dot if signed else abs(dot)))
        self.d.qpos[:], self.d.qvel[:], self.d.ctrl[:] = saved
        mujoco.mj_forward(self.m, self.d)
        best_score = max(s for _, _, s in cands)
        ok = [
            (r, dot, s)
            for r, dot, s in cands
            if s > best_score - 0.03 and r - self.lo[4] >= headroom
        ]
        if not ok:
            ok = [(r, dot, s) for r, dot, s in cands if s > best_score - 0.03]
        if signed:
            r, _, s = max(
                ok,
                key=lambda t: t[2] + 0.001 * (t[0] - self.lo[4]),
            )
        else:
            current_roll = float(np.clip(arm_q[4], lo, hi))
            branch_best = []
            for direction in (-1.0, 1.0):
                branch = [
                    candidate for candidate in ok if direction * candidate[1] >= 0.0
                ]
                if branch:
                    branch_best.append(
                        max(
                            branch,
                            key=lambda t: (t[2], -abs(t[0] - current_roll)),
                        )
                    )
            r, _, s = min(
                branch_best,
                key=lambda t: (abs(t[0] - current_roll), -t[2]),
            )
        return r, s

    # ---------------- analytic vertical pose (pitch axes are parallel)
    _chain_cal = None

    def _calibrate_chain(self, pan):
        j = {
            n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("shoulder_lift", "elbow_flex", "wrist_flex")
        }
        saved = (self.d.qpos.copy(), self.d.qvel.copy())

        def fk(q5):
            self.set_rigid_qpos(q5)
            mujoco.mj_forward(self.m, self.d)
            S = self.d.xanchor[j["shoulder_lift"]].copy()
            E = self.d.xanchor[j["elbow_flex"]].copy()
            W = self.d.xanchor[j["wrist_flex"]].copy()
            T = self.d.site_xpos[self.tcp].copy()
            return S, E, W, T

        rho = np.array([np.cos(pan), np.sin(pan), 0.0])

        def ang(v):
            return np.arctan2(v[2], float(np.dot(v, rho)))

        q0 = np.array([pan, 0, 0, 0, 0.0])
        S, E, W, T = fk(q0)
        a1, a2, a3 = ang(E - S), ang(W - E), ang(T - W)
        L1, L2, L3 = (
            np.linalg.norm(E - S),
            np.linalg.norm(W - E),
            np.linalg.norm(T - W),
        )
        eps = 0.1
        s = []
        for k in (1, 2, 3):
            q = q0.copy()
            q[k] = eps
            Sp, Ep, Wp, Tp = fk(q)
            if k == 1:
                s.append(np.sign(ang(Ep - Sp) - a1))
            elif k == 2:
                s.append(np.sign(ang(Wp - Ep) - a2))
            else:
                s.append(np.sign(ang(Tp - Wp) - a3))
        self.d.qpos[:], self.d.qvel[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return {"S": S, "a": (a1, a2, a3), "L": (L1, L2, L3), "s": s, "pan": pan}

    def vertical_pose(self, target):
        """Closed-form arm q (5,) putting the TCP at `target` pointing straight
        down. Returns (q, ok)."""
        t = np.asarray(target, float)
        pan = float(np.arctan2(t[1], t[0]))
        cal = self._calibrate_chain(pan)
        (a1, a2, a3), (L1, L2, L3), (s1, s2, s3) = cal["a"], cal["L"], cal["s"]
        S = cal["S"]
        rho = np.array([np.cos(pan), np.sin(pan), 0.0])
        # wrist target: straight above the TCP by L3
        Wt = t + np.array([0, 0, L3])
        d_pl = np.array([float(np.dot(Wt - S, rho)), Wt[2] - S[2]])
        r2 = float(d_pl @ d_pl)
        c = (r2 - L1**2 - L2**2) / (2 * L1 * L2)
        if abs(c) > 1.0:
            return None, False
        best = None
        for elbow in (+1, -1):
            g = elbow * np.arccos(c)
            th1 = np.arctan2(d_pl[1], d_pl[0]) - np.arctan2(
                L2 * np.sin(g), L1 + L2 * np.cos(g)
            )
            th2 = th1 + g
            alpha = (th1 - a1) / s1
            beta = (th2 - a2 - s1 * alpha) / s2
            gamma = (-np.pi / 2 - a3 - s1 * alpha - s2 * beta) / s3
            if not (
                self.lo[1] - 0.02 <= alpha <= self.hi[1] + 0.02
                and self.lo[2] - 0.02 <= beta <= self.hi[2] + 0.02
            ):
                continue
            q = np.clip(
                np.array([pan, alpha, beta, gamma, 0.0]), self.lo[:5], self.hi[:5]
            )
            tilt = abs(gamma - q[3])  # residual tilt from clamping
            if best is None or tilt < best[1]:
                best = (q, tilt)
        if best is None:
            return None, False
        return best[0], True

    # ---------------- motion
    def step_frames(self, n):
        # A recorder may expose observe_substep when a control tick is too coarse
        # to witness the contacts it audits.
        observe_substep = (
            getattr(self.rec, "observe_substep", None) if self.rec else None
        )
        for _ in range(n):
            if self.rec:
                before_step = getattr(self.rec, "before_step", None)
                if before_step is not None:
                    before_step(self.d)
            for _ in range(physics_steps(self.control_tick_index)):
                mujoco.mj_step(self.m, self.d)
                if observe_substep is not None:
                    observe_substep(self.d)
            if self.rec:
                self.rec.capture(self.d)
            self.control_tick_index += 1

    def align_action_boundary(self) -> int:
        """Hold the current target until the next expert-command boundary."""

        remainder = self.control_tick_index % self.action_hold_frames
        wait_frames = (-remainder) % self.action_hold_frames
        if wait_frames:
            self.step_frames(wait_frames)
        return wait_frames

    def move_ctrl(self, target_ctrl, frames):
        if frames < 1:
            raise ValueError("frames must be positive")
        hold = self.action_hold_frames
        if frames % hold:
            raise ValueError("frames must be divisible by action_hold_frames")
        self.align_action_boundary()
        start = self.target
        target = np.clip(target_ctrl, self.lo, self.hi)
        velocity = (target - start) * BASE_CONTROL_HZ / frames
        for elapsed in range(hold, frames + 1, hold):
            a = elapsed / frames
            self.command((1 - a) * start + a * target, velocity)
            self.step_frames(hold)
        if self.gravity_feedforward:
            # The reference stops here: drop the damping/friction preload for the next tick.
            self.command(target)

    def move_path(self, waypoints, frames, profile="min_jerk", blend_is_clear=None):
        """Follow joint waypoints from the current target under one time law.

        The path is parametrized by arm-joint arc length (the gripper rides on the same
        parameter; a gripper-only path uses the gripper travel) and ``profile`` gives
        s(t) (``tasks.common.motion_style``).  The velocity feedforward gets each tick's
        reference speed and is dropped when the reference stops.  ``blend_is_clear`` is
        ``move_chain``'s corner check.
        """
        self.move_chain([(waypoints, frames, profile)], blend_is_clear=blend_is_clear)

    def move_chain(self, moves, overlap=0.0, on_enter=None, blend_is_clear=None):
        """Run consecutive moves as overlapping submovements along their joint paths.

        ``moves`` is a list of ``(waypoints, frames, profile)``.  Move ``i + 1`` starts
        when move ``i`` has used ``1 - overlap`` of its frames, and the arc-length
        progress of all moves is summed (human submovement superposition), so the
        reference never stops at a junction while the geometric path follows the
        concatenated waypoints.  ``on_enter(i)`` fires when the reference reaches the
        start of move ``i``'s path.

        At a turn-back (arm-joint turn cosine below ``PATH_STOP_CORNER_COS``, e.g.
        carry end → lower) the move is split there with frames shared by length and no
        overlap: the reference passes the waypoint exactly and comes to rest instead of
        reversing a joint at speed (a velocity-feedforward step).  Every other interior
        waypoint is passed on a tangent blend (``PATH_BLEND_RAD``) instead of a polyline
        corner, so the reference velocity turns over several frames.  The blend leaves
        the waypoint polyline the caller checked: a knot that is not collinear is blended
        only when ``blend_is_clear(moves, curve)`` accepts the curve, where ``moves`` are
        the indices of the moves it runs on (two at a junction) and ``curve`` its
        ``(n, 6)`` joint nodes; without the check such knots stay polyline corners.
        """
        from tasks.common.motion_style import profile_position

        if not moves:
            return
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        hold = self.action_hold_frames
        for _, count, _ in moves:
            if count < 1:
                raise ValueError("frames must be positive")
            if count % hold:
                raise ValueError("frames must be divisible by action_hold_frames")
        self.align_action_boundary()
        points = [self.target.copy()]
        bounds = []
        for waypoints, _, _ in moves:
            first = len(points) - 1
            points.extend(
                np.clip(np.asarray(w, float), self.lo, self.hi) for w in waypoints
            )
            bounds.append((first, len(points) - 1))
        points = np.vstack(points)
        lengths = np.linalg.norm(np.diff(points[:, :5], axis=0), axis=1)
        move_lengths = [float(lengths[a:b].sum()) for a, b in bounds]
        corners: set[int] = set()
        if lengths.sum() < 1e-9:
            if len(moves) > 1:
                raise ValueError(
                    "a chain needs arm motion; run gripper-only moves alone"
                )
            lengths = np.abs(np.diff(points[:, 5]))
            move_lengths = [float(lengths.sum())]
        elif len(moves) > 1 and min(move_lengths) < 1e-9:
            raise ValueError("every chained move needs arm motion")
        else:
            corners = _sharp_corners(points[:, :5], lengths)
            check = None
            if blend_is_clear is not None:

                def check(knot: int, curve: np.ndarray) -> bool:
                    owners = tuple(
                        index
                        for index, (a, b) in enumerate(bounds)
                        if a < knot <= b or a <= knot < b
                    )
                    return bool(blend_is_clear(owners, curve))

            points, index_map = _blend_knots(points, corners, check)
            bounds = [(index_map[a], index_map[b]) for a, b in bounds]
            corners = {index_map[k] for k in corners}
            lengths = np.linalg.norm(np.diff(points[:, :5], axis=0), axis=1)
            move_lengths = [float(lengths[a:b].sum()) for a, b in bounds]
        total = float(lengths.sum())
        knots = np.concatenate(([0.0], np.cumsum(lengths))) / max(total, 1e-12)
        entries = np.concatenate(
            ([0.0], np.cumsum(move_lengths)[:-1] / max(total, 1e-12))
        )
        # Pieces (weight, start frame, frames, profile): moves split at sharp corners.
        pieces = []
        frame = 0
        for index, ((a, b), (_, count, profile)) in enumerate(
            zip(bounds, moves, strict=True)
        ):
            if index > 0 and a not in corners:
                frame -= max(0, round(overlap * moves[index - 1][1] / hold) * hold)
                frame = max(frame, pieces[-1][1] + hold)
            cuts = [a, *sorted(k for k in corners if a < k < b), b]
            cumulative = np.concatenate(([0.0], np.cumsum(lengths[a:b])))
            done = 0
            for lo_knot, hi_knot in itertools.pairwise(cuts):
                share = cumulative[hi_knot - a] / max(move_lengths[index], 1e-12)
                end = max(done + hold, round(share * count / hold) * hold)
                pieces.append(
                    (
                        float(lengths[lo_knot:hi_knot].sum()) / max(total, 1e-12),
                        frame + done,
                        end - done,
                        profile,
                    )
                )
                done = end
            frame += done
        end_frame = max(start + count for _, start, count, _ in pieces)

        def reference(s: float) -> np.ndarray:
            if total < 1e-12:
                return points[-1].copy()
            i = int(
                np.clip(
                    np.searchsorted(knots, s, side="right") - 1, 0, len(lengths) - 1
                )
            )
            span = knots[i + 1] - knots[i]
            a = 0.0 if span <= 0.0 else (s - knots[i]) / span
            return (1.0 - a) * points[i] + a * points[i + 1]

        entered = 0
        if on_enter is not None:
            on_enter(0)
        previous = points[0]
        for elapsed in range(hold, end_frame + 1, hold):
            s = 0.0
            for weight, start, count, profile in pieces:
                tau = min(max((elapsed - start) / count, 0.0), 1.0)
                s += weight * float(profile_position(profile, tau))
            s = min(s, 1.0)
            while (
                on_enter is not None
                and entered + 1 < len(moves)
                and s >= entries[entered + 1] - 1e-12
            ):
                entered += 1
                on_enter(entered)
            q = reference(s)
            self.command(q, (q - previous) * BASE_CONTROL_HZ / hold)
            self.step_frames(hold)
            previous = q
        if self.gravity_feedforward:
            self.command(points[-1])

    def hold_frames(self, frames: int) -> None:
        """Keep the current target for ``frames`` ticks (recorded idle or pause)."""
        if frames > 0:
            self.command(self.target)
            self.step_frames(frames)

    def _scratch_data(self) -> mujoco.MjData:
        if getattr(self, "_fk_data", None) is None:
            self._fk_data = mujoco.MjData(self.m)
        return self._fk_data

    def pad_span_m(self, grip_pct: float) -> float:
        """Fixed-to-moving pad distance at gripper opening ``grip_pct`` (no effect on
        the simulation state)."""
        f = self._scratch_data()
        f.qpos[:] = self.d.qpos
        f.qpos[self.qadr[5]] = self.grip_rad(grip_pct)
        mujoco.mj_kinematics(self.m, f)
        return float(
            np.linalg.norm(
                f.geom_xpos[self.pad_refs[1]] - f.geom_xpos[self.pad_refs[0]]
            )
        )

    def rigid_tcp(self, q_arm) -> np.ndarray:
        """TCP position of a rigid arm pose (no effect on the simulation state)."""
        f = self._scratch_data()
        f.qpos[:] = self.d.qpos
        f.qpos[self.qadr[:5]] = np.asarray(q_arm, float)[:5]
        f.qpos[self.flex_qadr] = 0.0
        mujoco.mj_kinematics(self.m, f)
        return f.site_xpos[self.tcp].copy()

    def encoder_tcp(self, q_arm) -> np.ndarray:
        """Rigid-model TCP of the servo (encoder) angles that hold the links at rigid
        pose ``q_arm``: the links sag ``static_flex`` past the encoders, so this is
        where FK of the recorded state puts the TCP (the frame of the real-robot
        statistics), above the physical one."""
        q = np.asarray(q_arm, float)[:5].copy()
        if self.flex_qadr.size:
            q[self.flex_index] -= self.static_flex(q)
        return self.rigid_tcp(q)

    def _approach_err(self, q_arm, approach):
        saved = (self.d.qpos.copy(), self.d.qvel.copy())
        self.set_rigid_qpos(q_arm)
        mujoco.mj_forward(self.m, self.d)
        a = self.d.site_xmat[self.tcp].reshape(3, 3) @ self.approach_axis_local()
        u = np.asarray(approach, float)
        u = u / np.linalg.norm(u)
        err = float(np.arccos(np.clip(np.dot(a, u), -1, 1)))
        self.d.qpos[:], self.d.qvel[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return err

    def goto(
        self, pos, roll, grip_pct=None, frames=GOTO_FRAMES, approach=None, w_rot=0.05
    ):
        q0 = self.target
        target = np.asarray(pos, float)
        # multi-seed IK: current pose, rest pose, and a stretched-reach seed.
        # Rank by position residual + (if constrained) approach-angle error.
        best_q, best_r, best_score = None, np.inf, np.inf
        seeds = [
            q0,
            REST,
            np.array([np.arctan2(target[1], target[0]), -0.4, 0.6, 0.5, 0.0, q0[5]]),
        ]
        for seed in seeds:
            q_arm, resid = self.solve_ik(
                target, seed, roll, approach=approach, w_rot=w_rot
            )
            score = resid
            if approach is not None:
                score = resid + 0.06 * self._approach_err(q_arm, approach)
            if score < best_score:
                best_q, best_r, best_score = q_arm, resid, score
        if roll is not None:
            best_q[4] = np.clip(roll, self.lo[4], self.hi[4])
        grip = q0[5] if grip_pct is None else self.grip_rad(grip_pct)
        self.move_ctrl(np.array([*best_q, grip]), frames)
        return best_r

    def jog(self, direction, dist_m, step_m=JOG_STEP_M, frames=JOG_FRAMES):
        """Resolved-rate TCP translation: incremental Jacobian steps applied
        from the measured pose.  Unlike goto(), this can never jump to a
        different IK branch, so it is safe next to obstacles and from strained
        joint-limit configurations where full IK compromises unpredictably."""
        direction = np.asarray(direction, float)
        direction = direction / np.linalg.norm(direction)
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        n = max(1, round(dist_m / step_m))
        for _ in range(n):
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.tcp)
            Jp = jacp[:, self.dadr[:5]]
            dx = (dist_m / n) * direction
            dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 0.02**2 * np.eye(3), dx)
            q_cmd = np.clip(
                self._measured_target_frame()[:5] + dq, self.lo[:5], self.hi[:5]
            )
            grip = self.target[5]
            self.move_ctrl(np.array([*q_cmd, grip]), frames)

    def close_until_contact(
        self,
        target_bodies,
        min_pct=1.0,
        start_pct=None,
        squeeze_pct=1.5,
        max_frames=CLOSE_MAX_FRAMES,
        *,
        static_contact_geoms=None,
        moving_contact_geoms=None,
        pinch_axis=None,
        minimum_contact_force_n=0.05,
        minimum_normal_alignment=0.0,
        arm_target_qpos=None,
        arm_target_grip_pct=None,
        close_step_pct=None,
        contact_confirm_frames=CONTACT_CONFIRM_FRAMES,
    ):
        tgeoms = set()
        for b in target_bodies:
            tgeoms |= self.body_geoms(b)
        static_geoms = (
            set(self.pads["static"])
            if static_contact_geoms is None
            else set(static_contact_geoms)
        )
        moving_geoms = (
            set(self.pads["moving"])
            if moving_contact_geoms is None
            else set(moving_contact_geoms)
        )
        axis = None
        if pinch_axis is not None:
            axis = np.asarray(pinch_axis, dtype=float)
            axis /= np.linalg.norm(axis)
        cur = self.target[5]
        cur_pct = (cur - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100
        if start_pct is None:
            start_pct = cur_pct
        start_arm_qpos = self._measured_target_frame()[:5]
        target_arm_qpos = None
        if arm_target_qpos is not None:
            target_arm_qpos = np.asarray(arm_target_qpos, dtype=float)
            if target_arm_qpos.shape != (5,) or not np.all(
                np.isfinite(target_arm_qpos)
            ):
                raise ValueError("arm_target_qpos must contain five finite joints")
            target_arm_qpos = np.clip(
                target_arm_qpos,
                self.lo[:5],
                self.hi[:5],
            )
        elif arm_target_grip_pct is not None:
            raise ValueError("arm_target_grip_pct requires arm_target_qpos")
        target_grip_pct = (
            float(min_pct)
            if arm_target_grip_pct is None
            else float(arm_target_grip_pct)
        )
        close_range_pct = float(start_pct - target_grip_pct)
        if target_arm_qpos is not None and (
            not np.isfinite(target_grip_pct)
            or target_grip_pct < min_pct
            or close_range_pct <= 0.0
        ):
            raise ValueError(
                "arm_target_grip_pct must be finite and within [min_pct, start_pct)"
            )

        def command_close(close_pct):
            q = self.target
            if target_arm_qpos is not None:
                progress = np.clip(
                    (float(start_pct) - float(close_pct)) / close_range_pct,
                    0.0,
                    1.0,
                )
                q[:5] = (1.0 - progress) * start_arm_qpos + progress * target_arm_qpos
            q[5] = self.grip_rad(close_pct)
            self.command(q)

        pct = start_pct
        fbuf = np.zeros(6)
        hold = getattr(self, "action_hold_frames", 1)
        if max_frames < 1 or max_frames % hold:
            raise ValueError(
                "max_frames must be a positive multiple of action_hold_frames"
            )
        if close_step_pct is None:
            # 60 %/s of jaw travel.
            close_step_pct = 60.0 / BASE_CONTROL_HZ * hold
        if not np.isfinite(close_step_pct) or close_step_pct <= 0.0:
            raise ValueError("close_step_pct must be finite and positive")
        if contact_confirm_frames < 1 or contact_confirm_frames % hold:
            raise ValueError(
                "contact_confirm_frames must be a positive multiple of "
                "action_hold_frames"
            )

        def both_pads_contact():
            hit_s = hit_m = False
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                pair = {c.geom1, c.geom2}
                if not (pair & tgeoms):
                    continue
                if (
                    axis is not None
                    and abs(float(np.dot(np.asarray(c.frame[:3]), axis)))
                    < minimum_normal_alignment
                ):
                    continue
                mujoco.mj_contactForce(self.m, self.d, i, fbuf)
                if abs(fbuf[0]) < minimum_contact_force_n:
                    continue
                if pair & static_geoms:
                    hit_s = True
                if pair & moving_geoms:
                    hit_m = True
            return hit_s and hit_m

        confirm_ticks = contact_confirm_frames // hold
        consecutive_contact_ticks = 0
        squeeze_applied = False
        first_contact_tick = None
        self.last_close_diagnostics = {
            "success": False,
            "maximum_ticks": max_frames // hold,
            "ticks_used": 0,
            "first_contact_tick": None,
            "required_consecutive_contact_ticks": confirm_ticks,
            "confirmed_contact_ticks": 0,
        }
        self.align_action_boundary()
        for tick_index in range(max_frames // hold):
            if both_pads_contact():
                if first_contact_tick is None:
                    first_contact_tick = tick_index
                if not squeeze_applied:
                    pct = max(pct - squeeze_pct, min_pct)
                    command_close(pct)
                    squeeze_applied = True
                self.step_frames(hold)
                if both_pads_contact():
                    consecutive_contact_ticks += 1
                    if consecutive_contact_ticks >= confirm_ticks:
                        self.last_close_diagnostics = {
                            "success": True,
                            "maximum_ticks": max_frames // hold,
                            "ticks_used": tick_index + 1,
                            "first_contact_tick": first_contact_tick,
                            "required_consecutive_contact_ticks": confirm_ticks,
                            "confirmed_contact_ticks": consecutive_contact_ticks,
                        }
                        return True
                else:
                    consecutive_contact_ticks = 0
                    squeeze_applied = False
                continue
            consecutive_contact_ticks = 0
            squeeze_applied = False
            pct = max(pct - close_step_pct, min_pct)
            command_close(pct)
            self.step_frames(hold)
        self.last_close_diagnostics["ticks_used"] = max_frames // hold
        self.last_close_diagnostics["first_contact_tick"] = first_contact_tick
        self.last_close_diagnostics["confirmed_contact_ticks"] = (
            consecutive_contact_ticks
        )
        return False

    def init_rest(self, settle=REST_SETTLE_FRAMES, pose=None):
        pose = REST if pose is None else np.asarray(pose, float)
        self.set_rigid_qpos(pose)
        mujoco.mj_forward(self.m, self.d)
        self.command(np.clip(pose, self.lo, self.hi))
        self.step_frames(settle)
