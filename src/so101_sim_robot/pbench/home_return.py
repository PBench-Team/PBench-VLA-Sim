"""PBench runner auto-home: open, retreat, planned transit, hold.

After a timed-out prompt the runner has to bring the arm back to ``ROBOT_INITIAL_QPOS_RAD`` from wherever
the policy left it, often with the gripper hooked on a door, wedged in a drawer or holding an object.
A straight joint interpolation drags the jaws through whatever is in the way.  This module instead:

1. ``open``: hold the arm where it is (the policy's last command may be pushing into a surface, so
   the target is the measured pose, not that command) and ramp the gripper open to release what it
   holds.  Opening stops early when the moving jaw starts touching a body it was not touching, so it
   does not shove a neighbouring object aside.
2. ``retreat``: move the TCP 2-8 cm along an escape direction (contact normals + up + toward the base,
   then fallbacks), orientation held, by damped-least-squares joint rates, until no robot-environment
   contact remains.  A direction whose measured TCP falls too far behind its command is abandoned.
3. ``transit``: plan a joint path to home on a frozen copy of the scene with an inflated
   robot-environment margin and exact self-collision.  The gripper closes at the retreat pose when
   that is collision free (smallest jaw for the transit), otherwise at home.  Candidate routes are
   tried first (direct, shoulder-lift first, wrist last); a fixed-seed RRT-Connect with shortcutting
   covers the rest.  If execution is blocked the
   module retreats and replans, at most ``MAX_REPLANS`` times.
4. ``hold``: ramp the target to home (still rate limited when a blocked transit left the arm short)
   until the ``HomeTracker`` hold is met or the follow limit expires.

Every phase commands joint targets plus gravity feed-forward (see ``_Executor``).  Arm joint targets
move at most ``ARM_RATE_RAD_S``; gripper-only opening and closing at ``GRIP_RATE_RAD_S``.  Everything
is deterministic for a given state.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import mujoco
import numpy as np

from so101_sim_robot.simulation.control import (
    advance_physics,
    frames_for_25hz_duration,
    physics_steps_per_action,
)

from .scoring import (
    AUTO_HOME_FOLLOW_FRAMES,
    HOME_HOLD_FRAMES,
    HomeTracker,
    smoothstep_commands,
)

AUTO_HOME_STRATEGY = "open_retreat_plan_v1"
GRIP_OPEN_RAD = math.radians(35.0)
# Twice the joint_withdrawal rate: on settled push-into-door/box stalls this cuts the return by a
# third, with the arm at most 3.4 deg behind its target (blocked counts from 8.6 deg).
ARM_RATE_RAD_S = 1.0
GRIP_RATE_RAD_S = 1.5
OPEN_MAX_FRAMES = 25  # 25 Hz frames
RETREAT_SPEED_M_S = 0.05
RETREAT_MIN_M = 0.02
RETREAT_MAX_M = 0.08
RETREAT_MAX_LAG_M = 0.015
RETREAT_CLEAR_FRAMES = 4  # 25 Hz frames
ROT_WEIGHT_M = 0.3
DLS_DAMPING = 0.05
PLAN_MARGIN_M = 0.008
PLAN_CLEARANCE_M = 0.004
EDGE_RESOLUTION_RAD = 0.02
RRT_STEP_RAD = 0.15
RRT_MAX_ITERATIONS = 3000
SHORTCUT_ATTEMPTS = 120
BLOCKED_ERROR_RAD = 0.15
BLOCKED_FRAMES = 10  # 25 Hz frames
MAX_REPLANS = 2



class _Executor:
    """One control frame per joint target: feed-forward, clip, step physics, capture, track home.

    The soft servos (kp 19) sag about 1 degree under gravity.  The actuator target is the joint target
    plus ``qfrc_bias / kp``, so holding the measured pose keeps the arm there instead of letting it
    drop onto whatever is below, and planned paths are tracked instead of undercut.
    """

    def __init__(self, scene, home, tracker, control_hz, start_tick, capture, on_command, step):
        self.scene, self.home, self.tracker = scene, home, tracker
        self.control_hz, self.start_tick = control_hz, start_tick
        self.capture, self.on_command, self.step = capture, on_command, step
        self.frames = 0
        aids = scene.arm.aids
        self.ff_gain = 1.0 / (scene.model.actuator_gainprm[aids, 0] * scene.model.actuator_gear[aids, 0])
        self.ff_limit = scene.model.actuator_forcerange[aids, 1] * self.ff_gain
        self.target: np.ndarray | None = None
        self.max_step = 0.0
        self.max_rebase = 0.0

    def rebase(self, grip: float) -> np.ndarray:
        """Move the target to the measured arm pose: unloads whatever the arm is pressing on.

        Not a motion, so it is recorded apart from the rate-limited steps.
        """
        target = np.r_[self.scene.arm.qpos()[:5], grip]
        if self.target is not None:
            self.max_rebase = max(self.max_rebase, float(np.max(np.abs(target - self.target))))
        self.target = target
        return target.copy()

    def command(self, target: np.ndarray) -> None:
        scene = self.scene
        lo, hi = scene.arm.lo, scene.arm.hi
        target = np.clip(np.asarray(target, dtype=np.float64), lo, hi)
        if self.target is not None:
            self.max_step = max(self.max_step, float(np.max(np.abs(target - self.target))))
        self.target = target
        gravity = scene.data.qfrc_bias[scene.arm.dadr] * self.ff_gain
        ctrl = np.clip(target + np.clip(gravity, -self.ff_limit, self.ff_limit), lo, hi)
        scene.data.ctrl[scene.arm.aids] = ctrl
        if self.on_command is not None:
            self.on_command(ctrl.copy())
        steps = physics_steps_per_action(self.control_hz, self.start_tick + self.frames)
        if self.step is None:
            advance_physics(scene.model, scene.data, steps)
        else:
            self.step(steps)
        self.frames += 1
        if self.capture is not None:
            self.capture()
        self.tracker.observe(scene.arm.qpos(), self.home)


def _robot_env_contacts(scene) -> list[tuple[Any, float]]:
    """(contact, sign) for robot-environment contacts; ``sign * normal`` points toward the robot."""
    robot = scene._robot_geoms()
    out = []
    for contact in scene.data.contact[: scene.data.ncon]:
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if (g1 in robot) != (g2 in robot):
            out.append((contact, 1.0 if g2 in robot else -1.0))
    return out


def _open(ex: _Executor, grip_open_rad: float, grip_delta: float) -> tuple[float, dict[str, Any]]:
    scene, arm = ex.scene, ex.scene.arm
    q0 = arm.qpos()
    target = max(float(q0[5]), float(grip_open_rad))
    jaw = arm.body_geoms("moving_jaw_so101_v1")

    def jaw_bodies() -> set[int]:
        return {
            int(scene.model.geom_bodyid[int(c.geom2 if int(c.geom1) in jaw else c.geom1)])
            for c, _ in _robot_env_contacts(scene)
            if int(c.geom1) in jaw or int(c.geom2) in jaw
        }

    initial = jaw_bodies()
    begin, grip, stopped = ex.frames, float(q0[5]), False
    for _ in range(frames_for_25hz_duration(OPEN_MAX_FRAMES, ex.control_hz)):
        grip = min(target, grip + grip_delta)
        ex.command(np.r_[q0[:5], grip])
        if jaw_bodies() - initial:
            stopped = True
            break
        if grip >= target and abs(arm.qpos()[5] - target) < 0.05:
            break
    held = float(arm.qpos()[5]) if stopped else grip
    return held, {
        "phase": "open",
        "frames": ex.frames - begin,
        "grip_rad": float(arm.qpos()[5]),
        "stopped_by_contact": stopped,
    }


def _retreat_directions(scene) -> list[np.ndarray]:
    d, arm = scene.data, scene.arm
    tcp = d.site_xpos[arm.tcp]
    back = d.xpos[scene.model.body("base").id] - tcp
    back[2] = 0.0
    back = back / (np.linalg.norm(back) + 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    normal = np.zeros(3)
    for contact, sign in _robot_env_contacts(scene):
        normal += sign * contact.frame[:3] * max(-contact.dist, 1e-4)
    directions = []
    if np.linalg.norm(normal) > 0:
        n = normal / np.linalg.norm(normal)
        directions += [up + back + n, n]
    directions += [up + back, up, back]
    # back vanishes with the TCP above the base, and n can cancel up + back; ``up`` always survives.
    return [v / np.linalg.norm(v) for v in directions if np.linalg.norm(v) > 1e-6]


def _retreat(ex: _Executor, grip: float, max_delta: float) -> dict[str, Any]:
    scene = ex.scene
    m, d, arm = scene.model, scene.data, scene.arm
    scratch = mujoco.MjData(m)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    step_m = RETREAT_SPEED_M_S / ex.control_hz
    clear_need = frames_for_25hz_duration(RETREAT_CLEAR_FRAMES, ex.control_hz)
    extra = frames_for_25hz_duration(RETREAT_CLEAR_FRAMES * 4, ex.control_hz)
    begin, tried = ex.frames, []
    for direction in _retreat_directions(scene):
        q_cmd = ex.rebase(grip)[:5]
        p0 = d.site_xpos[arm.tcp].copy()
        R0 = d.site_xmat[arm.tcp].reshape(3, 3).copy()
        commanded, moved, clear, outcome = 0.0, 0.0, 0, "max_distance"
        for _ in range(int(RETREAT_MAX_M / step_m) + extra):
            commanded = min(commanded + step_m, RETREAT_MAX_M)
            # The live flex stays: the retreat moves a few centimetres from the measured pose.
            scratch.qpos[:] = d.qpos
            scratch.qpos[arm.qadr[:5]] = q_cmd
            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            mujoco.mj_jacSite(m, scratch, jacp, jacr, arm.tcp)
            R = scratch.site_xmat[arm.tcp].reshape(3, 3)
            e_p = p0 + commanded * direction - scratch.site_xpos[arm.tcp]
            e_r = 0.5 * sum(np.cross(R[:, i], R0[:, i]) for i in range(3))
            J = np.vstack([jacp[:, arm.dadr[:5]], ROT_WEIGHT_M * jacr[:, arm.dadr[:5]]])
            err = np.concatenate([e_p, ROT_WEIGHT_M * e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + DLS_DAMPING**2 * np.eye(6), err)
            q_cmd = np.clip(q_cmd + np.clip(dq, -max_delta, max_delta), arm.lo[:5], arm.hi[:5])
            ex.command(np.r_[q_cmd, grip])
            moved = float(np.dot(d.site_xpos[arm.tcp] - p0, direction))
            clear = 0 if any(c.dist < 0 for c, _ in _robot_env_contacts(scene)) else clear + 1
            if moved >= RETREAT_MIN_M and clear >= clear_need:
                outcome = "clear"
                break
            if commanded - moved > RETREAT_MAX_LAG_M:
                outcome = "blocked"
                break
        tried.append({"direction": direction.tolist(), "moved_m": moved, "outcome": outcome})
        if outcome == "clear":
            break
        if outcome == "blocked":
            # Unload before the next direction: command where the arm actually is.
            for _ in range(frames_for_25hz_duration(3, ex.control_hz)):
                ex.command(ex.rebase(grip))
    return {
        "phase": "retreat",
        "frames": ex.frames - begin,
        "success": tried[-1]["outcome"] == "clear",
        "tried": tried,
    }


class _Planner:
    """Robot-environment and robot-self distances on a frozen copy of the scene.

    Robot-environment contacts are detected out to ``PLAN_MARGIN_M``: the environment geoms (dynamic
    contacts take the larger geom margin) and the explicit pairs with a moving robot geom (pairs ignore
    geom margins; door, shell and box-wall contacts are all pairs) get that margin.  The fixed base
    overlaps the table by construction and is ignored there.  Robot geoms keep the simulation's
    margin 0, so self-collision is exact: inflated box pairs report centimetre penetrations that are
    not there, while at margin 0 the wrist and gripper meet the shoulder where the dynamics do
    (wrist about 72 degrees at home, inside the joint range).

    The links sag on the passive ``*_flex`` joints behind the encoders, and the feed-forward only
    holds the servos.  A checked pose therefore gets the quasi-static flex of that pose
    (``Arm.static_flex``: ``-bias / k_flex``, faded near home where the wrist rests on the
    shoulder), never the live flex of the state the copy was taken from.
    """

    def __init__(self, scene):
        self.model = m = scene.model.__copy__()
        base = m.body("base").id
        geoms = scene._robot_geoms()
        self.robot = {g for g in geoms if int(m.geom_bodyid[g]) != base}
        self.fixed = geoms - self.robot
        env = np.array([g for g in range(m.ngeom) if g not in geoms], dtype=int)
        m.geom_margin[env] = np.maximum(m.geom_margin[env], PLAN_MARGIN_M)
        for i in range(m.npair):
            if {int(m.pair_geom1[i]), int(m.pair_geom2[i])} & self.robot:
                m.pair_margin[i] = max(m.pair_margin[i], PLAN_MARGIN_M)
        self.data = mujoco.MjData(m)
        self.data.qpos[:] = scene.data.qpos
        self.arm = scene.arm
        self.qadr = scene.arm.qadr
        self.lo, self.hi = scene.arm.lo, scene.arm.hi
        self.threshold = PLAN_CLEARANCE_M
        self.self_threshold = 0.0
        self.checks = 0

    def clearance(self, q) -> tuple[float, float]:
        """(robot-environment, robot-self) distance, ``PLAN_MARGIN_M`` when nothing is that close."""
        self.data.qpos[self.arm.flex_qadr] = self.arm.static_flex(q, self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        self.checks += 1
        env = own = PLAN_MARGIN_M
        for c in self.data.contact[: self.data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.robot or g2 in self.robot:
                if {g1, g2} <= self.robot | self.fixed:
                    own = min(own, float(c.dist))
                elif not {g1, g2} & self.fixed:
                    env = min(env, float(c.dist))
        return env, own

    def relax(self, env: float, own: float) -> None:
        """Ends already closer than the required clearance may stay at their own distance."""
        self.threshold = min(self.threshold, env - 0.0005)
        self.self_threshold = min(self.self_threshold, own - 0.0005)

    def valid(self, q) -> bool:
        env, own = self.clearance(q)
        return env >= self.threshold and own >= self.self_threshold

    def edge_valid(self, a, b) -> bool:
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / EDGE_RESOLUTION_RAD))
        return all(self.valid(a + (b - a) * (k / n)) for k in range(1, n + 1))

    def path_valid(self, path) -> bool:
        return all(self.edge_valid(a, b) for a, b in pairwise(path))

    def rrt_connect(self, start, goal, rng) -> list[np.ndarray] | None:
        """Arm-joint RRT-Connect from ``start`` to ``goal`` (same gripper value)."""
        grip = float(start[5])
        trees = [[start[:5].copy()], [goal[:5].copy()]]
        parents = [[-1], [-1]]

        def extend(tree, parent, target):
            near = int(np.argmin([np.max(np.abs(node - target)) for node in tree]))
            delta = target - tree[near]
            dist = float(np.max(np.abs(delta)))
            new = target if dist <= RRT_STEP_RAD else tree[near] + delta * (RRT_STEP_RAD / dist)
            if not self.edge_valid(np.r_[tree[near], grip], np.r_[new, grip]):
                return None
            tree.append(new)
            parent.append(near)
            return len(tree) - 1

        def trace(tree, parent, index):
            out = []
            while index >= 0:
                out.append(tree[index])
                index = parent[index]
            return out

        a, b = 0, 1
        for _ in range(RRT_MAX_ITERATIONS):
            new = extend(trees[a], parents[a], rng.uniform(self.lo[:5], self.hi[:5]))
            if new is not None:
                target = trees[a][new]
                while (reached := extend(trees[b], parents[b], target)) is not None:
                    if np.max(np.abs(trees[b][reached] - target)) < 1e-9:
                        from_a = trace(trees[a], parents[a], new)
                        from_b = trace(trees[b], parents[b], reached)
                        path = from_a[::-1] + from_b[1:] if a == 0 else from_b[::-1] + from_a[1:]
                        return [np.r_[q, grip] for q in path]
            a, b = b, a
        return None

    def shortcut(self, path, rng) -> list[np.ndarray]:
        path = list(path)
        for _ in range(SHORTCUT_ATTEMPTS):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i >= 2 and self.edge_valid(path[i], path[j]):
                path = path[: i + 1] + path[j:]
        return path


def _plan(scene, start, home, seed) -> tuple[list[np.ndarray] | None, dict[str, Any]]:
    planner = _Planner(scene)
    start_clearance, start_self = planner.clearance(start)
    closed_start = np.r_[start[:5], home[5]]
    planner.relax(start_clearance, start_self)
    close_first = planner.edge_valid(start, closed_start)
    grip = home[5] if close_first else start[5]
    head = [start, closed_start] if close_first else [start]
    home_route = np.r_[home[:5], grip]
    tail = [home_route] if close_first else [home_route, home]
    # Closing at home may pass near objects parked by the base; the whole closing counts.
    n_close = 1 if close_first else max(1, math.ceil(abs(start[5] - home[5]) / EDGE_RESOLUTION_RAD))
    home_env, home_self = zip(
        *(planner.clearance(home_route + (home - home_route) * (k / n_close)) for k in range(n_close + 1))
    )
    home_clearance, home_self_clearance = min(home_env), min(home_self)
    planner.relax(home_clearance, home_self_clearance)
    s = head[-1]
    info: dict[str, Any] = {
        "start_clearance_m": start_clearance,
        "home_clearance_m": home_clearance,
        "threshold_m": planner.threshold,
        "start_self_clearance_m": start_self,
        "home_self_clearance_m": home_self_clearance,
        "self_threshold_m": planner.self_threshold,
        "close_first": close_first,
    }
    routes = {
        "direct": [],
        "lift_first": [np.r_[s[0], home[1], s[2:5], grip]],
        "wrist_last": [np.r_[home[:3], s[3], home[4], grip]],
    }
    for name, middle in routes.items():
        path = head + middle + tail
        if planner.path_valid(path):
            info.update(path=name, waypoints=len(path), checks=planner.checks)
            return path, info
    if planner.path_valid(tail):
        rng = np.random.default_rng(seed)
        raw = planner.rrt_connect(s, home_route, rng)
        if raw is not None:
            path = head[:-1] + planner.shortcut(raw, rng) + tail[1:]
            info.update(path="rrt_connect", waypoints=len(path), checks=planner.checks)
            return path, info
    info.update(path=None, checks=planner.checks)
    return None, info


def _execute(ex: _Executor, path, max_delta, grip_delta) -> bool:
    """Smoothstep through the waypoints; False once the arm stays far behind its command."""
    arm = ex.scene.arm
    behind = 0
    limit = frames_for_25hz_duration(BLOCKED_FRAMES, ex.control_hz)
    for a, b in pairwise(path):
        rate = grip_delta if np.array_equal(a[:5], b[:5]) else max_delta
        for command in smoothstep_commands(a, b, max_delta_rad=rate):
            ex.command(command)
            lag = np.max(np.abs(arm.qpos()[:5] - command[:5]))
            behind = behind + 1 if lag > BLOCKED_ERROR_RAD else 0
            if behind >= limit:
                return False
    return True


def auto_home(
    scene: Any,
    home: Sequence[float],
    tolerances_rad: Sequence[float],
    *,
    control_hz: int = 25,
    start_tick: int = 0,
    capture: Callable[[], None] | None = None,
    on_command: Callable[[np.ndarray], None] | None = None,
    step: Callable[[int], None] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    home_array = np.asarray(home, dtype=np.float64).reshape(6)
    hold_frames = frames_for_25hz_duration(HOME_HOLD_FRAMES, control_hz)
    follow_limit = frames_for_25hz_duration(AUTO_HOME_FOLLOW_FRAMES, control_hz)
    max_delta = ARM_RATE_RAD_S / control_hz
    grip_delta = GRIP_RATE_RAD_S / control_hz
    tracker = HomeTracker(np.asarray(tolerances_rad), hold_frames=hold_frames)
    tracker.left_home = True
    ex = _Executor(scene, home_array, tracker, control_hz, start_tick, capture, on_command, step)

    grip, opened = _open(ex, GRIP_OPEN_RAD, grip_delta)
    phases: list[dict[str, Any]] = [opened]
    path_completed = False
    for attempt in range(MAX_REPLANS + 1):
        retreat = _retreat(ex, grip, max_delta)
        phases.append({**retreat, "attempt": attempt})
        begin = ex.frames
        start = ex.rebase(grip)
        path, info = _plan(scene, start, home_array, seed + attempt)
        if path is None:
            path, info["path"] = [start, home_array], "fallback_direct"
        path_completed = _execute(ex, path, max_delta, grip_delta)
        phases.append(
            {"phase": "transit", "attempt": attempt, "frames": ex.frames - begin,
             "completed": path_completed, **info}
        )
        if path_completed:
            break
    interpolation_frames = ex.frames
    follow_frames = 0
    target = ex.target
    while tracker.consecutive_home_frames < hold_frames and follow_frames < follow_limit:
        # Already home after a completed transit; after a blocked one, no step toward home.
        target = target + np.clip(home_array - target, -max_delta, max_delta)
        ex.command(target)
        follow_frames += 1
    return {
        "success": tracker.consecutive_home_frames >= hold_frames,
        "strategy": AUTO_HOME_STRATEGY,
        "interpolation_frames": interpolation_frames,
        "follow_frames": follow_frames,
        "rate_limit_rad": max_delta,
        "grip_rate_limit_rad": grip_delta,
        # Largest per-frame joint-target step (gripper-only closing included, feed-forward not) and
        # largest reset of the target to the measured pose.
        "max_command_delta_rad": ex.max_step,
        "max_rebase_rad": ex.max_rebase,
        "control_hz": control_hz,
        "path_completed": path_completed,
        "phases": phases,
        "home": tracker.diagnostic(),
    }


__all__ = ["AUTO_HOME_STRATEGY", "GRIP_OPEN_RAD", "auto_home"]
