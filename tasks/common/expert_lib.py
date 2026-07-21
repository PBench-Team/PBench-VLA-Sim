"""Scripted-control helpers for experimental SO101 appliance manipulation."""

from __future__ import annotations

from pathlib import Path

import imageio
import mujoco
import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
          "wrist_roll", "gripper")
REST = np.array([0.0, -1.5707963, 1.5707963, 0.66, 0.0, -1.1])
SUBSTEPS = 20  # 0.001 * 20 = 50 Hz control


class Recorder:
    def __init__(self, model, lookat, distance, azimuth, elevation,
                 w=640, h=480, every=2):
        self.renderer = mujoco.Renderer(model, height=h, width=w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance = distance
        self.cam.azimuth = azimuth
        self.cam.elevation = elevation
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0  # hide collision geoms
        self.frames: list[np.ndarray] = []
        self.every = every
        self._i = 0

    def capture(self, data):
        if self._i % self.every == 0:
            self.renderer.update_scene(data, camera=self.cam,
                                       scene_option=self.opt)
            self.frames.append(self.renderer.render())
        self._i += 1

    def save(self, path: Path, fps: int = 25):
        path = Path(path)
        try:
            imageio.mimsave(path.with_suffix(".mp4"), self.frames, fps=fps,
                            codec="libx264", quality=7)
            out = path.with_suffix(".mp4")
        except Exception as e:  # no ffmpeg -> gif
            print("mp4 failed:", e, "-> gif")
            imageio.mimsave(path.with_suffix(".gif"), self.frames[::2],
                            duration=2 / fps)
            out = path.with_suffix(".gif")
        print(f"saved {out} ({len(self.frames)} frames)")
        return out


class MultiViewRecorder:
    """Render several fixed cameras into one tiled frame."""

    def __init__(self, model, views, w=480, h=360, every=2, columns=2):
        self.renderer = mujoco.Renderer(model, height=h, width=w)
        self.cameras = []
        for view in views:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = view["lookat"]
            camera.distance = view["distance"]
            camera.azimuth = view["azimuth"]
            camera.elevation = view["elevation"]
            self.cameras.append(camera)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.frames: list[np.ndarray] = []
        self.every = every
        self.columns = columns
        self._i = 0

    def frame(self, data):
        images = []
        for camera in self.cameras:
            self.renderer.update_scene(data, camera=camera, scene_option=self.opt)
            images.append(self.renderer.render())
        rows = []
        for start in range(0, len(images), self.columns):
            row = images[start:start + self.columns]
            if len(row) < self.columns:
                row.extend([np.zeros_like(images[0])] * (self.columns - len(row)))
            rows.append(np.hstack(row))
        return np.vstack(rows)

    def capture(self, data):
        if self._i % self.every == 0:
            self.frames.append(self.frame(data))
        self._i += 1

    def save(self, path: Path, fps: int = 25):
        path = Path(path)
        try:
            imageio.mimsave(path.with_suffix(".mp4"), self.frames, fps=fps,
                            codec="libx264", quality=7)
            out = path.with_suffix(".mp4")
        except Exception as exc:
            print("mp4 failed:", exc, "-> gif")
            imageio.mimsave(path.with_suffix(".gif"), self.frames[::2],
                            duration=2 / fps)
            out = path.with_suffix(".gif")
        print(f"saved {out} ({len(self.frames)} frames)")
        return out


class Arm:
    def __init__(self, model, data, recorder: Recorder | None = None):
        self.m, self.d, self.rec = model, data, recorder
        self.jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                              for n in JOINTS])
        self.aids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                              for n in JOINTS])
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jids])
        self.tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        cr = model.actuator_ctrlrange[self.aids]
        self.lo, self.hi = cr[:, 0].copy(), cr[:, 1].copy()
        self.pads = {}
        for tag, bn in (("static", "gripper"), ("moving", "moving_jaw_so101_v1")):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
            self.pads[tag] = [g for g in range(model.ngeom)
                              if model.geom_bodyid[g] == bid
                              and model.geom_contype[g] != 0
                              and model.geom_condim[g] == 6]
        self.body_geoms_cache: dict[str, set[int]] = {}

    # ---------------- state helpers
    def qpos(self):
        return self.d.qpos[self.qadr].copy()

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    def grip_rad(self, pct: float) -> float:
        return self.lo[5] + pct / 100.0 * (self.hi[5] - self.lo[5])

    def body_geoms(self, name: str) -> set[int]:
        if name not in self.body_geoms_cache:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            self.body_geoms_cache[name] = {
                g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == bid}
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
            self.d.qpos[self.qadr] = REST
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
            self.d.qpos[self.qadr[:5]] = q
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
                skew = np.array([[0, -a_cur[2], a_cur[1]],
                                 [a_cur[2], 0, -a_cur[0]],
                                 [-a_cur[1], a_cur[0], 0]])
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

    def roll_for_axis(self, u, arm_q, lo=None, hi=None, headroom=0.0,
                      signed=False):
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
            self.d.qpos[self.qadr[:5]] = np.array([*arm_q[:4], r])
            mujoco.mj_forward(self.m, self.d)
            dot = float(np.dot(self.pad_axis(), u))
            cands.append((r, dot, dot if signed else abs(dot)))
        self.d.qpos[:], self.d.qvel[:], self.d.ctrl[:] = saved
        mujoco.mj_forward(self.m, self.d)
        best_score = max(s for _, _, s in cands)
        ok = [(r, dot, s) for r, dot, s in cands
              if s > best_score - 0.03 and r - self.lo[4] >= headroom]
        if not ok:
            ok = [(r, dot, s) for r, dot, s in cands
                  if s > best_score - 0.03]
        if signed:
            r, _, s = max(
                ok,
                key=lambda t: t[2] + 0.001 * (t[0] - self.lo[4]),
            )
        else:
            current_roll = float(np.clip(arm_q[4], lo, hi))
            branch_best = []
            for direction in (-1.0, 1.0):
                branch = [candidate for candidate in ok
                          if direction * candidate[1] >= 0.0]
                if branch:
                    branch_best.append(max(
                        branch,
                        key=lambda t: (t[2], -abs(t[0] - current_roll)),
                    ))
            r, _, s = min(
                branch_best,
                key=lambda t: (abs(t[0] - current_roll), -t[2]),
            )
        return r, s

    # ---------------- analytic vertical pose (pitch axes are parallel)
    _chain_cal = None

    def _calibrate_chain(self, pan):
        j = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
             for n in ("shoulder_lift", "elbow_flex", "wrist_flex")}
        saved = (self.d.qpos.copy(), self.d.qvel.copy())

        def fk(q5):
            self.d.qpos[self.qadr[:5]] = q5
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
        L1, L2, L3 = (np.linalg.norm(E - S), np.linalg.norm(W - E),
                      np.linalg.norm(T - W))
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
                L2 * np.sin(g), L1 + L2 * np.cos(g))
            th2 = th1 + g
            alpha = (th1 - a1) / s1
            beta = (th2 - a2 - s1 * alpha) / s2
            gamma = (-np.pi / 2 - a3 - s1 * alpha - s2 * beta) / s3
            if not (self.lo[1] - 0.02 <= alpha <= self.hi[1] + 0.02
                    and self.lo[2] - 0.02 <= beta <= self.hi[2] + 0.02):
                continue
            q = np.clip(np.array([pan, alpha, beta, gamma, 0.0]),
                        self.lo[:5], self.hi[:5])
            tilt = abs(gamma - q[3])          # residual tilt from clamping
            if best is None or tilt < best[1]:
                best = (q, tilt)
        if best is None:
            return None, False
        return best[0], True

    # ---------------- motion
    def step_frames(self, n):
        for _ in range(n):
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.m, self.d)
            if self.rec:
                self.rec.capture(self.d)

    def move_ctrl(self, target_ctrl, frames):
        start = self.d.ctrl[self.aids].copy()
        target = np.clip(target_ctrl, self.lo, self.hi)
        for i in range(frames):
            a = (i + 1) / frames
            self.d.ctrl[self.aids] = (1 - a) * start + a * target
            self.step_frames(1)

    def _approach_err(self, q_arm, approach):
        saved = (self.d.qpos.copy(), self.d.qvel.copy())
        self.d.qpos[self.qadr[:5]] = q_arm
        mujoco.mj_forward(self.m, self.d)
        a = self.d.site_xmat[self.tcp].reshape(3, 3) @ self.approach_axis_local()
        u = np.asarray(approach, float)
        u = u / np.linalg.norm(u)
        err = float(np.arccos(np.clip(np.dot(a, u), -1, 1)))
        self.d.qpos[:], self.d.qvel[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return err

    def goto(self, pos, roll, grip_pct=None, frames=25, approach=None, w_rot=0.05):
        q0 = self.d.ctrl[self.aids].copy()
        target = np.asarray(pos, float)
        # multi-seed IK: current pose, rest pose, and a stretched-reach seed.
        # Rank by position residual + (if constrained) approach-angle error.
        best_q, best_r, best_score = None, np.inf, np.inf
        seeds = [q0, REST,
                 np.array([np.arctan2(target[1], target[0]), -0.4, 0.6, 0.5, 0.0, q0[5]])]
        for seed in seeds:
            q_arm, resid = self.solve_ik(target, seed, roll,
                                         approach=approach, w_rot=w_rot)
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

    def jog(self, direction, dist_m, step_m=0.004, frames=3):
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
            q_cmd = np.clip(self.qpos()[:5] + dq, self.lo[:5], self.hi[:5])
            grip = self.d.ctrl[self.aids][5]
            self.move_ctrl(np.array([*q_cmd, grip]), frames)

    def close_until_contact(self, target_bodies, min_pct=1.0, start_pct=None,
                            squeeze_pct=1.5, max_frames=60):
        tgeoms = set()
        for b in target_bodies:
            tgeoms |= self.body_geoms(b)
        cur = self.d.ctrl[self.aids][5]
        cur_pct = (cur - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100
        if start_pct is None:
            start_pct = cur_pct
        pct = start_pct
        fbuf = np.zeros(6)
        for _ in range(max_frames):
            hit_s = hit_m = False
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                pair = {c.geom1, c.geom2}
                if not (pair & tgeoms):
                    continue
                mujoco.mj_contactForce(self.m, self.d, i, fbuf)
                if abs(fbuf[0]) < 0.05:
                    continue
                if pair & set(self.pads["static"]):
                    hit_s = True
                if pair & set(self.pads["moving"]):
                    hit_m = True
            if hit_s and hit_m:
                pct = max(pct - squeeze_pct, min_pct)
                self.d.ctrl[self.aids[5]] = self.grip_rad(pct)
                self.step_frames(6)
                return True
            pct = max(pct - 1.2, min_pct)
            self.d.ctrl[self.aids[5]] = self.grip_rad(pct)
            self.step_frames(1)
            if pct <= min_pct:
                break
        return False

    def init_rest(self, settle=30, pose=None):
        pose = REST if pose is None else np.asarray(pose, float)
        self.d.qpos[self.qadr] = pose
        self.d.ctrl[self.aids] = np.clip(pose, self.lo, self.hi)
        mujoco.mj_forward(self.m, self.d)
        self.step_frames(settle)
