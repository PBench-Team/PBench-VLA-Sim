"""Detect arm locks in ``--record-physics`` traces of a PBench run.

A lock is a stretch of the policy phase in which an arm joint stays far from its command,
does not move and its actuator is saturated, for at least ``min_s`` seconds. For each lock the
report lists the robot/environment contact pairs with the largest mean normal force, which
tells a commanded push (door, lever) apart from a wedged or clamped arm.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from so101_sim_robot.evaluation.storage import load_jsonl, write_json_atomic

REPORT_NAME = "lock_report.json"
REPORT_SCHEMA = "so101-pbench-lock-report-v1"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ROBOT_BODIES = frozenset(
    {
        "base",
        "shoulder",
        "upper_arm",
        "lower_arm",
        "wrist",
        "gripper",
        "camera_mount",
        "moving_jaw_so101_v1",
    }
)
THRESHOLDS = {
    "error_rad": 0.10,
    "speed_rad_s": 0.10,
    "saturation_fraction": 0.90,
    "min_s": 1.0,
    "gap_frames": 3,
}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(
        zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist())
    )


def analyse_trace(trial_dir: Path, control_hz: int) -> dict[str, Any]:
    import mujoco

    model = mujoco.MjModel.from_binary_path(str(trial_dir / "model.mjb"))
    trace = np.load(trial_dir / "trace.npz")
    body = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    geom = [model.geom(g).name or f"geom{g}" for g in range(model.ngeom)]
    limit = np.abs(model.actuator_forcerange[: len(ARM_JOINTS), 1])
    policy = trace["phase"] == "policy"
    error = np.abs(trace["command"][:, :5] - trace["qpos"][:, :5])
    stalled = (
        (error > THRESHOLDS["error_rad"])
        & (np.abs(trace["qvel"][:, :5]) < THRESHOLDS["speed_rad_s"])
        & (
            np.abs(trace["actuator_force"][:, :5])
            >= THRESHOLDS["saturation_fraction"] * limit
        )
        & policy[:, None]
    )
    locked = stalled.any(axis=1)
    for start, end in _runs(~locked):
        if 0 < start and end < len(locked) and end - start <= THRESHOLDS["gap_frames"]:
            locked[start:end] = True
    contacts = trace["contacts"]
    events = []
    for start, end in _runs(locked):
        frames = end - start
        if frames / control_hz < THRESHOLDS["min_s"]:
            continue
        rows = contacts[(contacts[:, 0] >= start) & (contacts[:, 0] < end)]
        pairs: dict[str, float] = defaultdict(float)
        for row in rows:
            g1, g2, normal = int(row[1]), int(row[2]), abs(float(row[7]))
            if body[g1] not in ROBOT_BODIES and body[g2] not in ROBOT_BODIES:
                continue
            if body[g1] not in ROBOT_BODIES:
                g1, g2 = g2, g1
            pairs[f"{body[g1]}/{geom[g1]} <-> {body[g2]}/{geom[g2]}"] += normal / frames
        top = sorted(pairs.items(), key=lambda item: -item[1])[:4]
        events.append(
            {
                "frame_start": int(trace["frame"][start]),
                "seconds": round(frames / control_hz, 3),
                "prompt": str(trace["prompt"][start]),
                "joints": [
                    name
                    for index, name in enumerate(ARM_JOINTS)
                    if stalled[start:end, index].mean() > 0.3
                ],
                "max_error_rad": np.round(error[start:end].max(axis=0), 4).tolist(),
                "mean_contact_normal_n": {key: round(value, 3) for key, value in top},
            }
        )
    return {
        "policy_s": round(float(policy.sum()) / control_hz, 3),
        "locked_s": round(sum(event["seconds"] for event in events), 3),
        "longest_s": max((event["seconds"] for event in events), default=0.0),
        "events": events,
    }


def write_lock_report(run_dir: Path, control_hz: int) -> dict[str, Any]:
    """Analyse every ``physics/<trial>`` trace of a run and write ``lock_report.json``."""
    results = {row["trial_id"]: row for row in load_jsonl(run_dir / "results.jsonl")}
    trials = {}
    physics = run_dir / "physics"
    for trial_dir in sorted(physics.iterdir()) if physics.is_dir() else []:
        if not (trial_dir / "trace.npz").is_file():
            continue
        report = analyse_trace(trial_dir, control_hz)
        result = results.get(trial_dir.name, {})
        report["score"] = result.get("score")
        report["terminations"] = [
            prompt.get("termination") for prompt in result.get("prompts", [])
        ]
        trials[trial_dir.name] = report
    report = {
        "schema": REPORT_SCHEMA,
        "thresholds": THRESHOLDS,
        "control_hz": control_hz,
        "trials_analysed": len(trials),
        "trials_with_locks": sum(bool(item["events"]) for item in trials.values()),
        "locked_s": round(sum(item["locked_s"] for item in trials.values()), 3),
        "trials": trials,
    }
    write_json_atomic(run_dir / REPORT_NAME, report)
    return report


__all__ = ["REPORT_NAME", "REPORT_SCHEMA", "analyse_trace", "write_lock_report"]
