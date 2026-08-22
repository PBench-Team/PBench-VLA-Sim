"""Detect visible DESK01 robot jitter from saved state/action trajectories.

This is an offline dataset audit tool, not part of the production task package.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.assets.desk.model import compile_model  # noqa: E402
from tasks.common.arm import Arm  # noqa: E402
from tasks.common.scene_base import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    THIRD_PERSON_CAMERA_NAMES,
)

DEFAULT_JITTER_THRESHOLD_PX = 0.5
DEFAULT_MINIMUM_EVENT_FRAMES = 3


@dataclass(frozen=True)
class ProjectionResult:
    pixels: np.ndarray
    camera_names: tuple[str, ...]
    body_names: tuple[str, ...]


def _robot_body_ids(model: mujoco.MjModel) -> np.ndarray:
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    bodies = []
    for body in range(model.nbody):
        cursor = body
        while cursor > 0:
            if cursor == base:
                if body != base:
                    bodies.append(body)
                break
            cursor = int(model.body_parentid[cursor])
    return np.asarray(bodies, dtype=int)


def _project_points(
    camera_position: np.ndarray,
    camera_rotation: np.ndarray,
    vertical_fov_deg: float,
    points: np.ndarray,
) -> np.ndarray:
    local = (points - camera_position) @ camera_rotation
    depth = -local[:, 2]
    tan_y = np.tan(np.radians(vertical_fov_deg) / 2.0)
    tan_x = tan_y * CAMERA_WIDTH / CAMERA_HEIGHT
    pixels = np.empty((len(points), 2), dtype=float)
    pixels[:, 0] = CAMERA_WIDTH * 0.5 * (
        1.0 + local[:, 0] / (depth * tan_x)
    )
    pixels[:, 1] = CAMERA_HEIGHT * 0.5 * (
        1.0 - local[:, 1] / (depth * tan_y)
    )
    visible = (
        (depth > 0.0)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < CAMERA_WIDTH)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < CAMERA_HEIGHT)
    )
    pixels[~visible] = np.nan
    return pixels


def _kinematic_projection(qpos: np.ndarray) -> ProjectionResult:
    model = compile_model("desk01_v2_jitter_analysis", (), ())
    data = mujoco.MjData(model)
    arm = Arm(model, data)
    bodies = _robot_body_ids(model)
    body_names = tuple(
        str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body)))
        for body in bodies
    )
    camera_names = tuple(
        THIRD_PERSON_CAMERA_NAMES[side] for side in ("left", "right")
    )
    camera_ids = tuple(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        for name in camera_names
    )
    pixels = np.empty(
        (len(qpos), len(camera_ids), len(bodies), 2),
        dtype=float,
    )
    for frame, joints in enumerate(qpos):
        data.qpos[arm.qadr] = joints
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for camera_index, camera in enumerate(camera_ids):
            pixels[frame, camera_index] = _project_points(
                data.cam_xpos[camera],
                data.cam_xmat[camera].reshape(3, 3),
                float(model.cam_fovy[camera]),
                data.xpos[bodies],
            )
    return ProjectionResult(
        pixels=pixels,
        camera_names=camera_names,
        body_names=body_names,
    )


def _tracking_flip_amplitude(error: np.ndarray) -> np.ndarray:
    """Return alternating target-tracking correction amplitude in image pixels."""
    step = np.diff(error, axis=0, prepend=error[:1])
    magnitude = np.linalg.norm(step, axis=-1)
    previous_step = np.roll(step, 1, axis=0)
    previous_magnitude = np.roll(magnitude, 1, axis=0)
    dot = np.sum(step * previous_step, axis=-1)
    reversed_step = dot < -0.5 * magnitude * previous_magnitude
    amplitude = np.where(
        reversed_step,
        np.minimum(magnitude, previous_magnitude),
        0.0,
    )
    amplitude[:2] = 0.0
    return amplitude


def _event_ranges(
    values: np.ndarray,
    stages: list[str],
    *,
    threshold: float,
    minimum_frames: int,
) -> list[dict[str, Any]]:
    events = []
    start = None
    for frame in range(len(values) + 1):
        active = frame < len(values) and values[frame] >= threshold
        same_stage = (
            start is not None
            and frame < len(values)
            and stages[frame] == stages[start]
        )
        if active and start is None:
            start = frame
        elif start is not None and (not active or not same_stage):
            if frame - start >= minimum_frames:
                events.append(
                    {
                        "start_frame": start,
                        "end_frame": frame - 1,
                        "stage": stages[start],
                        "frames": frame - start,
                        "maximum_flip_p90_px": round(
                            float(np.max(values[start:frame])),
                            4,
                        ),
                    }
                )
            start = frame if active else None
    return events


def analyze_episode(
    dataset_root: Path,
    episode: int,
    *,
    jitter_threshold_px: float = DEFAULT_JITTER_THRESHOLD_PX,
    minimum_event_frames: int = DEFAULT_MINIMUM_EVENT_FRAMES,
) -> dict[str, Any]:
    name = f"episode_{episode:06d}"
    table = pq.read_table(dataset_root / "data/chunk-000" / f"{name}.parquet")
    state = np.asarray(table["observation.pos_state"].to_pylist(), dtype=float)
    action = np.asarray(table["pos_action"].to_pylist(), dtype=float)
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=float)
    trace = json.loads(
        (dataset_root / "meta/expert_traces" / f"{name}.json").read_text()
    )
    stages = [str(row["stage"]) for row in trace]
    if not (len(state) == len(action) == len(timestamps) == len(stages)):
        raise ValueError("parquet and expert trace frame counts disagree")

    observed = _kinematic_projection(state)
    target = _kinematic_projection(action)
    error = observed.pixels - target.pixels
    flip = _tracking_flip_amplitude(error)
    flip_p90 = np.nanpercentile(flip.reshape(len(flip), -1), 90, axis=1)
    flip_max = np.nanmax(flip.reshape(len(flip), -1), axis=1)
    events = _event_ranges(
        flip_p90,
        stages,
        threshold=jitter_threshold_px,
        minimum_frames=minimum_event_frames,
    )
    event_frames = {
        frame
        for event in events
        for frame in range(event["start_frame"], event["end_frame"] + 1)
    }
    rows = [
        {
            "frame": frame,
            "time_s": round(float(timestamps[frame]), 3),
            "stage": stages[frame],
            "tracking_flip_p90_px": round(float(flip_p90[frame]), 4),
            "tracking_flip_max_px": round(float(flip_max[frame]), 4),
            "persistent_jitter": frame in event_frames,
        }
        for frame in range(len(state))
    ]
    return {
        "schema": "desk01_v2_projected_tracking_jitter_v1",
        "dataset_root": str(dataset_root),
        "episode": episode,
        "frames": len(state),
        "method": {
            "cameras": list(observed.camera_names),
            "robot_markers": list(observed.body_names),
            "signal": "observed_minus_action_robot_marker_projection",
            "event": (
                "p90 consecutive direction-reversal amplitude above threshold"
            ),
            "jitter_threshold_px": jitter_threshold_px,
            "minimum_event_frames": minimum_event_frames,
        },
        "passed": not events,
        "persistent_jitter_events": events,
        "frame_metrics": rows,
    }


def write_annotated_preview(
    dataset_root: Path,
    episode: int,
    report: dict[str, Any],
    output_path: Path,
) -> None:
    name = f"episode_{episode:06d}"
    source = dataset_root / "videos/chunk-000/preview" / f"{name}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reader = imageio.get_reader(source)
    metadata = reader.get_meta_data()
    writer = imageio.get_writer(output_path, fps=float(metadata.get("fps", 25.0)))
    try:
        for frame, image in enumerate(reader):
            metrics = report["frame_metrics"][frame]
            annotated = Image.fromarray(image)
            draw = ImageDraw.Draw(annotated)
            active = bool(metrics["persistent_jitter"])
            color = (235, 45, 45) if active else (35, 210, 80)
            label = "JITTER" if active else "OK"
            text = (
                f"{label}  frame={frame}  t={metrics['time_s']:.2f}s\n"
                f"stage={metrics['stage']}\n"
                f"tracking flip p90={metrics['tracking_flip_p90_px']:.2f}px"
            )
            draw.rectangle((8, 8, 560, 72), fill=(0, 0, 0))
            draw.multiline_text((14, 13), text, fill=color, spacing=3)
            writer.append_data(np.asarray(annotated))
    finally:
        reader.close()
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--annotated-preview", type=Path)
    parser.add_argument(
        "--jitter-threshold-px",
        type=float,
        default=DEFAULT_JITTER_THRESHOLD_PX,
    )
    parser.add_argument(
        "--minimum-event-frames",
        type=int,
        default=DEFAULT_MINIMUM_EVENT_FRAMES,
    )
    args = parser.parse_args()
    if args.jitter_threshold_px <= 0.0:
        parser.error("--jitter-threshold-px must be positive")
    if args.minimum_event_frames < 2:
        parser.error("--minimum-event-frames must be at least 2")
    report = analyze_episode(
        args.dataset_root,
        args.episode,
        jitter_threshold_px=args.jitter_threshold_px,
        minimum_event_frames=args.minimum_event_frames,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    if args.annotated_preview is not None:
        write_annotated_preview(
            args.dataset_root,
            args.episode,
            report,
            args.annotated_preview,
        )


if __name__ == "__main__":
    main()
