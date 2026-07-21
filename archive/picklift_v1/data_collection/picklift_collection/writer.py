"""Standard LeRobot v2.0 dataset writer for PickLift collection."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from picklift_collection.config import (
    JOINT_NAMES,
    OVERHEAD_KEY,
    WRIST_KEY,
    StepRecord,
    TrialSpec,
)
from so101_nexus_core.visualization import CameraView, compose_frame, save_video

if TYPE_CHECKING:
    from pathlib import Path

CODEBASE_VERSION = "v2.0"
CHUNKS_SIZE = 1000
# imageio writes MP4 with libx264 / yuv420p by default.
VIDEO_CODEC = "h264"
VIDEO_PIX_FMT = "yuv420p"
# Standard LeRobot bookkeeping columns carried in every frame.
INDEX_FEATURE_NAMES = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
# Cartesian end-effector channels (meters + quaternion, world frame -- not joint-normalized).
EEF_STATE_KEY = "observation.state.eef"
EEF_ACTION_KEY = "action.eef"
EEF_POSE_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz"]
EEF_DELTA_NAMES = ["dx", "dy", "dz", "dqw", "dqx", "dqy", "dqz"]
EEF_IDENTITY_DELTA = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _eef_delta(current: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """Relative end-effector motion from ``current`` to ``nxt`` (world frame)."""
    dpos = nxt[:3] - current[:3]
    dquat = _quat_multiply(nxt[3:7], _quat_conjugate(current[3:7]))
    if dquat[0] < 0:  # canonicalize the quaternion double cover
        dquat = -dquat
    return np.concatenate([dpos, dquat])


def build_modality_json() -> dict:
    """GR00T/starVLA ``meta/modality.json`` mapping both joint and EEF representations.

    State/action sub-keys index into a parquet column; ``original_key`` selects which
    column (defaults to ``observation.state`` / ``action`` when omitted). EEF channels
    point at the dedicated Cartesian columns. Optional ``rotation_type``/``absolute`` are
    omitted so GR00T treats the quaternion (wxyz) as opaque floats and normalizes via
    ``stats.json`` -- add them only if you opt into GR00T's rotation-aware transforms.
    """
    n = len(JOINT_NAMES)
    return {
        "state": {
            "single_arm": {"start": 0, "end": n - 1},
            "gripper": {"start": n - 1, "end": n},
            "eef_position": {"start": 0, "end": 3, "original_key": EEF_STATE_KEY},
            "eef_rotation": {"start": 3, "end": 7, "original_key": EEF_STATE_KEY},
        },
        "action": {
            "single_arm": {"start": 0, "end": n - 1},
            "gripper": {"start": n - 1, "end": n},
            "eef_delta_position": {"start": 0, "end": 3, "original_key": EEF_ACTION_KEY},
            "eef_delta_rotation": {"start": 3, "end": 7, "original_key": EEF_ACTION_KEY},
        },
        "video": {
            "wrist": {"original_key": WRIST_KEY},
            "overhead": {"original_key": OVERHEAD_KEY},
        },
        "annotation": {
            "human.action.task_description": {"original_key": "task_index"},
        },
    }


class _VectorStatsAccumulator:
    """Streaming per-dimension min/max/mean/std over a fixed-width vector feature."""

    def __init__(self, dim: int) -> None:
        self._count = 0
        self._sum = np.zeros(dim, dtype=np.float64)
        self._sumsq = np.zeros(dim, dtype=np.float64)
        self._min = np.full(dim, np.inf, dtype=np.float64)
        self._max = np.full(dim, -np.inf, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64).reshape(-1, self._sum.shape[0])
        self._count += arr.shape[0]
        self._sum += arr.sum(axis=0)
        self._sumsq += np.square(arr).sum(axis=0)
        self._min = np.minimum(self._min, arr.min(axis=0))
        self._max = np.maximum(self._max, arr.max(axis=0))

    def result(self) -> dict[str, list]:
        mean = self._sum / self._count
        var = np.clip(self._sumsq / self._count - np.square(mean), 0.0, None)
        return {
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "max": self._max.tolist(),
            "min": self._min.tolist(),
            "count": [int(self._count)],
        }


class _ImageStatsAccumulator:
    """Streaming per-channel stats over [0, 1]-normalized image pixels (shape (C, 1, 1))."""

    def __init__(self, channels: int) -> None:
        self._frame_count = 0
        self._pixel_count = 0
        self._sum = np.zeros(channels, dtype=np.float64)
        self._sumsq = np.zeros(channels, dtype=np.float64)
        self._min = np.full(channels, np.inf, dtype=np.float64)
        self._max = np.full(channels, -np.inf, dtype=np.float64)

    def update(self, frames: list[np.ndarray]) -> None:
        # Accumulate frame-by-frame in raw [0, 255] units and normalize in result().
        # Avoids stacking the whole episode into one float64 array (a ~GB temporary at
        # 480x640x3); peak memory is one frame.
        for frame in frames:
            arr = np.asarray(frame, dtype=np.float64)  # (H, W, C)
            h, w, _ = arr.shape
            self._frame_count += 1
            self._pixel_count += h * w
            self._sum += arr.sum(axis=(0, 1))
            self._sumsq += np.square(arr).sum(axis=(0, 1))
            self._min = np.minimum(self._min, arr.min(axis=(0, 1)))
            self._max = np.maximum(self._max, arr.max(axis=(0, 1)))

    def result(self) -> dict[str, list]:
        # Stats are reported over [0, 1]-normalized pixels: fold the 1/255 in here.
        mean = self._sum / self._pixel_count / 255.0
        mean_sq = self._sumsq / self._pixel_count / (255.0**2)
        var = np.clip(mean_sq - np.square(mean), 0.0, None)
        nest = lambda v: [[[float(x)]] for x in v]  # noqa: E731 - (C,) -> (C, 1, 1)
        return {
            "mean": nest(mean),
            "std": nest(np.sqrt(var)),
            "max": nest(self._max / 255.0),
            "min": nest(self._min / 255.0),
            "count": [int(self._frame_count)],
        }


class LeRobotV20Writer:
    """Episode-based writer that emits a spec-compliant LeRobot v2.0 dataset."""

    def __init__(
        self,
        root: Path,
        *,
        fps: int,
        image_shape: tuple[int, int, int] = (480, 640, 3),
        overwrite: bool = False,
    ) -> None:
        self.root = root
        self.fps = fps
        self.image_shape = image_shape
        if overwrite and root.exists():
            shutil.rmtree(root)
        if root.exists() and any(root.iterdir()) and not overwrite:
            raise FileExistsError(f"{root} is not empty; pass --overwrite or choose another dir")
        self.data_dir = root / "data" / "chunk-000"
        self.video_root = root / "videos" / "chunk-000"
        self.meta_dir = root / "meta"
        self.trace_dir = self.meta_dir / "expert_traces"
        self._task_list: list[str] = []
        self._total_frames = 0
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.video_root / WRIST_KEY).mkdir(parents=True, exist_ok=True)
        (self.video_root / OVERHEAD_KEY).mkdir(parents=True, exist_ok=True)
        (self.video_root / "preview").mkdir(parents=True, exist_ok=True)
        self._stats: dict[str, _VectorStatsAccumulator | _ImageStatsAccumulator] = {
            "observation.state": _VectorStatsAccumulator(len(JOINT_NAMES)),
            "action": _VectorStatsAccumulator(len(JOINT_NAMES)),
            WRIST_KEY: _ImageStatsAccumulator(image_shape[2]),
            OVERHEAD_KEY: _ImageStatsAccumulator(image_shape[2]),
            EEF_STATE_KEY: _VectorStatsAccumulator(len(EEF_POSE_NAMES)),
            EEF_ACTION_KEY: _VectorStatsAccumulator(len(EEF_DELTA_NAMES)),
            **{name: _VectorStatsAccumulator(1) for name in INDEX_FEATURE_NAMES},
        }

    def _features(self) -> dict[str, dict]:
        joint_names = [f"{name}.pos" for name in JOINT_NAMES]
        video_info = {
            "video.fps": float(self.fps),
            "video.height": self.image_shape[0],
            "video.width": self.image_shape[1],
            "video.channels": self.image_shape[2],
            "video.codec": VIDEO_CODEC,
            "video.pix_fmt": VIDEO_PIX_FMT,
            "video.is_depth_map": False,
            "has_audio": False,
        }
        video_feature = {
            "dtype": "video",
            "shape": list(self.image_shape),
            "names": ["height", "width", "channels"],
            "info": video_info,
        }
        scalar_dtypes = {
            "timestamp": "float32",
            "frame_index": "int64",
            "episode_index": "int64",
            "index": "int64",
            "task_index": "int64",
        }
        features: dict[str, dict] = {
            "observation.state": {"dtype": "float32", "shape": [6], "names": joint_names},
            "action": {"dtype": "float32", "shape": [6], "names": joint_names},
            EEF_STATE_KEY: {"dtype": "float32", "shape": [7], "names": list(EEF_POSE_NAMES)},
            EEF_ACTION_KEY: {"dtype": "float32", "shape": [7], "names": list(EEF_DELTA_NAMES)},
            WRIST_KEY: dict(video_feature),
            OVERHEAD_KEY: dict(video_feature),
        }
        for name in INDEX_FEATURE_NAMES:
            features[name] = {"dtype": scalar_dtypes[name], "shape": [1], "names": None}
        return features

    def write_metadata(self, *, total_episodes: int) -> None:
        tasks = self._task_list if self._task_list else [""]
        info = {
            "codebase_version": CODEBASE_VERSION,
            "robot_type": "sim_so101",
            "total_episodes": total_episodes,
            "total_frames": self._total_frames,
            "total_tasks": len(tasks),
            "total_videos": total_episodes * 2,
            "total_chunks": 1,
            "chunks_size": CHUNKS_SIZE,
            "fps": self.fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": (
                "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
            ),
            "video_path": (
                "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            ),
            "features": self._features(),
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        with (self.meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
            for idx, task in enumerate(tasks):
                f.write(json.dumps({"task_index": idx, "task": task}) + "\n")
        stats = {key: acc.result() for key, acc in self._stats.items()}
        (self.meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        (self.meta_dir / "modality.json").write_text(
            json.dumps(build_modality_json(), indent=2) + "\n"
        )

    def write_episode(
        self,
        *,
        episode_index: int,
        records: list[StepRecord],
        save_preview: bool,
        task: str = "",
    ) -> None:
        if task and task not in self._task_list:
            self._task_list.append(task)
        task_index = self._task_list.index(task) if task in self._task_list else 0
        eef_poses = [np.asarray(record.eef_pose, dtype=np.float64) for record in records]
        rows = []
        wrist_frames = []
        overhead_frames = []
        preview_frames = []
        for frame_index, record in enumerate(records):
            # EEF action mirrors the joint ``action`` time semantics: because obs/pose are
            # logged *after* ``env.step``, ``action[t]`` is the command that reached frame t,
            # so the matching Cartesian delta is pose[t-1] -> pose[t] (the motion into frame t).
            # Frame 0 has no predecessor -> identity delta. Reconstruction: pose[t-1]+dpos==pose[t].
            if frame_index > 0:
                eef_action = _eef_delta(eef_poses[frame_index - 1], eef_poses[frame_index])
            else:
                eef_action = EEF_IDENTITY_DELTA.copy()
            rows.append(
                {
                    "observation.state": record.observation_state.tolist(),
                    "action": record.action.tolist(),
                    EEF_STATE_KEY: eef_poses[frame_index].tolist(),
                    EEF_ACTION_KEY: eef_action.tolist(),
                    "timestamp": frame_index / self.fps,
                    "frame_index": frame_index,
                    "episode_index": episode_index,
                    "index": self._total_frames + frame_index,
                    "task_index": task_index,
                }
            )
            wrist_frames.append(record.wrist_image)
            overhead_frames.append(record.overhead_image)
            if save_preview:
                preview_frames.append(
                    compose_frame(
                        [
                            CameraView("wrist", record.wrist_image),
                            CameraView("overhead", record.overhead_image),
                        ],
                        tile_w=319,
                        tile_h=228,
                        step=frame_index,
                        reward=record.lift_height,
                        success=record.effective_success,
                    )
                )

        self._accumulate_stats(rows, wrist_frames, overhead_frames)
        self._total_frames += len(records)

        episode_name = f"episode_{episode_index:06d}"
        parquet_path = self.data_dir / f"{episode_name}.parquet"
        wrist_path = self.video_root / WRIST_KEY / f"{episode_name}.mp4"
        overhead_path = self.video_root / OVERHEAD_KEY / f"{episode_name}.mp4"
        preview_path = self.video_root / "preview" / f"{episode_name}.mp4"

        df = pd.DataFrame(rows)
        df["timestamp"] = df["timestamp"].astype("float32")
        for col in ("frame_index", "episode_index", "index", "task_index"):
            df[col] = df[col].astype("int64")
        df.to_parquet(parquet_path, index=False)
        save_video(wrist_frames, str(wrist_path), self.fps)
        save_video(overhead_frames, str(overhead_path), self.fps)
        if save_preview:
            save_video(preview_frames, str(preview_path), self.fps)

        trace = [
            {
                "frame_index": idx,
                "stage": record.stage,
                "tcp_pos": record.tcp_pos,
                "target_pos": record.target_pos,
                "is_grasped": record.is_grasped,
                "lift_height": record.lift_height,
                "env_success": record.env_success,
                "effective_success": record.effective_success,
                "assisted_grasp": record.assisted_grasp,
            }
            for idx, record in enumerate(records)
        ]
        (self.trace_dir / f"{episode_name}.json").write_text(
            json.dumps(trace, indent=2) + "\n"
        )

        summary = {
            "episode_index": episode_index,
            "tasks": [task],
            "length": len(records),
        }
        with (self.meta_dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def _accumulate_stats(
        self,
        rows: list[dict],
        wrist_frames: list[np.ndarray],
        overhead_frames: list[np.ndarray],
    ) -> None:
        self._stats["observation.state"].update(
            np.array([row["observation.state"] for row in rows], dtype=np.float64)
        )
        self._stats["action"].update(
            np.array([row["action"] for row in rows], dtype=np.float64)
        )
        self._stats[EEF_STATE_KEY].update(
            np.array([row[EEF_STATE_KEY] for row in rows], dtype=np.float64)
        )
        self._stats[EEF_ACTION_KEY].update(
            np.array([row[EEF_ACTION_KEY] for row in rows], dtype=np.float64)
        )
        for name in INDEX_FEATURE_NAMES:
            self._stats[name].update(
                np.array([[row[name]] for row in rows], dtype=np.float64)
            )
        self._stats[WRIST_KEY].update(wrist_frames)
        self._stats[OVERHEAD_KEY].update(overhead_frames)

    def write_trial_result(
        self,
        *,
        attempt_index: int,
        trial: TrialSpec,
        success: bool,
        frame_count: int,
        episode_index: int | None = None,
        reject_reason: str | None = None,
        records: list[StepRecord] | None = None,
    ) -> None:
        final_record = records[-1] if records else None
        row = {
            "attempt_index": attempt_index,
            "episode_index": episode_index,
            "success": success,
            "frame_count": frame_count,
            "reject_reason": reject_reason,
            "trial": trial.to_dict(),
            "final_metrics": {
                "env_success": None if final_record is None else final_record.env_success,
                "effective_success": (
                    None if final_record is None else final_record.effective_success
                ),
                "lift_height": None if final_record is None else final_record.lift_height,
                "is_grasped": None if final_record is None else final_record.is_grasped,
            },
        }
        with (self.meta_dir / "trials.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
