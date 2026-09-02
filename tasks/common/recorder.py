"""LeRobot v2.1 writer shared by v2 tasks using the three-camera schema."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from imageio_ffmpeg import count_frames_and_secs

from so101_sim_robot.simulation.visualization import CameraView, compose_frame
from tasks.common.eef_pose import mat_to_euler

if TYPE_CHECKING:
    from pathlib import Path

CODEBASE_VERSION = "v2.1"
CHUNKS_SIZE = 1000
VIDEO_CODEC = "h264"
VIDEO_PIX_FMT = "yuv420p"
# Dataset-facing camera keys are aligned with the collect-studio real-robot export
# so one starVLA data_config can consume both. The sim cameras are physically
# overhead mounts; only the dataset key names follow the real-robot convention.
WRIST_KEY = "observation.images.wrist"
LEFT_REAR_KEY = "observation.images.left_rear"
RIGHT_REAR_KEY = "observation.images.right_rear"
VIDEO_KEYS = (WRIST_KEY, LEFT_REAR_KEY, RIGHT_REAR_KEY)
INDEX_FEATURE_NAMES = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
STATE_KEY = "observation.pos_state"
ACTION_KEY = "pos_action"
EEF_STATE_KEY = "observation.eef_state"
EEF_ACTION_KEY = "eef_action"
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
EEF_POSE_NAMES = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def open_video_writer(path: Path, fps: int):
    """Open an evaluation-compatible H.264 stream for this project."""
    import imageio.v2 as imageio

    return imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat=VIDEO_PIX_FMT,
        macro_block_size=2,
        ffmpeg_params=[
            "-g",
            "12",
            "-keyint_min",
            "25",
            "-sc_threshold",
            "0",
            "-flags",
            "+cgop",
        ],
    )


def build_dataset_units() -> dict[str, Any]:
    """Describe physical units and coordinate conventions for every data column."""
    eef_layout = [
        {"name": name, "unit": unit}
        for name, unit in zip(
            EEF_POSE_NAMES,
            ("meter", "meter", "meter", "radian", "radian", "radian", "radian"),
            strict=True,
        )
    ]
    eef_common = {
        "coordinate_frame": "robot_base",
        "component_layout": eef_layout,
        "rotation_representation": "euler_rpy",
        "rotation_convention": "extrinsic_xyz_Rz_yaw_Ry_pitch_Rx_roll",
        "rotation_unit": "radian",
        "rotation_continuity": "episode_unwrapped_nearest_2pi_branch",
        "position_unit": "meter",
        "gripper_quantity": "gripper_joint_position",
        "gripper_unit": "radian",
    }
    image_common = {
        "quantity": "rgb_image",
        "value_type": "uint8",
        "value_range": [0, 255],
        "channel_order": "RGB",
        "spatial_unit": "pixel",
    }
    return {
        STATE_KEY: {
            "quantity": "joint_position",
            "unit": "radian",
            "component_order": list(JOINT_NAMES),
        },
        ACTION_KEY: {
            "quantity": "absolute_joint_position_target",
            "unit": "radian",
            "component_order": list(JOINT_NAMES),
        },
        EEF_STATE_KEY: {
            "quantity": "tcp_pose_from_observed_joint_position",
            **eef_common,
        },
        EEF_ACTION_KEY: {
            "quantity": "tcp_pose_from_absolute_joint_position_target",
            **eef_common,
        },
        "timestamp": {
            "quantity": "episode_time",
            "unit": "second",
            "source": "synthetic_frame_index_divided_by_fps",
        },
        "frame_index": {"quantity": "episode_frame_index", "unit": "count"},
        "episode_index": {"quantity": "episode_index", "unit": "count"},
        "index": {"quantity": "global_frame_index", "unit": "count"},
        "task_index": {"quantity": "categorical_task_index", "unit": "none"},
        **{key: dict(image_common) for key in VIDEO_KEYS},
    }


def validate_episode_files(
    root: Path,
    episode_index: int,
    expected_frames: int,
    expected_hashes: dict[str, str],
) -> dict[str, Any]:
    """Fully validate one written three-camera episode before accepting it."""
    episode_name = f"episode_{episode_index:06d}"
    parquet_path = root / "data" / "chunk-000" / f"{episode_name}.parquet"
    parquet_frames = int(pq.read_metadata(parquet_path).num_rows)
    if parquet_frames != expected_frames:
        raise ValueError(
            f"{episode_name} parquet frames {parquet_frames} != {expected_frames}"
        )
    trace_path = root / "meta" / "expert_traces" / f"{episode_name}.json"
    trace_frames = len(json.loads(trace_path.read_text()))
    if trace_frames != expected_frames:
        raise ValueError(
            f"{episode_name} trace frames {trace_frames} != {expected_frames}"
        )
    video_frames: dict[str, int] = {}
    for key in VIDEO_KEYS:
        video_path = root / "videos" / "chunk-000" / key / f"{episode_name}.mp4"
        frame_count, _ = count_frames_and_secs(str(video_path))
        video_frames[key] = int(frame_count)
        if video_frames[key] != expected_frames:
            raise ValueError(
                f"{episode_name} {key} frames {video_frames[key]} != {expected_frames}"
            )
        actual_hash = hashlib.sha256(video_path.read_bytes()).hexdigest()
        if actual_hash != expected_hashes[key]:
            raise ValueError(f"{episode_name} {key} checksum mismatch")
    return {
        "parquet_frames": parquet_frames,
        "trace_frames": trace_frames,
        "video_frames": video_frames,
    }


@dataclass
class StepRecord:
    """One synchronized 25 Hz sample in radians and native RGB resolution."""

    observation_state: np.ndarray
    action: np.ndarray
    eef_state: np.ndarray
    eef_action: np.ndarray
    wrist_image: np.ndarray
    left_rear_image: np.ndarray
    right_rear_image: np.ndarray
    stage: str
    tcp_pos: list[float]
    target_pos: list[float]
    env_success: bool
    effective_success: bool
    # 任务专属标量（抬升高度、是否夹住等）放这里，写入 trace 与 trials.jsonl。
    # 数据集 schema 不随任务变化，写这个 dict 即可，不要往本类加字段。
    metrics: dict[str, float] = field(default_factory=dict)


def build_modality_json() -> dict[str, Any]:
    """Return the fixed GR00T mapping for three-camera joint-action data."""
    n = len(JOINT_NAMES)
    return {
        "state": {
            "single_arm": {"start": 0, "end": n - 1, "original_key": STATE_KEY},
            "gripper": {"start": n - 1, "end": n, "original_key": STATE_KEY},
            "eef_position": {"start": 0, "end": 3, "original_key": EEF_STATE_KEY},
            "eef_rotation": {
                "start": 3,
                "end": 6,
                "original_key": EEF_STATE_KEY,
                "rotation_type": "euler_angles_rpy",
            },
            "eef_gripper": {"start": 6, "end": 7, "original_key": EEF_STATE_KEY},
        },
        "action": {
            "single_arm": {"start": 0, "end": n - 1, "original_key": ACTION_KEY},
            "gripper": {"start": n - 1, "end": n, "original_key": ACTION_KEY},
            "eef_position": {"start": 0, "end": 3, "original_key": EEF_ACTION_KEY},
            "eef_rotation": {
                "start": 3,
                "end": 6,
                "original_key": EEF_ACTION_KEY,
                "rotation_type": "euler_angles_rpy",
            },
            "eef_gripper": {"start": 6, "end": 7, "original_key": EEF_ACTION_KEY},
        },
        "video": {
            "wrist": {"original_key": WRIST_KEY},
            "left_rear": {"original_key": LEFT_REAR_KEY},
            "right_rear": {"original_key": RIGHT_REAR_KEY},
        },
        "annotation": {
            "human.action.task_description": {"original_key": "task_index"},
        },
    }


class _VectorStatsAccumulator:
    def __init__(self, dim: int) -> None:
        self._count = 0
        self._sum = np.zeros(dim, dtype=np.float64)
        self._sumsq = np.zeros(dim, dtype=np.float64)
        self._min = np.full(dim, np.inf, dtype=np.float64)
        self._max = np.full(dim, -np.inf, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        values = np.asarray(batch, dtype=np.float64).reshape(-1, self._sum.shape[0])
        self._count += values.shape[0]
        self._sum += values.sum(axis=0)
        self._sumsq += np.square(values).sum(axis=0)
        self._min = np.minimum(self._min, values.min(axis=0))
        self._max = np.maximum(self._max, values.max(axis=0))

    def result(self) -> dict[str, list]:
        mean = self._sum / self._count
        variance = np.clip(self._sumsq / self._count - np.square(mean), 0.0, None)
        return {
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "max": self._max.tolist(),
            "min": self._min.tolist(),
            "count": [self._count],
        }


class _ImageStatsAccumulator:
    def __init__(self, channels: int) -> None:
        self._frame_count = 0
        self._pixel_count = 0
        self._sum = np.zeros(channels, dtype=np.float64)
        self._sumsq = np.zeros(channels, dtype=np.float64)
        self._min = np.full(channels, np.inf, dtype=np.float64)
        self._max = np.full(channels, -np.inf, dtype=np.float64)

    def update(self, frames: list[np.ndarray]) -> None:
        for frame in frames:
            values = np.asarray(frame, dtype=np.float64)
            self._frame_count += 1
            self._pixel_count += values.shape[0] * values.shape[1]
            self._sum += values.sum(axis=(0, 1))
            self._sumsq += np.square(values).sum(axis=(0, 1))
            self._min = np.minimum(self._min, values.min(axis=(0, 1)))
            self._max = np.maximum(self._max, values.max(axis=(0, 1)))

    def result(self) -> dict[str, list]:
        mean = self._sum / self._pixel_count / 255.0
        mean_sq = self._sumsq / self._pixel_count / (255.0**2)
        nest = lambda values: [[[float(value)]] for value in values]  # noqa: E731
        return {
            "mean": nest(mean),
            "std": nest(np.sqrt(np.clip(mean_sq - np.square(mean), 0.0, None))),
            "max": nest(self._max / 255.0),
            "min": nest(self._min / 255.0),
            "count": [self._frame_count],
        }


class LeRobotV21Writer:
    """Write synchronized three-camera LeRobot v2.1 episodes.

    Column names, EEF layout, camera keys, parquet dtypes, and per-episode
    statistics all match the collect-studio real-robot export so a single
    starVLA data_config can consume both. Sim-only extras (trials.jsonl,
    expert_traces/, collection_manifest.json, video_checksums.jsonl) are
    additive and do not exist on the real-robot side.
    """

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
            raise FileExistsError(
                f"{root} is not empty; pass --overwrite or choose another dir"
            )
        self.data_dir = root / "data" / "chunk-000"
        self.video_root = root / "videos" / "chunk-000"
        self.meta_dir = root / "meta"
        self.trace_dir = self.meta_dir / "expert_traces"
        self._task_list: list[str] = []
        self._total_frames = 0
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        for video_key in (*VIDEO_KEYS, "preview"):
            (self.video_root / video_key).mkdir(parents=True, exist_ok=True)
        self._episodes_stats: list[dict] = []

    def _features(self) -> dict[str, dict]:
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
        joint_names = [f"{name}.pos" for name in JOINT_NAMES]
        features = {
            STATE_KEY: {"dtype": "float32", "shape": [6], "names": joint_names},
            ACTION_KEY: {"dtype": "float32", "shape": [6], "names": joint_names},
            EEF_STATE_KEY: {
                "dtype": "float32",
                "shape": [7],
                "names": list(EEF_POSE_NAMES),
            },
            EEF_ACTION_KEY: {
                "dtype": "float32",
                "shape": [7],
                "names": list(EEF_POSE_NAMES),
            },
            **{key: dict(video_feature) for key in VIDEO_KEYS},
        }
        scalar_dtypes = {
            "timestamp": "float32",
            "frame_index": "int64",
            "episode_index": "int64",
            "index": "int64",
            "task_index": "int64",
        }
        for name in INDEX_FEATURE_NAMES:
            features[name] = {"dtype": scalar_dtypes[name], "shape": [1], "names": None}
        return features

    def write_metadata(self, *, total_episodes: int) -> None:
        tasks = self._task_list or [""]
        info = {
            "codebase_version": CODEBASE_VERSION,
            "robot_type": "sim_so101",
            "total_episodes": total_episodes,
            "total_frames": self._total_frames,
            "total_tasks": len(tasks),
            "total_videos": total_episodes * len(VIDEO_KEYS),
            "total_chunks": 1,
            "chunks_size": CHUNKS_SIZE,
            "fps": self.fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": (
                "videos/chunk-{episode_chunk:03d}/{video_key}/"
                "episode_{episode_index:06d}.mp4"
            ),
            "features": self._features(),
            "units": build_dataset_units(),
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        with (self.meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as handle:
            for task_index, task in enumerate(tasks):
                handle.write(
                    json.dumps({"task_index": task_index, "task": task}) + "\n"
                )
        with (self.meta_dir / "episodes_stats.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for entry in self._episodes_stats:
                handle.write(json.dumps(entry) + "\n")
        (self.meta_dir / "modality.json").write_text(
            json.dumps(build_modality_json(), indent=2) + "\n"
        )

    def write_episode(
        self,
        *,
        episode_index: int,
        records: Iterable[StepRecord],
        save_preview: bool,
        task: str,
        trace_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Write one episode while streaming camera frames to the encoders."""
        if not task:
            raise ValueError("task instruction must not be empty")
        if trace_metadata is not None:
            reserved_trace_fields = {
                "frame_index",
                "stage",
                "tcp_pos",
                "target_pos",
                "env_success",
                "effective_success",
            }
            overlap = reserved_trace_fields.intersection(trace_metadata)
            if overlap:
                raise ValueError(
                    "trace metadata overlaps frame fields: "
                    + ", ".join(sorted(overlap))
                )
        if task not in self._task_list:
            self._task_list.append(task)
        task_index = self._task_list.index(task)
        episode_name = f"episode_{episode_index:06d}"
        rows: list[dict] = []
        trace: list[dict[str, Any]] = []
        image_stats = {
            key: _ImageStatsAccumulator(self.image_shape[2]) for key in VIDEO_KEYS
        }
        video_paths = {
            key: self.video_root / key / f"{episode_name}.mp4" for key in VIDEO_KEYS
        }
        if save_preview:
            video_paths["preview"] = (
                self.video_root / "preview" / f"{episode_name}.mp4"
            )

        with ExitStack() as stack:
            video_writers = {
                key: stack.enter_context(open_video_writer(path, self.fps))
                for key, path in video_paths.items()
            }
            for frame_index, record in enumerate(records):
                rows.append(
                    {
                        STATE_KEY: record.observation_state.tolist(),
                        ACTION_KEY: record.action.tolist(),
                        EEF_STATE_KEY: np.asarray(
                            record.eef_state, dtype=np.float64
                        ).tolist(),
                        EEF_ACTION_KEY: np.asarray(
                            record.eef_action, dtype=np.float64
                        ).tolist(),
                        "timestamp": frame_index / self.fps,
                        "frame_index": frame_index,
                        "episode_index": episode_index,
                        "index": self._total_frames + frame_index,
                        "task_index": task_index,
                    }
                )
                frames = {
                    WRIST_KEY: record.wrist_image,
                    LEFT_REAR_KEY: record.left_rear_image,
                    RIGHT_REAR_KEY: record.right_rear_image,
                }
                for key, frame in frames.items():
                    image_stats[key].update([frame])
                    video_writers[key].append_data(frame)
                if save_preview:
                    video_writers["preview"].append_data(
                        compose_frame(
                            [
                                CameraView("wrist", record.wrist_image),
                                CameraView("left_rear", record.left_rear_image),
                                CameraView("right_rear", record.right_rear_image),
                            ],
                            tile_w=320,
                            tile_h=228,
                            step=frame_index,
                            reward=record.metrics.get("reward", 0.0),
                            success=record.effective_success,
                        )
                    )
                trace.append(
                    {
                        "frame_index": frame_index,
                        "stage": record.stage,
                        "tcp_pos": record.tcp_pos,
                        "target_pos": record.target_pos,
                        "env_success": record.env_success,
                        "effective_success": record.effective_success,
                        **record.metrics,
                    }
                )

        frame_count = len(rows)
        if frame_count == 0:
            raise ValueError("episode must contain at least one frame")
        if trace_metadata is not None:
            overlap = set(trace[0]).intersection(trace_metadata)
            if overlap:
                raise ValueError(
                    "trace metadata overlaps record metrics: "
                    + ", ".join(sorted(overlap))
                )
            trace[0].update(trace_metadata)
        # Explicit pyarrow schema: fixed-size float32 lists, matching the
        # collect-studio export exactly (pandas would emit list<double>,
        # contradicting the float32 declared in info.json features).
        vector_widths = {
            STATE_KEY: len(JOINT_NAMES),
            ACTION_KEY: len(JOINT_NAMES),
            EEF_STATE_KEY: len(EEF_POSE_NAMES),
            EEF_ACTION_KEY: len(EEF_POSE_NAMES),
        }
        columns = {
            key: pa.array(
                [row[key] for row in rows], type=pa.list_(pa.float32(), width)
            )
            for key, width in vector_widths.items()
        }
        columns["timestamp"] = pa.array(
            [row["timestamp"] for row in rows], type=pa.float32()
        )
        for name in ("frame_index", "episode_index", "index", "task_index"):
            columns[name] = pa.array([row[name] for row in rows], type=pa.int64())
        pq.write_table(pa.table(columns), self.data_dir / f"{episode_name}.parquet")
        self._write_trace(episode_name, trace)
        checksums = {
            key: hashlib.sha256(video_paths[key].read_bytes()).hexdigest()
            for key in VIDEO_KEYS
        }
        if save_preview:
            checksums["preview"] = hashlib.sha256(video_paths["preview"].read_bytes()).hexdigest()
        validate_episode_files(
            self.root,
            episode_index,
            frame_count,
            checksums,
        )
        self._episodes_stats.append(
            {
                "episode_index": episode_index,
                "stats": self._episode_stats(rows, image_stats),
            }
        )
        self._total_frames += frame_count
        with (self.meta_dir / "video_checksums.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(
                json.dumps({"episode_index": episode_index, "sha256": checksums}) + "\n"
            )
        with (self.meta_dir / "episodes.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "episode_index": episode_index,
                        "tasks": [task],
                        "length": frame_count,
                    }
                )
                + "\n"
            )

    def _episode_stats(
        self,
        rows: list[dict],
        image_stats: dict[str, _ImageStatsAccumulator],
    ) -> dict[str, dict]:
        """Return per-episode statistics in the v2.1 episodes_stats.jsonl layout."""
        stats: dict[str, dict] = {}
        for key, dim in (
            (STATE_KEY, len(JOINT_NAMES)),
            (ACTION_KEY, len(JOINT_NAMES)),
            (EEF_STATE_KEY, len(EEF_POSE_NAMES)),
            (EEF_ACTION_KEY, len(EEF_POSE_NAMES)),
        ):
            accumulator = _VectorStatsAccumulator(dim)
            accumulator.update(np.asarray([row[key] for row in rows], dtype=np.float64))
            stats[key] = accumulator.result()
        for key in INDEX_FEATURE_NAMES:
            accumulator = _VectorStatsAccumulator(1)
            accumulator.update(
                np.asarray([[row[key]] for row in rows], dtype=np.float64)
            )
            stats[key] = accumulator.result()
        for key in VIDEO_KEYS:
            stats[key] = image_stats[key].result()
        return stats

    def _write_trace(self, episode_name: str, trace: list[dict[str, Any]]) -> None:
        (self.trace_dir / f"{episode_name}.json").write_text(
            json.dumps(trace, indent=2) + "\n"
        )

    def write_trial_result(
        self,
        *,
        attempt_index: int,
        trial: Any,
        success: bool,
        frame_count: int,
        episode_index: int | None = None,
        reject_reason: str | None = None,
        records: list[StepRecord] | None = None,
        trial_metadata: Mapping[str, Any] | None = None,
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
                "env_success": None
                if final_record is None
                else final_record.env_success,
                "effective_success": (
                    None if final_record is None else final_record.effective_success
                ),
                **({} if final_record is None else final_record.metrics),
            },
        }
        if trial_metadata is not None:
            overlap = set(row).intersection(trial_metadata)
            if overlap:
                raise ValueError(
                    "trial metadata overlaps result fields: "
                    + ", ".join(sorted(overlap))
                )
            row.update(trial_metadata)
        with (self.meta_dir / "trials.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


__all__ = [
    "ACTION_KEY",
    "EEF_ACTION_KEY",
    "EEF_POSE_NAMES",
    "EEF_STATE_KEY",
    "LEFT_REAR_KEY",
    "RIGHT_REAR_KEY",
    "STATE_KEY",
    "VIDEO_KEYS",
    "WRIST_KEY",
    "LeRobotV21Writer",
    "StepRecord",
    "build_dataset_units",
    "build_modality_json",
    "mat_to_euler",
    "open_video_writer",
    "validate_episode_files",
]
