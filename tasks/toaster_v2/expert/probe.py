"""Single-task alignment probe: replay the reference real clip onto a frozen layout."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco
import numpy as np

from tasks.common.cadence import BASE_CONTROL_HZ, frames
from tasks.common.scene_base import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    TABLE_DEPTH_M,
    TaskCameraRenderer,
    make_renderer,
)
from tasks.toaster_v2.catalog import get_task, initial_profile_for, is_covered
from tasks.toaster_v2.environment import make_env
from tasks.toaster_v2.instance import instance_for_task
from tasks.toaster_v2.layout import scene_for_layout
from tasks.toaster_v2.replay.clips import RealClip
from tasks.toaster_v2.replay.runner import replay_task

MISSING_CLIP_VIDEO_FRAMES = frames(3.0)


class AlignRecorder:
    """Record one 30 Hz preview and three frame-synchronized camera videos."""

    def __init__(
        self,
        model: mujoco.MjModel,
        output_path: Path | None,
        *,
        save_individual_views: bool,
        save_desk_top_view: bool = False,
        every_control_frames: int = 1,
    ):
        if every_control_frames < 1:
            raise ValueError("every_control_frames must be positive")
        self.model = model
        self.output_path = output_path
        self.every = every_control_frames
        self.stage = "initial"
        self.stage_changes: list[dict[str, Any]] = []
        self.control_frame_index = 0
        self.video_frame_count = 0
        self.renderer: TaskCameraRenderer | None = None
        self.desk_top_renderer: mujoco.Renderer | None = None
        self.desk_top_camera: mujoco.MjvCamera | None = None
        self.desk_top_option: mujoco.MjvOption | None = None
        self.preview_writer: Any | None = None
        self.view_writers: dict[str, Any] = {}
        self.video_paths: dict[str, str] = {}
        if output_path is None:
            return

        import imageio

        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.renderer = TaskCameraRenderer(model)
        self.preview_writer = imageio.get_writer(
            output_path,
            fps=BASE_CONTROL_HZ,
            codec="libx264",
            quality=7,
            ffmpeg_params=["-threads", "1"],
        )
        self.video_paths["preview"] = str(output_path)
        if save_individual_views:
            for role in ("wrist", "left_rear", "right_rear"):
                path = output_path.with_name(f"{output_path.stem}_{role}.mp4")
                self.view_writers[role] = imageio.get_writer(
                    path,
                    fps=BASE_CONTROL_HZ,
                    codec="libx264",
                    quality=7,
                    ffmpeg_params=["-threads", "1"],
                )
                self.video_paths[role] = str(path)
        if save_desk_top_view:
            path = output_path.with_name(f"{output_path.stem}_desk_top.mp4")
            self.view_writers["desk_top"] = imageio.get_writer(
                path,
                fps=BASE_CONTROL_HZ,
                codec="libx264",
                quality=7,
                ffmpeg_params=["-threads", "1"],
            )
            self.video_paths["desk_top"] = str(path)
            self.desk_top_renderer = make_renderer(
                model,
                height=CAMERA_HEIGHT,
                width=CAMERA_WIDTH,
            )
            self.desk_top_camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self.desk_top_camera)
            self.desk_top_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.desk_top_camera.lookat[:] = (0.0, TABLE_DEPTH_M / 2.0, 0.0)
            self.desk_top_camera.distance = 0.620
            self.desk_top_camera.azimuth = 0.0
            self.desk_top_camera.elevation = -90.0
            self.desk_top_option = mujoco.MjvOption()
            self.desk_top_option.geomgroup[3] = 0

    def set_stage(
        self,
        stage: str,
        *,
        target: str | None = None,
        step_index: int | None = None,
    ) -> None:
        if stage != self.stage:
            self.stage_changes.append(
                {
                    "stage": stage,
                    "target": target,
                    "step_index": step_index,
                    "control_frame_index": self.control_frame_index,
                    "video_frame_index": self.video_frame_count,
                }
            )
        self.stage = stage

    def before_step(self, _data: mujoco.MjData) -> None:
        return

    def capture(self, data: mujoco.MjData) -> None:
        if (
            self.preview_writer is not None
            and self.control_frame_index % self.every == 0
        ):
            assert self.renderer is not None
            images = self.renderer.render(data)
            roles = {
                "wrist": images["wrist_camera"],
                "left_rear": images["overhead_left_camera"],
                "right_rear": images["overhead_right_camera"],
            }
            if "desk_top" in self.view_writers:
                assert self.desk_top_renderer is not None
                assert self.desk_top_camera is not None
                assert self.desk_top_option is not None
                self.desk_top_renderer.update_scene(
                    data,
                    camera=self.desk_top_camera,
                    scene_option=self.desk_top_option,
                )
                roles["desk_top"] = self.desk_top_renderer.render().copy()
            self.preview_writer.append_data(
                np.hstack(
                    [roles["wrist"], roles["left_rear"], roles["right_rear"]]
                )
            )
            for role, writer in self.view_writers.items():
                writer.append_data(roles[role])
            self.video_frame_count += 1
        self.control_frame_index += 1

    def close(self) -> dict[str, Any]:
        if self.preview_writer is not None:
            self.preview_writer.close()
            self.preview_writer = None
        for writer in self.view_writers.values():
            writer.close()
        self.view_writers.clear()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.desk_top_renderer is not None:
            self.desk_top_renderer.close()
            self.desk_top_renderer = None
        return {
            "video_paths": dict(self.video_paths),
            "video_frame_count": self.video_frame_count,
            "control_frame_count": self.control_frame_index,
            "stage_changes": list(self.stage_changes),
        }


def run_task_probe(
    task_id: str,
    *,
    layout_id: int,
    episode: int | None = None,
    clip: RealClip | None = None,
    output_path: Path | None = None,
    save_individual_views: bool = True,
    save_desk_top_view: bool = False,
) -> dict[str, Any]:
    """Replay one real clip of a catalog task from its own initial state.

    ``episode`` selects a clip from the cell pool.  Omitted, the reference clip
    is used, which is the baseline gate.
    """

    spec = get_task(task_id)
    if not is_covered(layout_id, task_id):
        raise KeyError(
            f"{task_id} is not defined for layout {layout_id}: the real dataset "
            "has no episode of it (catalog.REAL_DATASET_LAYOUTS)"
        )
    if clip is None and episode is not None:
        from tasks.toaster_v2.replay.clips import clip_for_episode

        clip = clip_for_episode(layout_id, task_id, episode)
    source_episode = clip.episode if clip is not None else episode
    initial_profile = initial_profile_for(
        layout_id, task_id, episode=source_episode
    )
    scene = scene_for_layout(layout_id)
    env = make_env(
        scene=scene,
        instance=instance_for_task(spec, scene=scene, episode=source_episode),
    )
    recorder = AlignRecorder(
        env.model,
        output_path,
        save_individual_views=save_individual_views,
        save_desk_top_view=save_desk_top_view,
    )
    result: dict[str, Any]
    started = perf_counter()
    try:
        replay = replay_task(env, spec, clip=clip, recorder=recorder)
        result = {
            "success": replay.success,
            "task_id": task_id,
            "layout_id": layout_id,
            "instruction": spec.instruction,
            "initial_profile": initial_profile,
            "replay": replay.to_dict(),
        }
    except KeyError as error:
        # No reference clip for this cell: record the initial state so the video
        # contract still holds, and say so instead of moving the arm.
        recorder.set_stage("missing_clip", target=None, step_index=None)
        if output_path is not None:
            for _ in range(MISSING_CLIP_VIDEO_FRAMES * recorder.every):
                mujoco.mj_step(env.model, env.data)
                recorder.capture(env.data)
        result = {
            "success": False,
            "task_id": task_id,
            "layout_id": layout_id,
            "instruction": spec.instruction,
            "initial_profile": initial_profile,
            "error_stage": "clip",
            "error": str(error),
            "execution_started": False,
        }
    except Exception as error:
        result = {
            "success": False,
            "task_id": task_id,
            "layout_id": layout_id,
            "instruction": spec.instruction,
            "initial_profile": initial_profile,
            "error_stage": recorder.stage,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        result["diagnostics"] = recorder.close()
        result["total_duration_s"] = perf_counter() - started
        env.close()
    return result


S2Recorder = AlignRecorder

__all__ = ["AlignRecorder", "S2Recorder", "run_task_probe"]
