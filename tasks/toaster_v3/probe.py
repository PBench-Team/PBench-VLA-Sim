"""Replay one real clip under a furniture-pose policy."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from tasks.toaster_v2.catalog import get_task, is_covered
from tasks.toaster_v2.replay.clips import RealClip
from tasks.toaster_v3.bread import BreadShift, instance_for_probe
from tasks.toaster_v3.layout import layout_bread, layout_shift, scene_for_pose
from tasks.toaster_v3.pose import PoseShift, shift_from_fit, shift_from_residual

Policy = Literal[
    "v2_control",
    "open_loop",
    "frozen",
    "furniture_from_residual",
    "furniture_from_fit",
    "furniture",
]
POLICIES: tuple[Policy, ...] = (
    "v2_control",
    "open_loop",
    "frozen",
    "furniture_from_residual",
    "furniture_from_fit",
    "furniture",
)


def pose_for_policy(
    layout_id: int, policy: str, pose: PoseShift | None = None
) -> PoseShift:
    if pose is not None:
        return pose.clamped().rounded()
    if policy == "frozen":
        return layout_shift(layout_id)
    if policy in {"furniture_from_residual", "furniture"}:
        return shift_from_residual(layout_id)
    if policy == "furniture_from_fit":
        return shift_from_fit(layout_id)
    return PoseShift()


def bread_for_policy(
    layout_id: int, policy: str, bread: BreadShift | None = None
) -> BreadShift:
    if bread is not None:
        return bread.clamped().rounded()
    if policy == "frozen":
        return layout_bread(layout_id)
    return BreadShift()


def run_task_probe(
    task_id: str,
    *,
    layout_id: int,
    episode: int | None = None,
    clip: RealClip | None = None,
    policy: str = "frozen",
    pose: PoseShift | None = None,
    bread: BreadShift | None = None,
    grip_squeeze_rad: float = 0.0,
    output_path: Path | None = None,
    save_individual_views: bool = True,
    save_desk_top_view: bool = False,
) -> dict[str, Any]:
    """Replay one clip.  ``v2_control`` delegates to toaster_v2 unchanged."""

    if policy not in POLICIES:
        raise ValueError(f"unknown toaster_v3 policy {policy!r}")
    if not is_covered(layout_id, task_id):
        raise KeyError(
            f"{task_id} is not defined for layout {layout_id}: the real dataset "
            "has no episode of it (catalog.REAL_DATASET_LAYOUTS)"
        )
    if policy == "v2_control":
        from tasks.toaster_v2.expert.probe import run_task_probe as run_v2

        result = run_v2(
            task_id,
            layout_id=layout_id,
            episode=episode,
            clip=clip,
            output_path=output_path,
            save_individual_views=save_individual_views,
            save_desk_top_view=save_desk_top_view,
        )
        result["policy"] = policy
        result["pose"] = PoseShift().to_dict()
        result["bread"] = BreadShift().to_dict()
        result["refine"] = True
        result["tool_residual"] = "layout"
        return result

    from tasks.toaster_v2.expert.probe import AlignRecorder
    from tasks.toaster_v2.replay.clips import clip_for, clip_for_episode
    from tasks.toaster_v2.replay.runner import replay_task
    from tasks.toaster_v3.environment import make_env
    from tasks.toaster_v3.grip import extra_grip_squeeze
    from tasks.toaster_v3.residual import without_tool_residual

    spec = get_task(task_id)
    resolved = pose_for_policy(layout_id, policy, pose)
    resolved_bread = bread_for_policy(layout_id, policy, bread)
    if clip is None:
        clip = (
            clip_for_episode(layout_id, task_id, episode)
            if episode is not None
            else clip_for(layout_id, task_id)
        )
    scene = scene_for_pose(layout_id, resolved)
    env = make_env(
        scene,
        instance=instance_for_probe(spec, scene, resolved_bread),
        table_z_m=resolved.table_z_m,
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
        with without_tool_residual(), extra_grip_squeeze(grip_squeeze_rad):
            replay = replay_task(env, spec, clip=clip, recorder=recorder, refine=False)
        result = {
            "success": replay.success,
            "task_id": task_id,
            "layout_id": layout_id,
            "instruction": spec.instruction,
            "initial_profile": spec.initial_profile,
            "replay": replay.to_dict(),
        }
    except KeyError as error:
        result = {
            "success": False,
            "task_id": task_id,
            "layout_id": layout_id,
            "instruction": spec.instruction,
            "initial_profile": spec.initial_profile,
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
            "initial_profile": spec.initial_profile,
            "error_stage": recorder.stage,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        result["diagnostics"] = recorder.close()
        result["total_duration_s"] = perf_counter() - started
        env.close()
    result["policy"] = policy
    result["pose"] = resolved.to_dict()
    result["bread"] = resolved_bread.to_dict()
    result["refine"] = False
    result["tool_residual"] = "zero"
    result["grip_squeeze_rad"] = float(grip_squeeze_rad)
    return result


__all__ = [
    "POLICIES",
    "Policy",
    "bread_for_policy",
    "pose_for_policy",
    "run_task_probe",
]
