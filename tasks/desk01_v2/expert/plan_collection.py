"""Execute one task's ordered segments from the DESK01 v2 collection plan."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from tasks.desk01_v2.collection_plan import PLAN_PATH, get_task_plan
from tasks.desk01_v2.expert.collection import collect
from tasks.desk01_v2.expert.config import CollectionConfig
from tasks.desk01_v2.expert.merge import merge_shards


def collect_task_from_plan(
    scene_id: str,
    task_index: int,
    output_dir: Path,
    *,
    plan_path: Path = PLAN_PATH,
    no_preview_videos: bool = False,
) -> dict[str, Any]:
    """Collect plan segments in order and merge them into one task dataset."""
    task = get_task_plan(scene_id, task_index, path=plan_path)
    output_dir = output_dir.resolve()

    def config(segment: dict[str, Any], target: Path) -> CollectionConfig:
        return CollectionConfig(
            output_dir=target,
            episodes=int(segment["episodes"]),
            max_attempts=int(segment["max_attempts"]),
            seed=int(segment["seed"]),
            sampling_mode=str(segment["sampling_mode"]),
            layout_id=str(segment["layout_id"]),
            object_order=str(segment["object_order"]),
            scene_ids=(scene_id,),
            task_indices=(task_index,),
            no_preview_videos=no_preview_videos,
        )

    if len(task["segments"]) == 1:
        return collect(config(task["segments"][0], output_dir))

    staging_root = output_dir.parent / f".{output_dir.name}_segments"
    if output_dir.exists() or staging_root.exists():
        raise FileExistsError("output or plan staging directory already exists")
    staging_root.mkdir(parents=True)
    segment_dirs: list[Path] = []
    for segment in task["segments"]:
        segment_dir = staging_root / (
            f"segment_{int(segment['sequence']):02d}_{segment['layout_id']}_lerobot_v21"
        )
        collect(config(segment, segment_dir))
        segment_dirs.append(segment_dir)
    manifest = merge_shards(
        segment_dirs,
        output_dir,
        expected_episodes=int(task["total_episodes"]),
    )
    shutil.rmtree(staging_root)
    return manifest


__all__ = ["collect_task_from_plan"]
