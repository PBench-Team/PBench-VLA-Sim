"""Generate DESK01 v2 suites after authoritative 250-step physics validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CONTROL_PROFILE = {
    "execute_horizon": 8,
    "action_ema_alpha": 1.0,
    "max_policy_steps": 1000,
    "final_settle_steps": 100,
    "inference_seed": 42,
}


def select_episodes(count: int) -> tuple[list[dict], dict[str, int]]:
    from tasks.desk01_v2.catalog import get_scene
    from tasks.desk01_v2.collection_plan import load_collection_plan
    from tasks.desk01_v2.layout import instantiate_scene
    from tasks.desk01_v2.validation import validate_instance_physics

    episodes: list[dict] = []
    checked: dict[str, int] = {}
    plan = load_collection_plan()
    for scene_row in plan["scenes"]:
        scene_id = scene_row["scene_id"]
        scene = get_scene(scene_id)
        for task_row in scene_row["tasks"]:
            task_index = int(task_row["task_index"])
            for segment in task_row["segments"]:
                layout_id = str(segment["layout_id"])
                sampling_mode = str(segment["sampling_mode"])
                base_seed = int(segment["seed"]) + 1_000_000
                selected = 0
                candidates = 0
                while selected < count and candidates < 10_000:
                    seed = base_seed + candidates
                    candidates += 1
                    try:
                        instance = instantiate_scene(
                            scene,
                            seed,
                            task_index=task_index,
                            sampling_mode=sampling_mode,
                            layout_id=layout_id,
                        )
                        report = validate_instance_physics(
                            instance,
                            scene=scene,
                            settle_steps=250,
                        )
                    except (RuntimeError, ValueError, FloatingPointError):
                        continue
                    if not report.passed:
                        continue
                    episodes.append(
                        {
                            "episode_id": (
                                f"{scene_id}_task{task_index}_{layout_id}_seed_{seed}"
                            ),
                            "scene_id": scene_id,
                            "task_index": task_index,
                            "layout_seed": seed,
                            "sampling_mode": sampling_mode,
                            "layout_id": layout_id,
                        }
                    )
                    selected += 1
                key = f"{scene_id}/task{task_index}/{layout_id}"
                if selected != count:
                    raise RuntimeError(
                        f"found only {selected}/{count} layouts for {key}"
                    )
                checked[key] = candidates
    return episodes, checked


def document(suite_id: str, episodes: list[dict], checked: dict[str, int]) -> dict:
    return {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": suite_id,
        "task": "desk01_v2",
        "sampling_mode": "per_episode",
        "generation": {
            "settle_physics_steps": 250,
            "selection": "collection_plan_segments_v1",
            "candidates_checked": checked,
        },
        "control_profile": CONTROL_PROFILE,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-segment", type=int, default=25)
    args = parser.parse_args()
    if args.episodes_per_segment <= 0:
        raise ValueError("episodes-per-segment must be positive")
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    os.environ.setdefault("MUJOCO_GL", "egl")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    episodes, checked = select_episodes(args.episodes_per_segment)
    full = document("desk01_v2_task_layout_v1", episodes, checked)
    smoke_first: dict[tuple[str, int, str], dict] = {}
    for episode in episodes:
        key = (
            episode["scene_id"],
            int(episode["task_index"]),
            episode["layout_id"],
        )
        smoke_first.setdefault(key, episode)
    smoke = document(
        "desk01_v2_task_layout_smoke_v1",
        list(smoke_first.values()),
        checked,
    )
    for value in (full, smoke):
        path = args.output_dir / f"{value['suite_id']}.json"
        path.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(path)


if __name__ == "__main__":
    main()
