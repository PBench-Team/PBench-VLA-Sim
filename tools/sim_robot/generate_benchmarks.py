"""Generate fixed DESK01 suites after authoritative 250-step physics validation."""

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
PROFILES = {
    "desk01_guided_v1": {
        "sampling_mode": "initial_clearance_guided",
        "bases": {"D1": 1_200_000, "D2": 1_300_000},
    },
    "desk01_fixed_boxes_v1": {
        "sampling_mode": "fixed_boxes",
        "bases": {"D1": 1_400_000, "D2": 1_500_000},
    },
}


def select_episodes(sampling_mode: str, bases: dict[str, int], count: int) -> tuple[list, dict]:
    from tasks.desk01.catalog import get_scene
    from tasks.desk01.layout import instantiate_scene
    from tasks.desk01.validation import validate_instance_physics

    episodes = []
    checked = {}
    for scene_id in ("D1", "D2"):
        scene = get_scene(scene_id)
        selected = 0
        candidates = 0
        while selected < count and candidates < 10_000:
            seed = bases[scene_id] + candidates
            candidates += 1
            try:
                instance = instantiate_scene(
                    scene,
                    seed,
                    task_index=0,
                    sampling_mode=sampling_mode,
                )
                report = validate_instance_physics(instance, scene=scene, settle_steps=250)
            except (RuntimeError, ValueError, FloatingPointError):
                continue
            if not report.passed:
                continue
            episodes.append(
                {
                    "episode_id": f"{scene_id}_seed_{seed}",
                    "scene_id": scene_id,
                    "task_index": 0,
                    "layout_seed": seed,
                }
            )
            selected += 1
        if selected != count:
            raise RuntimeError(f"found only {selected}/{count} valid layouts for {scene_id}")
        checked[scene_id] = candidates
    return episodes, checked


def document(suite_id: str, profile: dict, episodes: list, checked: dict) -> dict:
    return {
        "schema": "so101-sim-benchmark-v1",
        "suite_id": suite_id,
        "task": "desk01",
        "sampling_mode": profile["sampling_mode"],
        "generation": {
            "settle_physics_steps": 250,
            "reserved_seed_bases": profile["bases"],
            "candidates_checked": checked,
        },
        "control_profile": CONTROL_PROFILE,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    os.environ.setdefault("MUJOCO_GL", "egl")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suite_id, profile in PROFILES.items():
        episodes, checked = select_episodes(
            profile["sampling_mode"],
            profile["bases"],
            25,
        )
        full = document(suite_id, profile, episodes, checked)
        smoke_id = suite_id.replace("_v1", "_smoke_v1")
        smoke_episodes = [
            next(item for item in episodes if item["scene_id"] == scene_id)
            for scene_id in ("D1", "D2")
        ]
        smoke = document(smoke_id, profile, smoke_episodes, checked)
        for value in (full, smoke):
            path = args.output_dir / f"{value['suite_id']}.json"
            path.write_text(
                json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(path)


if __name__ == "__main__":
    main()
