"""Compare toaster top-cover pairs with legacy physics on archived actions."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import tasks.assets.toaster.model as toaster_model
from tools.replay_dataset_actions import _dataset_fps, _metadata, _worker

ALL_GRIPPER_GEOMS = (
    "fixed_jaw_box1",
    "fixed_jaw_box2",
    "fixed_jaw_box3",
    "fixed_jaw_box4",
    "fixed_jaw_box5",
    "fixed_jaw_box6",
    "fixed_jaw_box7",
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
    "fixed_jaw_mesh0",
    "moving_jaw_box1",
    "moving_jaw_box2",
    "moving_jaw_box3",
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
    "moving_jaw_mesh0",
    "moving_jaw_mesh1",
)
EVIDENCED_FIXED_GEOMS = toaster_model.TOASTER_RELEASE_ROBOT_GEOMS
ROBOT_SCOPES = {
    "all": ALL_GRIPPER_GEOMS,
    "fixed": tuple(
        name for name in ALL_GRIPPER_GEOMS if name.startswith("fixed_jaw")
    ),
    "evidenced": EVIDENCED_FIXED_GEOMS,
}


def _without_pairs() -> str:
    return ""


def _sample(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(str(row["task_id"]), int(row["layout_id"]))].append(row)
    selected = []
    for key in sorted(groups):
        values = sorted(groups[key], key=lambda row: int(row["episode_index"]))
        selected.extend((values[0], values[len(values) // 2]))
    return selected


def _run(root: Path, selected, *, scope: str | None, workers: int):
    original_helper = toaster_model._robot_top_cover_release_pairs_xml
    original_geoms = toaster_model.TOASTER_RELEASE_ROBOT_GEOMS
    if scope is None:
        toaster_model._robot_top_cover_release_pairs_xml = _without_pairs
    else:
        toaster_model.TOASTER_RELEASE_ROBOT_GEOMS = ROBOT_SCOPES[scope]
    try:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            futures = [
                pool.submit(
                    _worker,
                    "toaster",
                    str(root),
                    row,
                    "pos_action",
                    _dataset_fps(root),
                )
                for row in selected
            ]
            return sorted(
                (future.result() for future in futures),
                key=lambda row: int(row["episode_index"]),
            )
    finally:
        toaster_model.TOASTER_RELEASE_ROBOT_GEOMS = original_geoms
        toaster_model._robot_top_cover_release_pairs_xml = original_helper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Replay every archived episode instead of the stratified sample",
    )
    parser.add_argument(
        "--candidate-scopes",
        nargs="+",
        choices=tuple(ROBOT_SCOPES),
        default=("all",),
        help="Robot geom sets to compare with the no-pair baseline",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    metadata = _metadata(args.dataset_root, "toaster")
    selected = metadata if args.all else _sample(metadata)
    runs = {
        "legacy_no_pairs": _run(
            args.dataset_root, selected, scope=None, workers=args.workers
        )
    }
    for scope in args.candidate_scopes:
        runs[f"local_top_cover_pairs_{scope}"] = _run(
            args.dataset_root, selected, scope=scope, workers=args.workers
        )
    summaries = {
        name: {
            "successes": sum(bool(row["success"]) for row in rows),
            "episodes": len(rows),
            "hard_failures": sum(bool(row.get("hard_failure")) for row in rows),
            "failed_episode_indices": [
                int(row["episode_index"]) for row in rows if not row["success"]
            ],
        }
        for name, rows in runs.items()
    }
    result = {
        "description": "Stratified archived toaster pos_action replay at dataset rate",
        "selection": (
            "all archived episodes"
            if args.all
            else "first and midpoint episode of every (task_id, layout_id)"
        ),
        "dataset_root": str(args.dataset_root.resolve()),
        "episodes": [int(row["episode_index"]) for row in selected],
        "candidate_robot_scopes": {
            scope: list(ROBOT_SCOPES[scope]) for scope in args.candidate_scopes
        },
        "runs": runs,
        "summary": summaries,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
