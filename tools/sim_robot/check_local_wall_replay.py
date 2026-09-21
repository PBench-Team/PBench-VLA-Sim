"""Compare local DESK wall pairs with the legacy no-pair model on archived actions."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import tasks.assets.desk.model as desk_model
from tools.replay_dataset_actions import _dataset_fps, _metadata, _worker


def _without_pairs(_boxes):
    return ""


def _sample(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["scene_id"], int(row["task_index"]), row["layout_id"])
        groups[key].append(row)
    selected = []
    for key in sorted(groups):
        values = groups[key]
        selected.extend((values[0], values[len(values) // 2]))
    return selected


def _run(root: Path, selected, *, legacy: bool):
    original = desk_model._gripper_box_wall_pairs_xml
    if legacy:
        desk_model._gripper_box_wall_pairs_xml = _without_pairs
    try:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=8, mp_context=context) as pool:
            futures = [
                pool.submit(
                    _worker, "desk01", str(root), row, "pos_action", _dataset_fps(root)
                )
                for row in selected
            ]
            return sorted((future.result() for future in futures), key=lambda row: row["episode_index"])
    finally:
        desk_model._gripper_box_wall_pairs_xml = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selected = _sample(_metadata(args.dataset_root, "desk01"))
    runs = {
        "legacy_no_pairs": _run(args.dataset_root, selected, legacy=True),
        "local_wall_pairs": _run(args.dataset_root, selected, legacy=False),
    }
    result = {
        "description": "Stratified archived DESK pos_action replay at dataset rate",
        "selection": "first and midpoint episode of every (scene, task_index, layout_id)",
        "dataset_root": str(args.dataset_root.resolve()),
        "episodes": [int(row["episode_index"]) for row in selected],
        "runs": runs,
        "summary": {
            name: {
                "successes": sum(bool(row["success"]) for row in rows),
                "episodes": len(rows),
                "hard_failures": sum(bool(row.get("hard_failure")) for row in rows),
                "failed_episode_indices": [
                    int(row["episode_index"]) for row in rows if not row["success"]
                ],
            }
            for name, rows in runs.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
