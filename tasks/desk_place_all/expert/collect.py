"""Collect successful desk_place_all demonstrations as LeRobot v2.1 episodes."""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.recorder import VIDEO_KEYS, LeRobotV21Writer  # noqa: E402
from tasks.desk_place_all.expert.expert import (  # noqa: E402
    DATASET_FPS,
    collect_one_attempt,
)
from tasks.desk_place_all.scene import (  # noqa: E402
    COLLECTION_BOX_KINDS,
    SHAPES,
    SceneSpec,
    sample_scene,
)

Stratum = tuple[int, str, str]


def scene_stratum(scene: SceneSpec) -> Stratum:
    """Return the count, box, and shape-combination stratum for one scene."""
    return len(scene.shapes), scene.box_kind, "+".join(scene.shapes)


def stratum_label(stratum: Stratum) -> str:
    """Serialize one stratum into a stable, readable manifest key."""
    count, box_kind, shapes = stratum
    return f"N={count}|box={box_kind}|shapes={shapes}"


def build_stratified_quotas(episodes: int) -> dict[Stratum, int]:
    """Build exact count/box quotas with near-balanced shape combinations."""
    if episodes <= 0 or episodes % 6:
        raise ValueError("stratified episode count must be a positive multiple of 6")
    per_count_box = episodes // 6
    quotas: Counter[Stratum] = Counter()
    for count in (1, 2, 3):
        signatures = tuple(itertools.combinations(SHAPES, count))
        for box_index, box_kind in enumerate(COLLECTION_BOX_KINDS):
            offset = box_index * per_count_box
            for slot in range(per_count_box):
                signature = "+".join(signatures[(offset + slot) % len(signatures)])
                quotas[(count, box_kind, signature)] += 1
    return dict(quotas)


def parse_args() -> argparse.Namespace:
    """Parse and validate the bounded collection CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/desk_place_all_lerobot_v2_smoke"),
    )
    parser.add_argument("--no-preview-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help=(
            "fill exact count/box quotas and near-balanced shape-combination quotas; "
            "--episodes must be divisible by 6"
        ),
    )
    parser.add_argument(
        "--max-seeds-scanned",
        type=int,
        default=None,
        help="upper bound for seed filtering (default: 50 * --max-attempts)",
    )
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_attempts < args.episodes:
        parser.error("--max-attempts must be >= --episodes")
    if args.stratified and args.episodes % 6:
        parser.error("--episodes must be divisible by 6 with --stratified")
    if args.max_seeds_scanned is not None and args.max_seeds_scanned <= 0:
        parser.error("--max-seeds-scanned must be positive")
    return args


def main() -> None:
    """Collect successful attempts and finalize dataset metadata."""
    args = parse_args()
    writer = LeRobotV21Writer(
        args.output_dir,
        fps=DATASET_FPS,
        overwrite=args.overwrite,
    )
    successes = 0
    attempts = 0
    seeds_scanned = 0
    skipped_seeds = 0
    max_seeds_scanned = args.max_seeds_scanned or 50 * args.max_attempts
    requested_quotas = build_stratified_quotas(args.episodes) if args.stratified else {}
    remaining_quotas = dict(requested_quotas)
    selected_episodes = []
    while (
        successes < args.episodes
        and attempts < args.max_attempts
        and seeds_scanned < max_seeds_scanned
    ):
        seed = args.seed + seeds_scanned
        seeds_scanned += 1
        stratum = scene_stratum(sample_scene(seed))
        if args.stratified and remaining_quotas.get(stratum, 0) == 0:
            skipped_seeds += 1
            continue
        result = collect_one_attempt(seed)
        attempts += 1
        writer.write_trial_result(
            attempt_index=attempts,
            episode_index=successes if result.success else None,
            trial=result.trial,
            success=result.success,
            frame_count=len(result.records),
            reject_reason=result.reject_reason,
            records=result.records,
        )
        if result.success:
            if args.stratified:
                remaining_quotas[stratum] -= 1
            writer.write_episode(
                episode_index=successes,
                records=result.records,
                save_preview=not args.no_preview_videos,
                task=result.trial.task_description,
            )
            print(
                f"saved episode={successes:06d} attempt={attempts} "
                f"seed={seed} stratum={stratum_label(stratum)} "
                f"frames={len(result.records)}"
            )
            selected_episodes.append(
                {
                    "episode_index": successes,
                    "seed": seed,
                    "stratum": stratum_label(stratum),
                }
            )
            successes += 1
        else:
            print(
                f"discard attempt={attempts} seed={seed} "
                f"frames={len(result.records)} reason={result.reject_reason}"
            )
        del result
        gc.collect()

    if successes:
        writer.write_metadata(total_episodes=successes)
    achieved_quotas = {
        stratum_label(key): requested_quotas[key] - remaining_quotas[key]
        for key in requested_quotas
    }
    manifest = {
        "schema": "lerobot_v2_tricam",
        "video_keys": list(VIDEO_KEYS),
        "mode": "stratified" if args.stratified else "sequential",
        "requested_episodes": args.episodes,
        "successful_episodes": successes,
        "attempts": attempts,
        "start_seed": args.seed,
        "seeds_scanned": seeds_scanned,
        "skipped_seeds": skipped_seeds,
        "requested_quotas": {stratum_label(key): value for key, value in requested_quotas.items()},
        "achieved_quotas": achieved_quotas,
        "remaining_quotas": {
            stratum_label(key): value for key, value in remaining_quotas.items() if value
        },
        "selected_episodes": selected_episodes,
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    if successes < args.episodes:
        raise SystemExit(
            f"Only collected {successes}/{args.episodes} successful episodes "
            f"after {attempts} attempts and {seeds_scanned} scanned seeds."
        )
    print(
        f"done: wrote {successes} successful episodes from {attempts} attempts to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
