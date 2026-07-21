"""Collect a 16-episode dev-only desk_place_all dataset for integration tests."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.recorder import VIDEO_KEYS, LeRobotV21Writer  # noqa: E402
from tasks.desk_place_all.expert.collect import scene_stratum, stratum_label  # noqa: E402
from tasks.desk_place_all.expert.expert import DATASET_FPS, collect_one_attempt  # noqa: E402
from tasks.desk_place_all.scene import COLLECTION_BOX_KINDS, sample_scene  # noqa: E402


def build_count_box_quotas(episodes: int) -> dict[tuple[int, str], int]:
    """Return a small balanced count/box quota table for dev-only data."""
    cells = [(count, box) for count in (1, 2, 3) for box in COLLECTION_BOX_KINDS]
    base, extra = divmod(episodes, len(cells))
    quotas = {cell: base for cell in cells}
    for cell in cells[:extra]:
        quotas[cell] += 1
    return quotas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--max-attempts", type=int, default=128)
    parser.add_argument("--seed", type=int, default=160000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/desk_place_all_lerobot_v21_tricam_white_20260718_dev16"),
    )
    parser.add_argument("--no-preview-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-seeds-scanned", type=int, default=5000)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_attempts < args.episodes:
        parser.error("--max-attempts must be >= --episodes")
    if args.max_seeds_scanned <= 0:
        parser.error("--max-seeds-scanned must be positive")
    return args


def main() -> None:
    args = parse_args()
    requested_quotas = build_count_box_quotas(args.episodes)
    remaining = Counter(requested_quotas)
    writer = LeRobotV21Writer(args.output_dir, fps=DATASET_FPS, overwrite=args.overwrite)
    successes = attempts = seeds_scanned = skipped_seeds = 0
    selected_episodes: list[dict] = []

    while (
        successes < args.episodes
        and attempts < args.max_attempts
        and seeds_scanned < args.max_seeds_scanned
    ):
        seed = args.seed + seeds_scanned
        seeds_scanned += 1
        scene = sample_scene(seed)
        count_box = (len(scene.shapes), scene.box_kind)
        if remaining[count_box] <= 0:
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
            stratum = scene_stratum(scene)
            remaining[count_box] -= 1
            writer.write_episode(
                episode_index=successes,
                records=result.records,
                save_preview=not args.no_preview_videos,
                task=result.trial.task_description,
            )
            selected_episodes.append(
                {
                    "episode_index": successes,
                    "seed": seed,
                    "count_box": f"N={count_box[0]}|box={count_box[1]}",
                    "stratum": stratum_label(stratum),
                }
            )
            print(
                f"saved dev episode={successes:06d} attempt={attempts} "
                f"seed={seed} stratum={stratum_label(stratum)} frames={len(result.records)}"
            )
            successes += 1
        else:
            print(
                f"discard dev attempt={attempts} seed={seed} "
                f"frames={len(result.records)} reason={result.reject_reason}"
            )
        del result
        gc.collect()

    if successes:
        writer.write_metadata(total_episodes=successes)
    manifest = {
        "schema": "lerobot_v21_tricam_dev16",
        "purpose": "dev_only_not_for_formal_training_or_eval",
        "video_keys": list(VIDEO_KEYS),
        "requested_episodes": args.episodes,
        "successful_episodes": successes,
        "attempts": attempts,
        "start_seed": args.seed,
        "seeds_scanned": seeds_scanned,
        "skipped_seeds": skipped_seeds,
        "requested_count_box_quotas": {
            f"N={key[0]}|box={key[1]}": value for key, value in requested_quotas.items()
        },
        "remaining_count_box_quotas": {
            f"N={key[0]}|box={key[1]}": value for key, value in remaining.items() if value
        },
        "selected_episodes": selected_episodes,
    }
    (writer.meta_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if successes < args.episodes:
        raise SystemExit(
            f"Only collected {successes}/{args.episodes} dev episodes "
            f"after {attempts} attempts and {seeds_scanned} scanned seeds."
        )
    print(f"done: wrote {successes} dev episodes from {attempts} attempts to {args.output_dir}")


if __name__ == "__main__":
    main()
