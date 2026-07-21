"""Repeat the randomized expert without rendering to measure rollout robustness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk_place_all.expert.expert import collect_one_attempt  # noqa: E402


def main() -> None:
    """Run consecutive seeds and report the strict expert success rate."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error("--attempts must be positive")

    rows = []
    for offset in range(args.attempts):
        seed = args.seed + offset
        result = collect_one_attempt(seed, record_images=False)
        row = {
            "seed": seed,
            "success": result.success,
            "reject_reason": result.reject_reason,
            "box_kind": result.trial.scene.box_kind,
            "shapes": list(result.trial.scene.shapes),
            "expert_results": result.trial.expert_results,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    successes = sum(row["success"] for row in rows)
    summary = {
        "attempts": args.attempts,
        "successes": successes,
        "success_rate": successes / args.attempts,
        "failed_seeds": [row["seed"] for row in rows if not row["success"]],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    raise SystemExit(0 if successes == args.attempts else 1)


if __name__ == "__main__":
    main()
