"""Compare two grasp-sweep JSONL files that contain the same sampled poses."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        payload = json.loads(line)
        if set(payload) != {"summary"} and "retention_success" in payload:
            rows.append(payload)
    return rows


def _metrics(rows: list[dict]) -> dict:
    denominator = len(rows)
    return {
        "initial_valid": denominator,
        "plannable": sum(bool(row["candidate_attempts"]) for row in rows),
        "top1_acquisition_successes": sum(
            row["acquisition_success"] for row in rows
        ),
        "top1_retention_successes": sum(
            row["retention_success"] for row in rows
        ),
        "retention_success_at_2": sum(
            row.get("retention_success_at_2", False) for row in rows
        ),
        "top1_cycle_successes": sum(row["cycle_success"] for row in rows),
    }


def compare_rollouts(baseline: list[dict], experiment: list[dict]) -> dict:
    def key(row: dict) -> tuple[str, str, int]:
        return (
            row["shape"],
            row["cell"],
            row["proposal_index"],
        )

    baseline_by_key = {key(row): row for row in baseline}
    experiment_by_key = {key(row): row for row in experiment}
    if set(baseline_by_key) != set(experiment_by_key):
        difference = sorted(set(baseline_by_key) ^ set(experiment_by_key))
        raise ValueError(f"sampled pose keys differ: {difference[:10]}")

    by_shape: dict[str, dict] = {}
    for shape in sorted({item[0] for item in baseline_by_key}):
        shape_keys = [
            item for item in baseline_by_key if item[0] == shape
        ]
        base_rows = [baseline_by_key[item] for item in shape_keys]
        experiment_rows = [experiment_by_key[item] for item in shape_keys]
        transitions: Counter[str] = Counter()
        changed_candidates = []
        by_cell_rows: dict[str, tuple[list[dict], list[dict]]] = defaultdict(
            lambda: ([], [])
        )
        for item, base, changed in zip(
            shape_keys,
            base_rows,
            experiment_rows,
            strict=True,
        ):
            if (
                base["center_xy_m"] != changed["center_xy_m"]
                or base["yaw_rad"] != changed["yaw_rad"]
            ):
                raise ValueError(f"pose values differ for {item}")
            transitions[
                f"{base['retention_success']}_to_"
                f"{changed['retention_success']}"
            ] += 1
            base_candidate = (
                None
                if not base["candidate_attempts"]
                else base["candidate_attempts"][0]["candidate_id"]
            )
            experiment_candidate = (
                None
                if not changed["candidate_attempts"]
                else changed["candidate_attempts"][0]["candidate_id"]
            )
            if base_candidate != experiment_candidate:
                changed_candidates.append(
                    {
                        "cell": item[1],
                        "proposal_index": item[2],
                        "baseline_candidate": base_candidate,
                        "experiment_candidate": experiment_candidate,
                        "baseline_retention": base["retention_success"],
                        "experiment_retention": changed[
                            "retention_success"
                        ],
                        "baseline_at_2": base.get(
                            "retention_success_at_2",
                            False,
                        ),
                        "experiment_at_2": changed.get(
                            "retention_success_at_2",
                            False,
                        ),
                    }
                )
            by_cell_rows[item[1]][0].append(base)
            by_cell_rows[item[1]][1].append(changed)
        by_shape[shape] = {
            "baseline": _metrics(base_rows),
            "experiment": _metrics(experiment_rows),
            "top1_retention_transitions": dict(sorted(transitions.items())),
            "top1_candidate_changed": len(changed_candidates),
            "changed_candidates": changed_candidates,
            "by_cell": {
                cell: {
                    "baseline": _metrics(rows[0]),
                    "experiment": _metrics(rows[1]),
                }
                for cell, rows in sorted(by_cell_rows.items())
            },
        }
    return {"by_shape": by_shape}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = compare_rollouts(
        _rows(args.baseline),
        _rows(args.experiment),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
