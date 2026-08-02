"""Build an experimental v3 calibration from Phase B all-candidate rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.desk01.grasp_reliability import radial_alignment_bin  # noqa: E402


def build_v3_calibration(
    base: dict[str, Any],
    rows: list[dict[str, Any]],
    radial_shapes: set[str] | None = None,
) -> dict[str, Any]:
    if base.get("schema") != "desk01_grasp_reliability_v2":
        raise ValueError("base calibration must use the v2 schema")
    if radial_shapes is None:
        radial_shapes = set(base["by_shape"])

    radial: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    candidate_radial: dict[
        str,
        dict[str, dict[str, Counter[str]]],
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in rows:
        shape = row.get("shape")
        center_xy = row.get("center_xy_m")
        if shape not in base["by_shape"] or center_xy is None:
            continue
        for attempt in row.get("candidate_attempts", []):
            axis = attempt["candidate_geometry"]["world_pinch_axis"]
            alignment_bin = radial_alignment_bin(center_xy, axis)
            if alignment_bin is None:
                continue
            bucket = radial[shape][alignment_bin]
            bucket["attempts"] += 1
            bucket["acquisition_successes"] += int(
                attempt["acquisition_success"]
            )
            bucket["retention_successes"] += int(
                attempt["retention_success"]
            )
            candidate_bucket = candidate_radial[shape][
                attempt["candidate_id"]
            ][alignment_bin]
            candidate_bucket["attempts"] += 1
            candidate_bucket["acquisition_successes"] += int(
                attempt["acquisition_success"]
            )
            candidate_bucket["retention_successes"] += int(
                attempt["retention_success"]
            )

    calibration = deepcopy(base)
    calibration["schema"] = "desk01_grasp_reliability_v3"
    calibration["ranking_priority"] = [
        "candidate_radial_retention_posterior_mean",
        "candidate_radial_acquisition_posterior_mean",
        "penetration_p95_m",
        "mean_path_length",
    ]
    calibration["posterior"] = (
        "Phase B candidate-specific radial likelihood with "
        "candidate/cell posterior prior strength 4"
    )
    for shape, shape_data in calibration["by_shape"].items():
        if shape not in radial_shapes:
            continue
        shape_data["radial_reliability_all_candidates"] = {
            alignment_bin: {
                "attempts": bucket["attempts"],
                "acquisition_successes": bucket[
                    "acquisition_successes"
                ],
                "retention_successes": bucket["retention_successes"],
            }
            for alignment_bin, bucket in sorted(radial[shape].items())
        }
        shape_data["candidate_radial_reliability"] = {
            candidate_id: {
                alignment_bin: {
                    "attempts": bucket["attempts"],
                    "acquisition_successes": bucket[
                        "acquisition_successes"
                    ],
                    "retention_successes": bucket[
                        "retention_successes"
                    ],
                }
                for alignment_bin, bucket in sorted(results.items())
            }
            for candidate_id, results in sorted(
                candidate_radial[shape].items()
            )
        }
    return calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-calibration", type=Path, required=True)
    parser.add_argument("--phase-b-rollouts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--radial-shape",
        action="append",
        choices=("cube", "cuboid", "l_block"),
        dest="radial_shapes",
        help="shape using radial ranking; repeatable, default is all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.base_calibration.read_text())
    rollout_bytes = args.phase_b_rollouts.read_bytes()
    rows = []
    for line in rollout_bytes.splitlines():
        payload = json.loads(line)
        if set(payload) != {"summary"}:
            rows.append(payload)
    radial_shapes = (
        set(args.radial_shapes)
        if args.radial_shapes is not None
        else set(base["by_shape"])
    )
    calibration = build_v3_calibration(base, rows, radial_shapes)
    calibration["source"]["base_calibration"] = str(
        args.base_calibration.resolve()
    )
    calibration["source"]["phase_b_rollouts"] = str(
        args.phase_b_rollouts.resolve()
    )
    calibration["source"]["phase_b_rollouts_sha256"] = hashlib.sha256(
        rollout_bytes
    ).hexdigest()
    calibration["source"]["radial_shapes"] = sorted(radial_shapes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {
                "schema": calibration["schema"],
                "output": str(args.output),
                "radial_reliability_all_candidates": {
                    shape: data["radial_reliability_all_candidates"]
                    for shape, data in calibration["by_shape"].items()
                    if shape in radial_shapes
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
