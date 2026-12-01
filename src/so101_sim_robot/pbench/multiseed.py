"""Multi-seed PBench runs: one output directory with a ``seed<N>/`` run per inference seed."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from so101_sim_robot.evaluation.storage import load_json, utc_now

MANIFEST_NAME = "multiseed.json"
MANIFEST_SCHEMA = "so101-pbench-multiseed-v1"
SUMMARY_SCHEMA = "so101-pbench-multiseed-summary-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)

# Two-sided 95% Student-t quantiles by degrees of freedom; normal value beyond 30.
_T95 = (
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def parse_seeds(text: str) -> tuple[int, ...]:
    """Parse ``42,43`` or ``42-46`` (or a mix) into unique non-negative seeds."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty seed in {text!r}")
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            if end < start:
                raise ValueError(f"descending seed range {part!r}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(part))
    if any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be non-negative")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"duplicate seeds in {text!r}")
    return tuple(seeds)


def seed_dir(output_dir: Path, seed: int) -> Path:
    return output_dir / f"seed{seed}"


def new_manifest(seeds: Sequence[int]) -> dict[str, Any]:
    return {"schema": MANIFEST_SCHEMA, "seeds": list(seeds), "created_at": utc_now()}


def read_manifest(output_dir: Path) -> tuple[int, ...] | None:
    path = output_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    manifest = load_json(path)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported multi-seed manifest: {path}")
    return tuple(int(seed) for seed in manifest["seeds"])


def _stats(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else None
    if sd is None:
        ci95 = None
    else:
        t = _T95[n - 2] if n - 1 <= len(_T95) else 1.96
        ci95 = t * sd / math.sqrt(n)
    return {
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": min(values),
        "max": max(values),
        "scores": list(values),
    }


# Control keys that may differ between seed runs: the seed itself, and the read-only
# physics recorder (it never steps or writes the live MuJoCo data).
_PER_RUN_CONTROL_KEYS = frozenset({"inference_seed", "record_physics"})


def _comparable(config: Mapping[str, Any]) -> dict[str, Any]:
    immutable = dict(config["immutable"])
    immutable["control"] = {
        key: value
        for key, value in immutable["control"].items()
        if key not in _PER_RUN_CONTROL_KEYS
    }
    return immutable


def build_multiseed_summary(
    runs: Mapping[int, tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, Any]:
    """Aggregate ``{seed: (run_config, summary)}`` of completed single-seed runs.

    All runs must share the frozen configuration except the inference seed.
    """
    if not runs:
        raise ValueError("no seed runs to aggregate")
    seeds = list(runs)
    reference = _comparable(runs[seeds[0]][0])
    for seed in seeds:
        config, summary = runs[seed]
        if config["immutable"]["control"]["inference_seed"] != seed:
            raise ValueError(f"seed{seed} config records a different inference_seed")
        if _comparable(config) != reference:
            raise ValueError(
                f"seed{seed} differs from seed{seeds[0]} beyond the inference seed "
                "and physics recording "
                "(checkpoint, layouts, rules, physics or control)"
            )
        if summary.get("schema") != "so101-pbench-summary-v1":
            raise ValueError(f"seed{seed} has no completed PBench summary")
    summaries = [runs[seed][1] for seed in seeds]
    first = summaries[0]
    out_of = first["selected_score"]["out_of"]
    totals = [float(s["selected_score"]["score"]) for s in summaries]
    full = all(s["full_suite_completed"] for s in summaries)
    matrix: dict[str, dict[str, Any]] = {}
    for task_id, rounds in first["matrix"].items():
        matrix[task_id] = {}
        for round_id, value in rounds.items():
            if value is None:
                matrix[task_id][round_id] = None
                continue
            values = [float(s["matrix"][task_id][round_id]) for s in summaries]
            matrix[task_id][round_id] = {
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "scores": values,
            }
    by_task = {
        task_id: {
            **_stats([float(s["by_task"][task_id]["score"]) for s in summaries]),
            "out_of": item["out_of"],
        }
        for task_id, item in first["by_task"].items()
    }
    selected = {**_stats(totals), "out_of": out_of}
    return {
        "schema": SUMMARY_SCHEMA,
        "suite_id": first["suite_id"],
        "provider_id": first["provider_id"],
        "checkpoint": first["checkpoint"],
        "generated_at": utc_now(),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "full_suite_completed": full,
        "runs": {
            str(seed): {"path": f"seed{seed}", "score": total, "out_of": out_of}
            for seed, total in zip(seeds, totals)
        },
        "selected_score": selected,
        "official_score": selected if full else None,
        "by_task": by_task,
        "matrix": matrix,
    }


def load_seed_runs(
    output_dir: Path, seeds: Sequence[int]
) -> dict[int, tuple[dict[str, Any], dict[str, Any]]]:
    runs = {}
    for seed in seeds:
        directory = seed_dir(output_dir, seed)
        runs[seed] = (
            load_json(directory / "config.json"),
            load_json(directory / "summary.json"),
        )
    return runs


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def multiseed_markdown(
    summary: Mapping[str, Any], locks: Mapping[int, Mapping[str, Any]] | None = None
) -> str:
    seeds = summary["seeds"]
    selected = summary["selected_score"]
    head = " | ".join(f"seed{seed}" for seed in seeds)
    label = "Official" if summary["official_score"] is not None else "Selected"
    lines = [
        f"# PBench v1 · {len(seeds)} seeds",
        "",
        (
            f"{label} score: **{selected['mean']:.3f} ± {_fmt(selected['sd'])}"
            f"/{selected['out_of']}** (mean ± sd; 95% CI ±{_fmt(selected['ci95'])}; "
            f"range {selected['min']:.3f}–{selected['max']:.3f})"
        ),
        "",
        f"| | {head} | mean | sd |",
        "| --- |" + " ---: |" * (len(seeds) + 2),
        f"| Total /{selected['out_of']} | "
        + " | ".join(f"{value:.3f}" for value in selected["scores"])
        + f" | {selected['mean']:.3f} | {_fmt(selected['sd'])} |",
    ]
    for task_id, item in summary["by_task"].items():
        lines.append(
            f"| {task_id} /{item['out_of']} | "
            + " | ".join(f"{value:.3f}" for value in item["scores"])
            + f" | {item['mean']:.3f} | {_fmt(item['sd'])} |"
        )
    if locks:
        lines.append(
            "| Arm-lock trials | "
            + " | ".join(str(locks[seed]["trials_with_locks"]) for seed in seeds)
            + " | | |"
        )
    lines.extend(
        [
            "",
            "## Per trial",
            "",
            f"| Trial | {head} | mean | range |",
            "| --- |" + " ---: |" * (len(seeds) + 2),
        ]
    )
    for task_id, rounds in summary["matrix"].items():
        for round_id, item in rounds.items():
            if item is None:
                continue
            spread = item["max"] - item["min"]
            lines.append(
                f"| {task_id} R{round_id} | "
                + " | ".join(f"{value:.3f}" for value in item["scores"])
                + f" | {item['mean']:.3f} | {spread:.3f} |"
            )
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_SEEDS",
    "MANIFEST_NAME",
    "MANIFEST_SCHEMA",
    "SUMMARY_SCHEMA",
    "build_multiseed_summary",
    "load_seed_runs",
    "multiseed_markdown",
    "new_manifest",
    "parse_seeds",
    "read_manifest",
    "seed_dir",
]
