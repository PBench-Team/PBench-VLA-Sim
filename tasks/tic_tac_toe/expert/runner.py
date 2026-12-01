"""Parallel production collection orchestration for tic-tac-toe."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tasks.common.cadence import DEFAULT_CADENCE
from tasks.tic_tac_toe.expert.config import CollectionConfig
from tasks.tic_tac_toe.expert.merge import merge_shards
from tasks.tic_tac_toe.split import load_split_manifest, production_rows

DEFAULT_NUM_SHARDS = 4
DEFAULT_WORKERS = 4


@dataclass(frozen=True)
class ShardRequest:
    output_dir: Path
    split_manifest: Path
    max_grasp_attempts: int
    shard_index: int
    num_shards: int


def _run_shard(request: ShardRequest) -> dict[str, Any]:
    from tasks.tic_tac_toe.expert.collection import collect

    manifest = collect(
        CollectionConfig(
            output_dir=request.output_dir,
            split_manifest=request.split_manifest,
            max_grasp_attempts=request.max_grasp_attempts,
            preview_every=1,
            shard_index=request.shard_index,
            num_shards=request.num_shards,
        )
    )
    return {
        "shard_index": request.shard_index,
        "output_dir": str(request.output_dir),
        "saved_episodes": manifest["saved_episodes"],
        "automatic_checks_passed": manifest["automatic_checks_passed"],
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def collect_all_shards(
    output_dir: Path,
    shard_root: Path | None = None,
    *,
    split_manifest: Path,
    max_grasp_attempts: int = 6,
    num_shards: int = DEFAULT_NUM_SHARDS,
    workers: int = DEFAULT_WORKERS,
    keep_work: bool = False,
) -> dict[str, Any]:
    """Collect production shards in parallel, then merge and validate them."""
    if num_shards < 2:
        raise ValueError("automatic collection requires at least two shards")
    if workers <= 0:
        raise ValueError("workers must be positive")
    output_dir = Path(output_dir).resolve()
    used_default_shard_root = shard_root is None
    shard_root = (
        output_dir.parent / ".work" / output_dir.name
        if used_default_shard_root
        else Path(shard_root).resolve()
    )
    if (
        output_dir == shard_root
        or output_dir in shard_root.parents
        or shard_root in output_dir.parents
    ):
        raise ValueError("output_dir and work_dir must not overlap")
    split_manifest = Path(split_manifest).resolve()
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    if shard_root.exists():
        raise FileExistsError(f"shard root already exists: {shard_root}")

    expected_episodes = len(production_rows(load_split_manifest(split_manifest)))
    shard_root.mkdir(parents=True)
    requests = [
        ShardRequest(
            output_dir=shard_root / f"shard_{index:02d}",
            split_manifest=split_manifest,
            max_grasp_attempts=max_grasp_attempts,
            shard_index=index,
            num_shards=num_shards,
        )
        for index in range(num_shards)
    ]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    actual_workers = min(workers, num_shards)
    with ProcessPoolExecutor(max_workers=actual_workers) as pool:
        futures = {pool.submit(_run_shard, request): request for request in requests}
        for future in as_completed(futures):
            request = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # noqa: BLE001 - retain every shard failure
                failures.append(
                    {
                        "shard_index": request.shard_index,
                        "output_dir": str(request.output_dir),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

    results.sort(key=lambda row: int(row["shard_index"]))
    failures.sort(key=lambda row: int(row["shard_index"]))
    report: dict[str, Any] = {
        "schema": "tic_tac_toe_parallel_collection_v1",
        "task": "tic_tac_toe",
        "output_dir": str(output_dir),
        "shard_root": str(shard_root),
        "num_shards": num_shards,
        "workers": actual_workers,
        "expert_hz": DEFAULT_CADENCE.expert_hz,
        "dataset_fps": DEFAULT_CADENCE.dataset_fps,
        "expected_episodes": expected_episodes,
        "results": results,
        "failures": failures,
    }
    shards_passed = bool(
        not failures
        and len(results) == num_shards
        and all(row["automatic_checks_passed"] for row in results)
    )
    if shards_passed:
        try:
            manifest = merge_shards(
                [request.output_dir for request in requests],
                output_dir,
                expected_episodes=expected_episodes,
            )
            report["merge"] = {
                "saved_episodes": manifest["saved_episodes"],
                "automatic_checks_passed": manifest["automatic_checks_passed"],
            }
        except Exception as error:  # noqa: BLE001 - preserve merge failure evidence
            report["merge_error"] = f"{type(error).__name__}: {error}"

    report["automatic_checks_passed"] = bool(
        shards_passed
        and report.get("merge", {}).get("automatic_checks_passed") is True
    )
    if not report["automatic_checks_passed"]:
        _write_json(shard_root / "parallel_collection_report.json", report)
        raise RuntimeError(
            "tic-tac-toe parallel collection failed; "
            f"evidence retained at {shard_root}"
        )
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    _write_json(meta_dir / "collection_summary.json", report)
    if keep_work:
        _write_json(shard_root / "parallel_collection_report.json", report)
    else:
        shutil.rmtree(shard_root)
        if (
            used_default_shard_root
            and shard_root.parent.exists()
            and not any(shard_root.parent.iterdir())
        ):
            shard_root.parent.rmdir()
    return report


__all__ = [
    "DEFAULT_NUM_SHARDS",
    "DEFAULT_WORKERS",
    "ShardRequest",
    "collect_all_shards",
]
