"""Build a collection plan from completeness and synthetic summaries.

Clean candidates are preferred globally, then whole clips, stitches, and
validated millimetre perturbations.  Inventory past the cap is kept as
backups.  ``clean_only`` excludes candidates that failed a 3.7 quality gate.
Within an equal-quality tier, prefer unused mother combinations and balance
step sources.  Episode ids are only the final deterministic tie-breaker.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Mapping, Sequence

from tasks.toaster_v2.ids import LAYOUT_IDS, REAL_DATASET_QUOTA, TASK_IDS, quota_total

# 冻结在仓库里的候选库：screen 是整条真机回放的完整性/清洁度报告，
# stitch_* / perturb_* 是合成候选，均由 tools/toaster_freeze_candidates.py 精简写入。
CANDIDATES_DIR = Path(__file__).resolve().parents[1] / "data" / "candidates"
FROZEN_SCREEN = CANDIDATES_DIR / "screen.json"

SOURCE_WHOLE = "whole"
SOURCE_STITCHED = "stitched"
SOURCE_PERTURBED = "perturbed"


@dataclass(frozen=True)
class Candidate:
    layout_id: int
    task_id: str
    source: str
    episode: int
    rank: tuple[float, ...]
    sources: tuple[Mapping[str, Any], ...] = ()
    clean: bool = True

    @property
    def candidate_id(self) -> str:
        return f"L{self.layout_id}_{self.task_id}_{self.source}_{self.episode}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "task_id": self.task_id,
            "source": self.source,
            "episode": self.episode,
            "rank": list(self.rank),
            "clean": self.clean,
            "sources": [dict(row) for row in self.sources],
            "candidate_id": self.candidate_id,
        }


@dataclass(frozen=True)
class CellPlan:
    layout_id: int
    task_id: str
    quota: int
    primaries: tuple[Candidate, ...]
    backups: tuple[Candidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "task_id": self.task_id,
            "quota": self.quota,
            "inventory": len(self.primaries) + len(self.backups),
            "planned": len(self.primaries),
            "backup": len(self.backups),
            "shortfall": max(self.quota - len(self.primaries), 0),
            "primaries": [row.to_dict() for row in self.primaries],
            "backups": [row.to_dict() for row in self.backups],
        }


def _stitch_paths(stitch_path: str | Path | Sequence[str | Path] | None) -> tuple[Path, ...]:
    if stitch_path is None:
        return ()
    if isinstance(stitch_path, (str, Path)):
        return (Path(stitch_path),)
    return tuple(Path(path) for path in stitch_path)


def _format_stitch_path(
    stitch_path: str | Path | Sequence[str | Path] | None,
) -> str | list[str] | None:
    paths = _stitch_paths(stitch_path)
    if not paths:
        return None
    resolved = [str(path.resolve()) for path in paths]
    if len(resolved) == 1:
        return resolved[0]
    return resolved


@dataclass(frozen=True)
class CollectionPlan:
    cells: tuple[CellPlan, ...]
    screen_path: str | None
    stitch_path: str | list[str] | None
    clean_only: bool = False

    @property
    def primaries(self) -> tuple[Candidate, ...]:
        return tuple(candidate for cell in self.cells for candidate in cell.primaries)

    @property
    def planned(self) -> int:
        return len(self.primaries)

    @property
    def quota_total(self) -> int:
        return sum(cell.quota for cell in self.cells)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": "toaster_v2",
            "phase": "collection_plan",
            "selection_policy": "clean_first_source_diversity_v2",
            "clean_only": self.clean_only,
            "screen_path": self.screen_path,
            "stitch_path": self.stitch_path,
            "quota_total": self.quota_total,
            "dataset_quota": quota_total(),
            "planned": self.planned,
            "backup": sum(len(cell.backups) for cell in self.cells),
            "cells_below_quota": sum(1 for cell in self.cells if cell.to_dict()["shortfall"] > 0),
            "cells": [cell.to_dict() for cell in self.cells],
        }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _completeness_rows(screen: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = list(screen.get("collectable_cases") or [])
    if rows:
        return rows
    merged: list[Mapping[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    for row in list(screen.get("accepted_cases") or []) + list(
        screen.get("rejected_cases") or []
    ):
        key = (int(row["layout_id"]), str(row["task_id"]), int(row["episode"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)
    return merged


def _whole_candidates(screen: Mapping[str, Any]) -> dict[tuple[int, str], list[Candidate]]:
    by_cell: dict[tuple[int, str], list[Candidate]] = {}
    for row in _completeness_rows(screen):
        layout_id = int(row["layout_id"])
        task_id = str(row["task_id"])
        rank = tuple(float(value) for value in row.get("rank") or ())
        clean = bool(row.get("clean", not (row.get("reasons") or [])))
        by_cell.setdefault((layout_id, task_id), []).append(
            Candidate(
                layout_id=layout_id,
                task_id=task_id,
                source=SOURCE_WHOLE,
                episode=int(row["episode"]),
                rank=rank,
                clean=clean,
            )
        )
    for rows in by_cell.values():
        rows.sort(key=lambda row: (0 if row.clean else 1, row.rank, row.episode))
    return by_cell


def _merge_stitch(
    payloads: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not payloads:
        return None
    rows: list[Mapping[str, Any]] = []
    for payload in payloads:
        rows.extend(payload.get("cases") or [])
    rows.sort(
        key=lambda row: (
            0 if row.get("source", SOURCE_STITCHED) == SOURCE_STITCHED else 1,
            0 if row.get("clean") else 1,
            int(row.get("episode") or 0),
        )
    )
    seen: set[tuple[int, str, int]] = set()
    cases: list[Mapping[str, Any]] = []
    for row in rows:
        if not bool(row.get("success")):
            continue
        key = (int(row["layout_id"]), str(row["task_id"]), int(row["episode"]))
        if key in seen:
            continue
        seen.add(key)
        cases.append(row)
    return {"cases": cases}


def _synthetic_candidates(
    stitch: Mapping[str, Any] | None,
) -> dict[tuple[int, str], list[Candidate]]:
    by_cell: dict[tuple[int, str], list[Candidate]] = {}
    if stitch is None:
        return by_cell
    for row in stitch.get("cases") or []:
        if not bool(row.get("success")):
            continue
        layout_id = int(row["layout_id"])
        task_id = str(row["task_id"])
        sources = tuple(dict(item) for item in row.get("sources") or [])
        source = str(row.get("source", SOURCE_STITCHED))
        if source not in (SOURCE_STITCHED, SOURCE_PERTURBED):
            continue
        clean = bool(row.get("clean", row.get("accepted", True)))
        by_cell.setdefault((layout_id, task_id), []).append(
            Candidate(
                layout_id=layout_id,
                task_id=task_id,
                source=source,
                episode=int(row["episode"]),
                rank=(),
                sources=sources,
                clean=clean,
            )
        )
    for rows in by_cell.values():
        rows.sort(
            key=lambda row: (
                0 if row.source == SOURCE_STITCHED else 1,
                0 if row.clean else 1,
                row.episode,
            )
        )
    return by_cell


def _quality_key(candidate: Candidate) -> tuple:
    priority = {SOURCE_WHOLE: 0, SOURCE_STITCHED: 1, SOURCE_PERTURBED: 2}
    return not candidate.clean, priority[candidate.source], candidate.rank


def _diverse_order(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Greedy source coverage within quality tiers, local to one quota cell.

    Bridge/perturbation variants share their mother identity, but remain
    available when needed to fill the quota.  Counts include earlier tiers
    and continue into backups, so a limited plan is always a stable prefix.
    This measures provenance diversity, not geometric trajectory distance.
    """

    combinations: Counter = Counter()
    steps: Counter = Counter()
    mothers: Counter = Counter()
    ordered: list[Candidate] = []

    def identities(candidate: Candidate) -> tuple:
        if not candidate.sources:
            return ((0, candidate.task_id, candidate.episode, -1),)
        return tuple(
            (position, str(source["source_task"]), int(source["episode"]),
             int(source.get("step_index", -1)))
            for position, source in enumerate(candidate.sources)
        )

    def diversity_key(item: tuple) -> tuple:
        candidate, identity = item
        reuse = [steps[key] for key in identity]
        return (
            combinations[identity],
            sum(count > 0 for count in reuse),
            tuple(sorted(reuse, reverse=True)),
            sum(mothers[key] for key in {(s[1], s[2]) for s in identity}),
            candidate.episode,
        )

    ranked = sorted(candidates, key=lambda row: (_quality_key(row), row.episode))
    for _, tier in groupby(ranked, key=_quality_key):
        pending = [(candidate, identities(candidate)) for candidate in tier]
        while pending:
            index = min(range(len(pending)), key=lambda i: diversity_key(pending[i]))
            candidate, identity = pending.pop(index)
            ordered.append(candidate)
            combinations[identity] += 1
            steps.update(identity)
            mothers.update({(s[1], s[2]) for s in identity})
    return ordered


def build_plan(
    screen: Mapping[str, Any],
    stitch: Mapping[str, Any] | None = None,
    *,
    layout_ids: Sequence[int] | None = None,
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
    screen_path: str | Path | None = None,
    stitch_path: str | Path | Sequence[str | Path] | None = None,
    clean_only: bool = False,
) -> CollectionPlan:
    """Cap each cell at quota, preferring clean and diverse candidates."""

    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    selected_layouts = tuple(layout_ids) if layout_ids else LAYOUT_IDS
    selected_tasks = tuple(task_ids) if task_ids else TASK_IDS
    whole = _whole_candidates(screen)
    synthetic = _synthetic_candidates(stitch)
    remaining = limit
    cells: list[CellPlan] = []
    for layout_id in selected_layouts:
        tasks = REAL_DATASET_QUOTA.get(layout_id)
        if tasks is None:
            continue
        for task_id in selected_tasks:
            if task_id not in tasks:
                continue
            quota = int(tasks[task_id])
            inventory = list(whole.get((layout_id, task_id), ())) + list(
                synthetic.get((layout_id, task_id), ())
            )
            if clean_only:
                inventory = [candidate for candidate in inventory if candidate.clean]
            inventory = _diverse_order(inventory)
            take = min(quota, len(inventory))
            if remaining is not None:
                take = min(take, remaining)
                remaining -= take
            primaries = tuple(inventory[:take])
            backups = tuple(inventory[take:]) if take else ()
            cells.append(
                CellPlan(
                    layout_id=layout_id,
                    task_id=task_id,
                    quota=quota,
                    primaries=primaries,
                    backups=backups,
                )
            )
    return CollectionPlan(
        cells=tuple(cells),
        screen_path=None if screen_path is None else str(Path(screen_path).resolve()),
        stitch_path=_format_stitch_path(stitch_path),
        clean_only=clean_only,
    )


def frozen_stitch_paths() -> tuple[Path, ...]:
    """冻结候选库里的全部合成 summary，顺序确定。"""
    return tuple(
        sorted(
            path
            for path in CANDIDATES_DIR.glob("*.json")
            if path.name.startswith(("stitch_", "perturb_"))
        )
    )


def load_plan(
    screen_path: Path,
    stitch_path: Path | Sequence[Path] | None = None,
    *,
    layout_ids: Sequence[int] | None = None,
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
    clean_only: bool = False,
) -> CollectionPlan:
    paths = _stitch_paths(stitch_path)
    stitch = _merge_stitch([_load_json(path) for path in paths])
    return build_plan(
        _load_json(screen_path),
        stitch,
        layout_ids=layout_ids,
        task_ids=task_ids,
        limit=limit,
        screen_path=screen_path,
        stitch_path=paths or None,
        clean_only=clean_only,
    )


__all__ = [
    "CANDIDATES_DIR",
    "FROZEN_SCREEN",
    "SOURCE_STITCHED",
    "SOURCE_PERTURBED",
    "SOURCE_WHOLE",
    "Candidate",
    "CellPlan",
    "CollectionPlan",
    "build_plan",
    "frozen_stitch_paths",
    "load_plan",
]
