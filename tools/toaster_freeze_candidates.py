"""Freeze a toaster_v2 candidate library into the repository.

The candidate library used to live only in ``artifacts/`` iteration directories
and was deleted on 2026-09-10, which made the 430-episode plan unbuildable.  The
planner only reads a handful of fields per case, so this tool copies the screen
report verbatim and strips every stitch/perturb summary down to those fields;
the per-case physics diagnostics stay in the iteration directory.

    python tools/toaster_freeze_candidates.py \
        --screen <align run>/screen/screen.json \
        --stitch <run>/stitch_same_task/summary.json \
        --stitch <run>/perturb_l0/summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "tasks" / "toaster_v2" / "data" / "candidates"

# Exactly what `tasks.toaster_v2.collection.plan` reads out of a stitch summary.
CASE_FIELDS = (
    "success",
    "accepted",
    "clean",
    "layout_id",
    "task_id",
    "episode",
    "source",
    "sources",
)
SUMMARY_FIELDS = (
    "task_name",
    "phase",
    "source",
    "bridge",
    "same_task",
    "relaxed",
    "linked_only",
    "require_foreign",
    "promote",
    "magnitude_mm",
    "sources_per_cell",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distill(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        {field: case[field] for field in CASE_FIELDS if field in case}
        for case in payload.get("cases") or []
        if case.get("success")
    ]
    frozen = {field: payload[field] for field in SUMMARY_FIELDS if field in payload}
    frozen["cases"] = cases
    frozen["provenance"] = {
        "source_summary": str(path),
        "source_sha256": _sha256(path),
        "source_cases": len(payload.get("cases") or []),
        "frozen_cases": len(cases),
    }
    return frozen


def _write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toaster_freeze_candidates")
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--stitch", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.screen, out / "screen.json")
    index: dict[str, Any] = {
        "task_name": "toaster_v2",
        "screen": {
            "source_summary": str(args.screen),
            "source_sha256": _sha256(args.screen),
        },
        "stitch": [],
    }
    for source in args.stitch:
        name = source.parent.name
        if not name.startswith(("stitch_", "perturb_")):
            name = f"stitch_{name}"
        target = out / f"{name}.json"
        frozen = _distill(source)
        _write(target, frozen)
        index["stitch"].append(
            {
                "file": target.name,
                "cases": len(frozen["cases"]),
                "source_summary": str(source),
                "source_sha256": frozen["provenance"]["source_sha256"],
            }
        )
        print(f"{target.name}: {len(frozen['cases'])} cases")
    _write(out / "index.json", index)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
