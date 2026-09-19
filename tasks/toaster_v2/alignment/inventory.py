"""Index primitive segments from a completeness summary.

Cuts clips into catalog steps, attributes 3.7 diagnostics to the step they
belong to, and answers ``find`` / ``compose_preview`` without running physics.
Stitching uses semantically successful segments; 3.7 is detection only.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tasks.toaster_v2.alignment.screen import reject_reasons as clip_reject_reasons
from tasks.toaster_v2.catalog import BreadTransfer, get_task, is_covered
from tasks.toaster_v2.ids import LAYOUT_IDS, TASK_IDS
from tasks.toaster_v2.replay.clips import clip_for_episode
from tasks.toaster_v2.replay.segments import (
    Segment,
    WorldState,
    bystander_prefix,
    control_frame_to_clip,
    diagnostic_label,
    grasp_label,
    pre_match_key,
    primitive_key,
    segments_from_clip,
    walk_spec,
)


def _replay(case: Mapping[str, Any]) -> dict[str, Any]:
    return dict((case.get("result") or {}).get("replay") or {})


def _diagnostics(case: Mapping[str, Any]) -> dict[str, Any]:
    return dict(_replay(case).get("diagnostics") or {})


def _float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value)


def _step_metrics(
    spec_step: Any,
    segment: Segment,
    diagnostics: Mapping[str, Any],
    *,
    fps: float,
) -> dict[str, Any]:
    """Collapse diagnostics that belong to this step into screen.py's shape."""

    drive_map = diagnostics.get("mechanism_drive") or {}
    impacts = diagnostics.get("seat_impact") or {}
    grasps = diagnostics.get("grasp_disturbance") or {}
    drops = diagnostics.get("carry_drop") or {}
    bystanders = diagnostics.get("bystander_contact") or {}
    arms = diagnostics.get("arm_collision") or {}
    label = diagnostic_label(spec_step)
    drive = drive_map.get(label)
    impact = impacts.get(label) or {}
    drop = drops.get(label) or {}
    grasp = {}
    bystander_n = 0.0
    if isinstance(spec_step, BreadTransfer):
        grasp = grasps.get(grasp_label(spec_step)) or {}
        suffix = bystander_prefix(spec_step)
        bystander_n = max(
            (
                _float((row or {}).get("peak_n"))
                for key, row in bystanders.items()
                if str(key).endswith(suffix)
            ),
            default=0.0,
        )
    attributed_arm: dict[str, Any] = {}
    for name, row in (arms or {}).items():
        frame = control_frame_to_clip(int((row or {}).get("frame") or 0), fps=fps)
        if segment.first_frame <= frame <= segment.last_frame:
            attributed_arm[name] = dict(row or {})
    return {
        "min_mechanism_drive": None if drive is None else float(drive),
        "max_rim_n": _float(impact.get("rim_n")),
        "max_stray_n": _float(impact.get("stray_n")),
        "max_grasp_moved_mm": _float(grasp.get("moved_mm")),
        "max_bystander_n": bystander_n,
        "arm_collision": attributed_arm,
        "carry_drop": dict(drop) if drop else {},
    }


def annotate_segment(
    segment: Segment,
    spec_step: Any,
    *,
    step_success: bool | None,
    diagnostics: Mapping[str, Any],
    fps: float,
    prefix_ok: bool = True,
) -> Segment:
    metrics = _step_metrics(spec_step, segment, diagnostics, fps=fps)
    extra: list[str] = []
    if not prefix_ok:
        extra.append("prefix_failed")
    if step_success is True:
        reasons = clip_reject_reasons(metrics)
    elif step_success is False:
        extra.append("step_failed")
        reasons = clip_reject_reasons(metrics)
    else:
        reasons = ()
    reasons = tuple(dict.fromkeys((*reasons, *extra)))
    return Segment(
        layout_id=segment.layout_id,
        source_task=segment.source_task,
        episode=segment.episode,
        step_index=segment.step_index,
        primitive=segment.primitive,
        pre=segment.pre,
        post=segment.post,
        first_frame=segment.first_frame,
        last_frame=segment.last_frame,
        grasp_frame=segment.grasp_frame,
        step_success=step_success,
        reasons=reasons,
        metrics=metrics,
    )


class SegmentIndex:
    """In-memory store of annotated segments, queryable by precondition."""

    def __init__(self, segments: Sequence[Segment] = ()) -> None:
        self._segments = tuple(segments)

    def __len__(self) -> int:
        return len(self._segments)

    def add(self, segment: Segment) -> None:
        self._segments = (*self._segments, segment)

    def all(self) -> tuple[Segment, ...]:
        return self._segments

    def find(
        self,
        layout_id: int,
        primitive: str,
        pre: WorldState | None = None,
        *,
        clean: bool = False,
        usable: bool = True,
        source_task: str | None = None,
        relaxed: bool = False,
    ) -> tuple[Segment, ...]:
        want = None if pre is None or not relaxed else pre_match_key(primitive, pre)
        out = []
        for segment in self._segments:
            if segment.layout_id != layout_id or segment.primitive != primitive:
                continue
            if want is not None:
                if pre_match_key(segment.primitive, segment.pre) != want:
                    continue
            elif pre is not None and segment.pre != pre:
                continue
            if source_task is not None and segment.source_task != source_task:
                continue
            if usable and not segment.usable:
                continue
            if clean and not segment.clean:
                continue
            out.append(segment)
        return tuple(out)

    def counts(self, *, clean: bool = False, usable: bool = True) -> list[dict[str, Any]]:
        buckets: dict[tuple[int, str, str], int] = defaultdict(int)
        for segment in self._segments:
            if usable and not segment.usable:
                continue
            if clean and not segment.clean:
                continue
            buckets[(segment.layout_id, segment.primitive, segment.pre.key())] += 1
        rows = []
        for (layout_id, primitive, pre), count in sorted(buckets.items()):
            rows.append(
                {
                    "layout_id": layout_id,
                    "primitive": primitive,
                    "pre": pre,
                    "count": count,
                }
            )
        return rows

    def compose_preview(
        self,
        layout_id: int,
        task_id: str,
        *,
        clean: bool = False,
        usable: bool = True,
        same_task: bool = False,
        relaxed: bool = False,
    ) -> dict[str, Any]:
        """Available usable segments per step if pre-states must match.

        The product is an upper bound: no bridge, no re-sim.  3.7 is not a
        gate.  ``same_task`` keeps only segments whose mother clip is ``task_id``.
        ``relaxed`` matches only the pre-state ``pre_match_key`` calls relevant.
        """

        spec = get_task(task_id)
        steps = []
        product = 1
        possible = True
        source = task_id if same_task else None
        for index, step, pre, _post in walk_spec(spec, layout_id):
            found = self.find(
                layout_id,
                primitive_key(step),
                pre,
                clean=clean,
                usable=usable,
                source_task=source,
                relaxed=relaxed,
            )
            n = len(found)
            sources = sorted({(row.source_task, row.episode) for row in found})
            steps.append(
                {
                    "step_index": index,
                    "primitive": primitive_key(step),
                    "pre": pre.to_dict(),
                    "count": n,
                    "sources": [
                        {"task_id": task, "episode": episode} for task, episode in sources
                    ],
                }
            )
            if n == 0:
                possible = False
                product = 0
            elif possible:
                product *= n
        return {
            "layout_id": layout_id,
            "task_id": task_id,
            "same_task": same_task,
            "relaxed": relaxed,
            "steps": steps,
            "product": product,
        }


def _case_key(case: Mapping[str, Any]) -> tuple[int, str, int]:
    return (int(case["layout_id"]), str(case["task_id"]), int(case["episode"]))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_index(path: Path) -> SegmentIndex:
    """Rehydrate an index from ``segments.jsonl`` written by ``run_inventory``."""

    segments = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        segments.append(Segment.from_dict(json.loads(line)))
    return SegmentIndex(segments)


def build_index(
    summary: Mapping[str, Any],
    *,
    pool: Sequence[tuple[int, str, int]],
) -> SegmentIndex:
    """Annotate every clip in ``pool`` that appears in the alignment summary."""

    by_key = {_case_key(case): case for case in summary.get("cases") or []}
    index = SegmentIndex()
    for layout_id, task_id, episode in pool:
        case = by_key.get((layout_id, task_id, episode))
        if case is None:
            continue
        spec = get_task(task_id)
        try:
            clip = clip_for_episode(layout_id, task_id, episode)
        except KeyError:
            continue
        replay = _replay(case)
        evaluation = replay.get("evaluation") or {}
        step_rows = evaluation.get("step_results") or []
        diagnostics = _diagnostics(case)
        fps = float(clip.fps)
        try:
            cut = segments_from_clip(clip, spec)
        except ValueError:
            continue
        for segment, (_index, step, _pre, _post) in zip(
            cut, walk_spec(spec, layout_id, episode=episode)
        ):
            success = None
            if segment.step_index < len(step_rows):
                success = bool(step_rows[segment.step_index].get("success"))
            prefix_ok = all(
                j < len(step_rows) and bool(step_rows[j].get("success"))
                for j in range(segment.step_index)
            )
            index.add(
                annotate_segment(
                    segment,
                    step,
                    step_success=success,
                    diagnostics=diagnostics,
                    fps=fps,
                    prefix_ok=prefix_ok,
                )
            )
    return index


def inventory_report(index: SegmentIndex) -> dict[str, Any]:
    usable = [segment for segment in index.all() if segment.usable]
    clean = [segment for segment in usable if segment.clean]
    skipped = [segment for segment in index.all() if not segment.usable]
    recovered = [
        segment
        for segment in usable
        if any(
            other.source_task == segment.source_task
            and other.episode == segment.episode
            and other.layout_id == segment.layout_id
            and not other.usable
            for other in index.all()
        )
    ]
    previews = []
    for layout_id in LAYOUT_IDS:
        for task_id in TASK_IDS:
            # An uncovered cell has no quota and no placement, so there is
            # nothing to compose towards.
            if not is_covered(layout_id, task_id):
                continue
            spec = get_task(task_id)
            if len(spec.steps) < 2:
                continue
            preview = index.compose_preview(layout_id, task_id)
            if preview["product"] == 0 and all(step["count"] == 0 for step in preview["steps"]):
                continue
            previews.append(preview)
    return {
        "task_name": "toaster_v2",
        "phase": "segment_inventory",
        "segment_count": len(index),
        "usable_segments": len(usable),
        "clean_segments": len(clean),
        "rejected_segments": len(skipped),
        "recovered_from_partial_clips": len(recovered),
        "counts": index.counts(usable=True),
        "compose_preview": previews,
    }


def run_inventory(
    summary_path: Path,
    *,
    output_dir: Path | None = None,
    variant_dir: Path | str | None = None,
) -> dict[str, Any]:
    from tasks.toaster_v2.alignment.run import _activate_variant_dir

    if variant_dir is not None:
        _activate_variant_dir(variant_dir)
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    pool = [
        (int(case["layout_id"]), str(case["task_id"]), int(case["episode"]))
        for case in summary.get("cases") or []
    ]
    index = build_index(summary, pool=pool)
    report = inventory_report(index)
    report["source_summary"] = str(Path(summary_path).resolve())
    report["pool_size"] = len(pool)
    if output_dir is None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d%H%M")
        output_dir = Path("artifacts/tasks/toaster_v2") / f"{stamp}_segments"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report["output_dir"] = str(output_dir.resolve())
    _write_json(output_dir / "inventory.json", report)
    _write_jsonl(output_dir / "segments.jsonl", (segment.to_dict() for segment in index.all()))
    return report


__all__ = [
    "SegmentIndex",
    "annotate_segment",
    "build_index",
    "inventory_report",
    "load_index",
    "run_inventory",
]
