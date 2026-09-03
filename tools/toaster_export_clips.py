"""Export toaster_v21 episodes into replay clips.

The first exporter lived in an ``artifacts/`` iteration directory and was gone
by the time the project needed a second clip per cell, which is why this one is
in the repository.  It reads the real LeRobot dataset (Mac only) and writes the
same JSON the baked clips use, so a candidate clip and a calibrated clip differ
only by the bias fields the offline scan fills in.

Every rule below was fitted against the thirty calibrated clips and reproduces
them exactly; ``--verify`` is that check and must stay at zero error.

    python tools/toaster_export_clips.py --verify
    python tools/toaster_export_clips.py --out <dir> --task task0 --layout 0

Needs ``pandas``/``pyarrow`` (the ``real-clips`` extra) and the simulator, and
only runs where the real dataset is: the Mac.  Candidates go to 87 by ``scp``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tasks.toaster_v2.ids import (
    CLIP_TASK_NAME,
    TASK_IDS,
    clip_stem,
    layout_id_for_episode,
)

DEFAULT_DATASET = Path.home() / "so101_data/exports/toaster_v21"
DEFAULT_CALIBRATION = (
    Path.home()
    / ".cache/huggingface/lerobot/calibration/robots/so_follower"
    / "my_awesome_follower_arm.json"
)

# Feetech tick convention, identical to so101-real-robot's kinematics.py and to
# collect-studio's exporter: 2048 ticks is the URDF zero, 4096 is one turn.
ARM_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
TICKS_PER_REVOLUTION = 4096.0
ZERO_TICKS = 2048.0

# The clip's sixth column is the *leader* command, not the follower's measured
# jaw: a position-controlled jaw that is squeezing a rigid slice reads the
# slice's thickness, not the operator's intent, and the replay needs the intent.
# 0-100 percent maps linearly onto the simulated jaw joint's -10..+100 degrees.
GRIPPER_RAD_CLOSED = -np.pi / 18.0
GRIPPER_RAD_OPEN = np.pi * 100.0 / 180.0

# A carry shows up on the *follower* channel as a long plateau under 8 percent:
# the jaws are around 5 percent while a slice is held and around 3 percent while
# a button is pressed, against 27-46 percent open.  Twenty frames keeps the
# transient of an open-and-shut out of it.
CARRY_PCT_THRESHOLD = 8.0
MIN_CARRY_FRAMES = 20
# The parked stretch can flick above the threshold for a few frames without
# the jaws ever opening (ep000069 breaks its rest into 0-30 and 35-86), so
# close runs are joined before the ends are dropped.  The real gap between a
# release and the next grasp is 80-130 frames, well clear of this.
CARRY_GAP_FRAMES = 15
# Extra close runs are buttons, slider contact, or a parked jaw.  When there
# are more runs than transfers, choose the unique subset whose inferred
# furniture positions still agree with the frozen numbered layout.
MAX_SELECTED_ANCHOR_ERROR_M = 0.050
MIN_CARRY_SELECTION_MARGIN_M = 0.025

# An anchor answers "where would the owner have to be for the simulated seat to
# sit under the jaws we actually measured".  Both components come from the seat,
# except that the reference point runs up the slice's own 20 degree lean, so a
# grasp taken high on a slice reports the same owner position as a low one.
#
# ``dz0`` is nonzero only for the containers, and only because the container
# seat was re-modelled from 20 to 39.1/35.4 degrees after
# the thirty clips were exported: it is the seat centre's height shift, carried
# here verbatim so a new clip lands on the same footing as the calibrated ones.
# Re-deriving it against today's seat would move every container anchor and
# force a full rescan.
SLICE_LEAN_TAN = float(np.tan(np.deg2rad(20.0)))
SEAT_REFERENCE_M = {
    "toaster_left_slot": (0.0, 0.0),
    "toaster_right_slot": (0.0, 0.0),
    "front_container": (0.0005, 0.03242),
    "rear_container": (0.0, 0.02615),
}


class ExportError(RuntimeError):
    """An episode the exporter refuses to turn into a clip."""


def layout_for_episode(episode: int) -> int:
    try:
        return layout_id_for_episode(episode)
    except KeyError as error:
        raise ExportError(str(error)) from error


def dataset_task_id(task_index: int) -> str:
    if isinstance(task_index, bool) or not isinstance(task_index, int):
        raise ExportError(f"unknown toaster_v21 task_index {task_index!r}")
    if not 0 <= task_index < len(TASK_IDS):
        raise ExportError(f"unknown toaster_v21 task_index {task_index!r}")
    try:
        return TASK_IDS[task_index]
    except IndexError as error:
        raise ExportError(f"unknown toaster_v21 task_index {task_index!r}") from error


def clip_filename(layout_id: int, task_id: str, episode: int) -> str:
    return f"{clip_stem(layout_id, task_id)}_ep{episode:06d}.json"


def load_calibration(path: Path) -> dict:
    calibration = json.loads(Path(path).read_text())
    missing = [name for name in ARM_JOINT_NAMES if name not in calibration]
    if missing:
        raise ExportError(f"calibration {path} is missing {missing}")
    return calibration


def arm_joints_rad(normalized: np.ndarray, calibration: dict) -> np.ndarray:
    """RANGE_M100_100 follower joints -> the URDF's radians."""

    out = np.empty((normalized.shape[0], len(ARM_JOINT_NAMES)), dtype=float)
    for column, name in enumerate(ARM_JOINT_NAMES):
        entry = calibration[name]
        low, high = float(entry["range_min"]), float(entry["range_max"])
        ticks = (normalized[:, column] + 100.0) / 200.0 * (high - low) + low
        out[:, column] = np.deg2rad((ticks - ZERO_TICKS) * 360.0 / TICKS_PER_REVOLUTION)
    return out


def gripper_rad(commanded_pct: np.ndarray) -> np.ndarray:
    span = GRIPPER_RAD_OPEN - GRIPPER_RAD_CLOSED
    return GRIPPER_RAD_CLOSED + commanded_pct / 100.0 * span


def carry_spans(measured_pct: np.ndarray) -> list[tuple[int, int]]:
    """First and last frame of every stretch the jaws closed and reopened for.

    A run that touches either end of the episode is the arm parked with its jaws
    shut, not a carry: the operator starts and finishes closed.  Dropping those
    is what makes the count match the task's transfers.
    """

    held = np.flatnonzero(measured_pct < CARRY_PCT_THRESHOLD)
    if held.size == 0:
        return []
    last = int(measured_pct.shape[0]) - 1
    merged: list[list[int]] = [[int(held[0]), int(held[0])]]
    for frame in held[1:]:
        if int(frame) - merged[-1][1] <= CARRY_GAP_FRAMES:
            merged[-1][1] = int(frame)
        else:
            merged.append([int(frame), int(frame)])
    return [
        (start, end)
        for start, end in merged
        if end - start + 1 >= MIN_CARRY_FRAMES and start > 0 and end < last
    ]


def select_transfer_spans(
    spans: Sequence[tuple[int, int]],
    joints_rad: np.ndarray,
    wanted: Sequence[tuple[str, str]],
    solver: SceneSolver,
) -> tuple[list[tuple[int, int]], dict | None]:
    """Select an unambiguous carry subset when mechanism contact also closes.

    Each candidate maps its grasp/release poses back to the furniture position
    that would explain them.  Real carries stay near the frozen layout center;
    a button press, slider contact, or parked jaw maps tens of centimetres away.
    """

    expected = len(wanted) // 2
    if len(spans) < expected:
        raise ExportError(f"shows {len(spans)} carries, needs {expected}")
    if len(spans) == expected:
        return list(spans), None

    candidates = []
    for indices in combinations(range(len(spans)), expected):
        errors = []
        for span_index, pair in zip(indices, range(0, len(wanted), 2)):
            start, end = spans[span_index]
            for frame, (_kind, location) in zip(
                (start, end), wanted[pair : pair + 2]
            ):
                owner = owner_of(location)
                inferred = np.asarray(
                    solver.object_xy_m(joints_rad[frame], location), dtype=float
                )
                center = np.asarray(solver.owner_center_m(owner), dtype=float)
                errors.append(float(np.linalg.norm(inferred - center)))
        rms = float(np.sqrt(np.mean(np.square(errors))))
        candidates.append((rms, max(errors), indices))
    candidates.sort()
    best_rms, best_max, best_indices = candidates[0]
    if best_max > MAX_SELECTED_ANCHOR_ERROR_M:
        raise ExportError(
            f"best carry subset misses its layout by {best_max * 1000.0:.1f} mm"
        )
    if len(candidates) > 1:
        margin = candidates[1][0] - best_rms
        if margin < MIN_CARRY_SELECTION_MARGIN_M:
            raise ExportError(
                f"carry subset is ambiguous: RMS margin {margin * 1000.0:.1f} mm"
            )
    selected = [spans[index] for index in best_indices]
    return selected, {
        "method": "layout_anchor_residual_v1",
        "detected": [list(span) for span in spans],
        "selected": [list(span) for span in selected],
        "rms_error_mm": round(best_rms * 1000.0, 1),
        "max_error_mm": round(best_max * 1000.0, 1),
    }


def transfer_locations(spec) -> list[tuple[str, str]]:
    """``(kind, location)`` for each anchor a task's transfers need, in order."""

    from tasks.toaster_v2.catalog import BreadTransfer

    out: list[tuple[str, str]] = []
    for step in spec.steps:
        if isinstance(step, BreadTransfer):
            out.append(("grasp", step.source))
            out.append(("release", step.target))
    return out


def owner_of(location: str) -> str:
    return "toaster" if location.startswith("toaster_") else "container"


class SceneSolver:
    """Turns a measured pose into the owner position that explains it."""

    def __init__(self, layout_id: int, task_id: str) -> None:
        from tasks.toaster_v2.catalog import get_task
        from tasks.toaster_v2.environment import make_env
        from tasks.toaster_v2.instance import instance_for_task, seated_bread_pose
        from tasks.toaster_v2.layout import scene_for_layout
        from tasks.toaster_v2.replay.retarget import ToolRetargeter

        self.scene = scene_for_layout(layout_id)
        spec = get_task(task_id)
        env = make_env(self.scene, instance=instance_for_task(spec, scene=self.scene))
        self.tool = ToolRetargeter(env.model, env.data)
        self._seat = {
            location: np.asarray(seated_bread_pose(self.scene, location).position_m)
            for location in SEAT_REFERENCE_M
        }

    def owner_center_m(self, owner: str) -> np.ndarray:
        if owner == "toaster":
            return np.asarray(self.scene.toaster_center_xy_m, dtype=float)
        return np.asarray(self.scene.bread_box_center_m[:2], dtype=float)

    def object_xy_m(self, joints_rad: np.ndarray, location: str) -> tuple[float, float]:
        pad, _, _ = self.tool.tool_pose(joints_rad)
        seat = self._seat[location]
        lateral, height_offset = SEAT_REFERENCE_M[location]
        lean = -SLICE_LEAN_TAN * (pad[2] - seat[2] - height_offset)
        reference = seat[:2] + np.array([lateral, lean])
        solved = self.owner_center_m(owner_of(location)) + pad[:2] - reference
        return (float(solved[0]), float(solved[1]))

    def jaw_elevation_deg(self, joints_rad: np.ndarray) -> float:
        """Elevation of the closing direction for clip diagnostics."""

        _, rotation, _ = self.tool.tool_pose(joints_rad)
        axis = rotation[:, 1]
        return float(np.degrees(np.arcsin(abs(float(axis[2])))))


def read_episode(dataset: Path, episode: int):
    import pandas as pd

    path = dataset / f"data/chunk-000/episode_{episode:06d}.parquet"
    if not path.exists():
        raise ExportError(f"no parquet for episode {episode:06d}")
    frame = pd.read_parquet(path)
    state = np.stack(frame["observation.pos_state"].to_numpy()).astype(float)
    action = np.stack(frame["pos_action"].to_numpy()).astype(float)
    task_index = int(frame["task_index"].iloc[0])
    return state, action, task_index


def export_episode(
    dataset: Path,
    calibration: dict,
    episode: int,
    solvers: dict[tuple[int, str], SceneSolver],
    inherited_mechanism: dict[tuple[int, str], list[dict]],
    layout_id: int | None = None,
) -> dict:
    from tasks.toaster_v2.catalog import get_task

    state, action, task_index = read_episode(dataset, episode)
    task_id = dataset_task_id(task_index)
    # ``layout_id`` is the calibrated clip's own label, which is not always the
    # one the episode ranges give: layout3's task2/task3 clips are episodes
    # 000186/000187, inside layout4's range, warped 70 mm across.  Verification
    # honours the clip; a fresh export follows the documented ranges.
    layout_id = layout_for_episode(episode) if layout_id is None else int(layout_id)
    spec = get_task(task_id)

    joints = np.column_stack(
        [arm_joints_rad(state[:, :5], calibration), gripper_rad(action[:, 5])]
    )

    wanted = transfer_locations(spec)
    anchors: list[dict] = []
    carry_selection = None
    if wanted:
        spans = carry_spans(state[:, 5])
        expected = len(wanted) // 2
        if len(spans) < expected:
            raise ExportError(
                f"episode {episode:06d} shows {len(spans)} carries, "
                f"{task_id} needs {expected}"
            )
        key = (layout_id, task_id)
        if key not in solvers:
            solvers[key] = SceneSolver(layout_id, task_id)
        solver = solvers[key]
        try:
            spans, carry_selection = select_transfer_spans(
                spans, joints, wanted, solver
            )
        except ExportError as error:
            raise ExportError(f"episode {episode:06d} {error}") from error
        for (start, end), pair in zip(spans, range(0, len(wanted), 2)):
            for frame, (kind, location) in zip((start, end), wanted[pair : pair + 2]):
                pose = joints[frame]
                anchors.append(
                    {
                        "frame": int(frame),
                        "owner": owner_of(location),
                        "object_xy": list(solver.object_xy_m(pose, location)),
                        "kind": kind,
                        "tilt_deg": round(solver.jaw_elevation_deg(pose), 2),
                    }
                )
    else:
        # Presses and slider strokes pin no object, so a pure mechanism clip has
        # nothing to solve from and borrows the reference clip's anchor for its
        # cell.  README "专家：复现真机轨迹"; the offset it still needs is the
        # per-step ``mechanism_bias_mm`` the scan fills in.
        borrowed = inherited_mechanism.get((layout_id, task_id))
        if not borrowed:
            raise ExportError(
                f"episode {episode:06d} is {task_id} on layout{layout_id}, "
                "which has no reference clip to borrow a mechanism anchor from"
            )
        for anchor in borrowed:
            anchors.append(
                {**anchor, "frame": min(int(anchor["frame"]), len(joints) - 1)}
            )

    payload = {
        "episode": int(episode),
        "layout": int(layout_id),
        "task": CLIP_TASK_NAME[task_id],
        "task_index": task_index,
        "fps": 30,
        "anchors": anchors,
        "joints_rad": [[round(v, 6) for v in row] for row in joints],
        "toaster_bias_mm": [0.0, 0.0, 0.0],
        "container_bias_mm": [0.0, 0.0, 0.0],
        "grip_bias_rad": 0.0,
    }
    if carry_selection is not None:
        payload["carry_selection"] = carry_selection
    return payload


def reference_clips() -> dict[tuple[int, str], dict]:
    """The calibrated reference clip of every covered cell, keyed by cell."""

    from tasks.toaster_v2.replay.clips import CLIP_DIR

    task_by_legacy = {legacy: task_id for task_id, legacy in CLIP_TASK_NAME.items()}

    return {
        (int(payload["layout"]), task_by_legacy[str(payload["task"])]): payload
        for payload in (
            json.loads(path.read_text())
            for path in sorted(CLIP_DIR.glob("layout*_task*.json"))
        )
    }


def mechanism_anchors(references: dict[tuple[int, str], dict]) -> dict:
    return {
        key: [a for a in payload["anchors"] if a["kind"] == "mechanism"]
        for key, payload in references.items()
    }


def verify(dataset: Path, calibration: dict) -> int:
    """Re-export every calibrated clip and diff the parts the rules derive."""

    references = reference_clips()
    inherited = mechanism_anchors(references)
    solvers: dict[tuple[int, str], SceneSolver] = {}
    worst_joint = 0.0
    worst_anchor_m = 0.0
    frame_errors = 0
    failures = 0

    for (layout_id, task_id), want in sorted(references.items()):
        try:
            got = export_episode(
                dataset,
                calibration,
                int(want["episode"]),
                solvers,
                inherited,
                layout_id=layout_id,
            )
        except ExportError as error:
            print(f"  layout{layout_id} {task_id}: FAILED {error}")
            failures += 1
            continue
        joint_error = float(
            np.abs(
                np.asarray(got["joints_rad"]) - np.asarray(want["joints_rad"])
            ).max()
        )
        anchor_error = 0.0
        for a, b in zip(got["anchors"], want["anchors"]):
            frame_errors += int(a["frame"] != b["frame"])
            anchor_error = max(
                anchor_error,
                float(
                    np.abs(
                        np.asarray(a["object_xy"]) - np.asarray(b["object_xy"])
                    ).max()
                ),
            )
        worst_joint = max(worst_joint, joint_error)
        worst_anchor_m = max(worst_anchor_m, anchor_error)
        print(
            f"  layout{layout_id} {task_id}: ep{want['episode']:06d} "
            f"joints {joint_error:.2e} rad, anchors {anchor_error * 1000:.4f} mm"
        )

    print(
        f"\nworst joint error {worst_joint:.2e} rad, "
        f"worst anchor error {worst_anchor_m * 1000:.4f} mm, "
        f"{frame_errors} frame mismatches, {failures} failures"
    )
    # 5e-6 rad is the baked clips' own six-decimal rounding, not a disagreement.
    ok = worst_joint < 1e-5 and worst_anchor_m < 1e-5 and not frame_errors
    print("VERIFY PASS" if ok and not failures else "VERIFY FAIL")
    return 0 if ok and not failures else 1


def episodes_in(dataset: Path) -> list[int]:
    return sorted(
        int(path.stem.removeprefix("episode_"))
        for path in (dataset / "data/chunk-000").glob("episode_*.parquet")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--layout", action="append", type=int, dest="layouts")
    parser.add_argument("--episodes", type=str)
    args = parser.parse_args(argv)

    calibration = load_calibration(args.calibration)
    if args.verify:
        return verify(args.dataset, calibration)
    if args.out is None:
        parser.error("--out is required unless --verify")

    references = reference_clips()
    inherited = mechanism_anchors(references)
    reference_episodes = {int(p["episode"]) for p in references.values()}
    solvers: dict[tuple[int, str], SceneSolver] = {}

    if args.episodes:
        wanted: Iterable[int] = [int(v) for v in args.episodes.split(",")]
    else:
        wanted = episodes_in(args.dataset)

    args.out.mkdir(parents=True, exist_ok=True)
    kept, skipped = 0, []
    manifest = []
    for episode in wanted:
        try:
            clip = export_episode(
                args.dataset, calibration, episode, solvers, inherited
            )
        except ExportError as error:
            skipped.append({"episode": episode, "reason": str(error)})
            continue
        task_id = dataset_task_id(int(clip["task_index"]))
        if args.tasks and task_id not in args.tasks:
            continue
        if args.layouts and clip["layout"] not in args.layouts:
            continue
        name = clip_filename(int(clip["layout"]), task_id, episode)
        (args.out / name).write_text(json.dumps(clip, separators=(",", ":")))
        manifest.append(
            {
                "file": name,
                "episode": episode,
                "layout": clip["layout"],
                "task": task_id,
                "frames": len(clip["joints_rad"]),
                "anchors": len(clip["anchors"]),
                "is_reference": episode in reference_episodes,
            }
        )
        kept += 1

    (args.out / "_manifest.json").write_text(
        json.dumps({"clips": manifest, "skipped": skipped}, indent=1)
    )
    print(f"exported {kept} clips, skipped {len(skipped)}, to {args.out}")
    per_cell: dict[str, int] = {}
    for row in manifest:
        key = f"layout{row['layout']}_{row['task']}"
        per_cell[key] = per_cell.get(key, 0) + 1
    for key in sorted(per_cell):
        print(f"  {key}: {per_cell[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
