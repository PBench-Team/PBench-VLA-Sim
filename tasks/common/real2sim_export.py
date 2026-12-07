"""Export frozen real2sim drives as a LeRobot v2.1 dataset (three cameras, ``so101-sim-policy-v1`` contract).

The microwave and toaster datasets replay frozen 30 Hz joint targets bundled under
``tasks/<task>/data/real2sim_drives/``.  For every drive this exporter:
1. replays it with the task's ``tasks.<task>.real2sim.replay``;
2. requires that the arm trajectory equals the frozen stage replay bit for bit and that the task succeeds,
   otherwise the episode is rejected (``trials.jsonl``) and not written;
3. records a causal pre-step snapshot per 30 Hz tick: observation = state before the tick, action = the
   pending absolute joint target (same alignment as the expert collections);
4. renders the three cameras offline from the snapshots and streams them into ``LeRobotV21Writer``.

Workers write shards; the merge numbers the episodes by real episode index, rewrites the global
``index`` / ``task_index`` columns (``tasks.jsonl`` follows the catalog order) and writes
``meta/collection_manifest.json``.

The task modules own the entry point and pass themselves in (``tasks/common`` names no task):

    MUJOCO_GL=egl uv run --no-sync python -m tasks.microwave.real2sim \\
        --output-dir ./datasets/microwave --workers 8 --egl-device 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "so101_real2sim_export_v1"
RECORDING_MODE = "real2sim_replay_pre_step_state_snapshot_offline_render"
OBSERVATION_ACTION_ALIGNMENT = "pre_step_observation_with_pending_control"
FPS = 30


@dataclass(frozen=True)
class Real2SimTrial:
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.meta)


def _task_module(module: str):
    """The task's real2sim module: ``replay(meta, q30, on_pre_step)`` and ``task_order()``."""
    import importlib

    return importlib.import_module(module)


def load_drive(path: Path) -> dict[str, Any]:
    z = np.load(path)
    return {"q30": z["q30"], "real_frame": z["real_frame"], "lib_qpos": z["lib_qpos"],
            "meta": json.loads(str(z["meta"]))}


def episode_records(env, snaps: list[dict[str, Any]], real_frame: np.ndarray, success: bool):
    """Render the snapshots (no physics) into ``StepRecord``s; yields one per 30 Hz sample."""
    import mujoco

    from tasks.common.arm import Arm
    from tasks.common.eef_pose import EefPoseHelper, unwrap_rpy
    from tasks.common.recorder import StepRecord

    model, data = env.model, env.data
    arm = Arm(model, data)
    eef = EefPoseHelper(model, arm)
    prev_s = prev_a = None
    last = len(snaps) - 1
    for i, s in enumerate(snaps):
        data.qpos[:] = s["qpos"]
        data.qvel[:] = s["qvel"]
        data.ctrl[:] = s["ctrl"]
        data.time = s["time"]
        mujoco.mj_forward(model, data)
        obs = data.qpos[arm.qadr].astype(np.float32)
        action = data.ctrl[arm.aids].astype(np.float32)
        eef_s = eef.pose_from_joints(data, obs)
        eef_a = eef.pose_from_joints(data, action)
        target_world = eef.fk_data.site_xpos[arm.tcp].copy()  # TCP of the pending target (last FK call)
        if prev_s is not None:
            eef_s[3:6] = unwrap_rpy(eef_s[3:6], prev_s)
            eef_a[3:6] = unwrap_rpy(eef_a[3:6], prev_a)
        prev_s, prev_a = eef_s[3:6].copy(), eef_a[3:6].copy()
        img = env.render_cameras()
        done = bool(success and i == last)
        rf = int(real_frame[i])
        yield StepRecord(
            observation_state=obs, action=action, eef_state=eef_s, eef_action=eef_a,
            wrist_image=img["wrist_camera"], left_rear_image=img["overhead_left_camera"],
            right_rear_image=img["overhead_right_camera"],
            stage="real" if rf >= 0 else "bridge",
            tcp_pos=[float(v) for v in data.site_xpos[arm.tcp]],
            target_pos=[float(v) for v in target_world],
            env_success=done, effective_success=done,
            metrics={"reward": float(done), "real_frame": float(rf)},
        )


def export_episode(module: str, writer, drive: dict[str, Any], episode_index: int, attempt_index: int,
                   save_preview: bool) -> dict[str, Any]:
    M = _task_module(module)
    meta = drive["meta"]
    snaps: list[dict[str, Any]] = []

    def snap(k, env):
        d = env.data
        snaps.append({"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "ctrl": d.ctrl.copy(), "time": float(d.time)})

    t0 = time.time()
    env, res = M.replay(meta, drive["q30"], on_pre_step=snap)
    try:
        same = bool(np.array_equal(res["qpos"], drive["lib_qpos"]))
        reason = None if same and res["success"] else ("replay_mismatch" if not same else "task_failed")
        trial = Real2SimTrial({k: meta.get(k) for k in ("clip", "real_episode", "task_id", "task_index", "level",
                                                        "source", "layout", "slice_jitter", "tiramisu", "init")})
        info = {"real2sim": {k: v for k, v in meta.items() if k not in ("labels",)},
                "failure_reason": res["evaluation"].get("failure_reason")}
        if reason:
            writer.write_trial_result(attempt_index=attempt_index, trial=trial, success=False, frame_count=0,
                                      reject_reason=reason, trial_metadata=info)
            return {"clip": meta["clip"], "written": False, "reason": reason}
        last: list = []

        def records():
            for r in episode_records(env, snaps, drive["real_frame"], res["success"]):
                last[:] = [r]
                yield r

        writer.write_episode(episode_index=episode_index, records=records(), save_preview=save_preview,
                             task=meta["instruction"], trace_metadata={"real2sim": info["real2sim"]})
        writer.write_trial_result(attempt_index=attempt_index, trial=trial, success=True, frame_count=len(snaps),
                                  episode_index=episode_index, records=last, trial_metadata=info)
        return {"clip": meta["clip"], "written": True, "frames": len(snaps), "s": round(time.time() - t0, 1)}
    finally:
        env.close()


def _shard(args) -> list[dict[str, Any]]:
    module, shard_dir, jobs, save_preview = args
    from tasks.common.recorder import LeRobotV21Writer

    writer = LeRobotV21Writer(Path(shard_dir), fps=FPS, overwrite=True)
    out = []
    for episode_index, path in jobs:
        r = export_episode(module, writer, load_drive(Path(path)), episode_index, episode_index, save_preview)
        out.append(r)
        print(json.dumps(r), flush=True)
    writer.write_metadata(total_episodes=sum(r["written"] for r in out))
    return out


def _vec_stats(values: np.ndarray) -> dict[str, list]:
    v = np.asarray(values, np.float64).reshape(len(values), -1)
    return {"mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "max": v.max(0).tolist(),
            "min": v.min(0).tolist(), "count": [len(v)]}


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def merge(
    module: str,
    shards: list[Path],
    out: Path,
    drives: Path,
    save_preview: bool,
    *,
    expected_episodes: int | None = None,
    wall_s: float | None = None,
    copy_shards: bool = False,
    manifest_output_dir: Path | None = None,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tasks.common.recorder import VIDEO_KEYS, validate_episode_files

    transfer = shutil.copy2 if copy_shards else shutil.move
    order = _task_module(module).task_order()
    eps, rejected = [], []
    for sd in shards:
        stats = {e["episode_index"]: e["stats"] for e in _jsonl(sd / "meta" / "episodes_stats.jsonl")}
        tri = {}
        for t in _jsonl(sd / "meta" / "trials.jsonl"):
            if t["episode_index"] is None:
                rejected.append(t)
            else:
                tri[t["episode_index"]] = t
        for e in _jsonl(sd / "meta" / "episodes.jsonl"):
            i = e["episode_index"]
            eps.append({"shard": sd, "old": i, "length": e["length"], "task": e["tasks"][0], "stats": stats[i],
                        "trial": tri[i]})
    if expected_episodes is not None and len(eps) != expected_episodes:
        raise RuntimeError(f"merged {len(eps)}/{expected_episodes} episodes")
    eps.sort(key=lambda e: e["trial"]["trial"]["real_episode"])
    for sub in ("data/chunk-000", "meta/expert_traces", *(f"videos/chunk-000/{k}" for k in VIDEO_KEYS)):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if save_preview:
        (out / "videos/chunk-000/preview").mkdir(parents=True, exist_ok=True)
    offset = 0
    ep_rows, stat_rows, sum_rows, trial_rows = [], [], [], []
    keys = list(VIDEO_KEYS) + (["preview"] if save_preview else [])
    for new, e in enumerate(eps):
        old_name, new_name = f"episode_{e['old']:06d}", f"episode_{new:06d}"
        sd = e["shard"]
        table = pq.read_table(sd / "data/chunk-000" / f"{old_name}.parquet")
        n = table.num_rows
        ti = order.index(e["task"])
        cols = {"episode_index": [new] * n, "index": list(range(offset, offset + n)), "task_index": [ti] * n}
        for name, vals in cols.items():
            table = table.set_column(table.schema.get_field_index(name), name, pa.array(vals, type=pa.int64()))
        pq.write_table(table, out / "data/chunk-000" / f"{new_name}.parquet")
        sums = {}
        for k in keys:
            dst = out / "videos/chunk-000" / k / f"{new_name}.mp4"
            transfer(str(sd / "videos/chunk-000" / k / f"{old_name}.mp4"), dst)
            sums[k] = hashlib.sha256(dst.read_bytes()).hexdigest()
        transfer(
            str(sd / "meta/expert_traces" / f"{old_name}.json"),
            out / "meta/expert_traces" / f"{new_name}.json",
        )
        st = dict(e["stats"])
        for name, vals in cols.items():
            st[name] = _vec_stats(np.asarray(vals)[:, None])
        validate_episode_files(out, new, n, sums)
        ep_rows.append({"episode_index": new, "tasks": [e["task"]], "length": n})
        stat_rows.append({"episode_index": new, "stats": st})
        sum_rows.append({"episode_index": new, "sha256": sums})
        trial_rows.append({**e["trial"], "episode_index": new, "attempt_index": new})
        offset += n
    meta_dir = out / "meta"
    for name, rows in (("episodes", ep_rows), ("episodes_stats", stat_rows), ("video_checksums", sum_rows),
                       ("trials", trial_rows + [{**r, "attempt_index": len(trial_rows) + i}
                                                for i, r in enumerate(rejected)])):
        (meta_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    info = json.loads((shards[0] / "meta/info.json").read_text())
    info.update(total_episodes=len(eps), total_frames=offset, total_tasks=len(order),
                total_videos=len(eps) * len(VIDEO_KEYS), splits={"train": f"0:{len(eps)}"})
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta_dir / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                  for i, t in enumerate(order)))
    shutil.copy2(shards[0] / "meta/modality.json", meta_dir / "modality.json")
    levels = Counter(e["trial"]["trial"]["level"] for e in eps)
    per_task = Counter(e["task"] for e in eps)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        rev_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo_root,
        )
        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo_root,
        )
        rev = rev_res.stdout.strip() if rev_res.returncode == 0 else None
        dirty = bool(status_res.stdout.strip()) if status_res.returncode == 0 else True
    except OSError:
        rev, dirty = None, True
    from tasks.common.cadence import DEFAULT_CADENCE

    manifest = {
        "schema": SCHEMA,
        "task_module": module,
        "drives": str(drives.resolve()),
        "output_dir": str((manifest_output_dir or out).resolve()),
        "recording_mode": RECORDING_MODE, "observation_action_alignment": OBSERVATION_ACTION_ALIGNMENT,
        "dataset_fps": FPS, "cadence": str(DEFAULT_CADENCE), "save_preview": save_preview,
        "episode_order": "real_episode", "episodes": len(eps), "saved_episodes": len(eps),
        "expected_episodes": expected_episodes if expected_episodes is not None else len(eps),
        "frames": offset,
        "levels": dict(levels), "per_task": {str(order.index(t)): c for t, c in sorted(per_task.items(),
                                                                                    key=lambda x: order.index(x[0]))},
        "rejected": [{"clip": r["trial"].get("clip"), "reason": r.get("reject_reason")} for r in rejected],
        "automatic_checks_passed": not rejected and (expected_episodes is None or len(eps) == expected_episodes),
        "code": {"git_rev": rev, "dirty": dirty},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if wall_s is not None:
        manifest["wall_s"] = wall_s
    (meta_dir / "collection_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def _resolve_drive_dir(drives: Path) -> Path:
    drive_dir = drives / "drives" if (drives / "drives").is_dir() else drives
    if not drive_dir.is_dir() or not any(drive_dir.glob("*.npz")):
        raise FileNotFoundError(f"no *.npz drives found under {drives}")
    return drive_dir


def export_dataset(
    module: str,
    drives: Path,
    output_dir: Path,
    *,
    work_dir: Path | None = None,
    workers: int = 8,
    egl_device: int | None = None,
    clips: Sequence[str] | None = None,
    save_preview: bool = True,
    keep_work: bool = False,
) -> dict[str, Any]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if egl_device is not None and egl_device < 0:
        raise ValueError("egl_device must be non-negative")
    output_dir = Path(output_dir).resolve()
    drives = Path(drives).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output already exists: {output_dir}")
    used_default_work = work_dir is None
    work = (
        output_dir.parent / ".work" / output_dir.name
        if used_default_work
        else Path(work_dir).resolve()
    )
    if work == output_dir or output_dir in work.parents or work in output_dir.parents:
        raise ValueError("output_dir and work_dir must not overlap")
    if work.exists():
        raise FileExistsError(f"work directory already exists: {work}")

    drive_dir = _resolve_drive_dir(drives)
    paths = sorted(drive_dir.glob("*.npz"))
    if clips:
        wanted = set(clips)
        paths = [p for p in paths if p.stem in wanted]
    if not paths:
        raise FileNotFoundError(f"no matching *.npz drives under {drive_dir}")

    metas = [(json.loads(str(np.load(p)["meta"])), p) for p in paths]
    metas.sort(key=lambda mp: mp[0]["real_episode"])
    jobs = [(i, str(p)) for i, (_, p) in enumerate(metas)]
    work.mkdir(parents=True)
    n = max(1, min(workers, len(jobs)))
    # longest first spreads the load: give every shard a mix by dealing round-robin over sorted lengths
    by_len = sorted(jobs, key=lambda j: -len(np.load(j[1])["q30"]))
    shard_jobs = [by_len[k::n] for k in range(n)]
    shard_dirs = [work / f"shard_{k:02d}" for k in range(n)]
    t0 = time.time()

    prev_gl = os.environ.get("MUJOCO_GL")
    prev_egl = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    os.environ["MUJOCO_GL"] = "egl"
    if egl_device is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
    try:
        # spawn: the task module imported mujoco before MUJOCO_GL was set; fresh workers pick up EGL
        with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as ex:
            results = [
                r
                for rs in ex.map(
                    _shard,
                    [(module, str(sd), sj, save_preview) for sd, sj in zip(shard_dirs, shard_jobs)],
                )
                for r in rs
            ]
    finally:
        if prev_gl is None:
            os.environ.pop("MUJOCO_GL", None)
        else:
            os.environ["MUJOCO_GL"] = prev_gl
        if prev_egl is None:
            os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        else:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = prev_egl

    bad = [r for r in results if not r["written"]]
    if bad:
        (work / "export_failure.json").write_text(
            json.dumps({"rejected": bad, "total": len(jobs)}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"real2sim export rejected {len(bad)}/{len(jobs)} episodes; work retained at {work}")
    staged = work / "_merged"
    man = merge(
        module,
        shard_dirs,
        staged,
        drives,
        save_preview,
        expected_episodes=len(jobs),
        wall_s=round(time.time() - t0, 1),
        copy_shards=keep_work,
        manifest_output_dir=output_dir,
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        output_dir.rmdir()
    try:
        staged.rename(output_dir)
    except OSError:
        shutil.move(str(staged), str(output_dir))
    if not keep_work:
        shutil.rmtree(work)
        if used_default_work and work.parent.exists() and not any(work.parent.iterdir()):
            work.parent.rmdir()
    return man


def _build_parser(module: str) -> argparse.ArgumentParser:
    default_drives = getattr(_task_module(module), "DEFAULT_DRIVES_DIR", None)
    ap = argparse.ArgumentParser(description=f"real2sim export ({module})")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--drives",
        type=Path,
        default=default_drives,
        required=default_drives is None,
        help="directory containing *.npz drives (default: bundled drives)",
    )
    ap.add_argument("--work-dir", type=Path, help="temporary shard directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--egl-device", type=int, help="EGL device index")
    ap.add_argument("--clips", nargs="*", help="subset (smoke test)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--keep-work", action="store_true")
    return ap


def main(module: str, argv: list[str] | None = None) -> None:
    a = _build_parser(module).parse_args(argv)
    man = export_dataset(
        module,
        a.drives,
        a.output_dir,
        work_dir=a.work_dir,
        workers=a.workers,
        egl_device=a.egl_device,
        clips=a.clips,
        save_preview=not a.no_preview,
        keep_work=a.keep_work,
    )
    print(
        json.dumps(
            {
                "episodes": man["episodes"],
                "frames": man["frames"],
                "levels": man["levels"],
                "rejected": man["rejected"],
                "wall_s": man.get("wall_s"),
                "automatic_checks_passed": man["automatic_checks_passed"],
            }
        ),
        flush=True,
    )

