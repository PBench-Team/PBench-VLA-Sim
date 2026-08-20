"""原始 episode 库：staging → library → trash。

采集台**不直接写数据集**。录制期间只把低维 MuJoCo 状态快照攒在内存里，保存时落成一个
自包含的 episode 目录；导出是一个完全独立的只读步骤（见 :mod:`sim_collect_studio.exporter`）。
这样跑坏的 attempt 零成本丢弃，跨会话可以续采，选错了还能重新导出。

``meta.json`` 即索引，不用数据库 —— 直接 ``glob("*/*/*/meta.json")`` 扫描。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from sim_collect_studio.paths import library_root, staging_root, trash_root

# states.npz 里的数组名。qpos/qvel/ctrl 是完整的 MuJoCo 状态，导出时重放渲染用；
# pos_state/pos_action 是 6 维机械臂列，直接对应数据集的两列。
STATE_ARRAYS = ("qpos", "qvel", "ctrl", "sim_time", "pos_state", "pos_action")

META_FILENAME = "meta.json"
STATES_FILENAME = "states.npz"
PREVIEW_FILENAME = "preview.mp4"

STATUS_SAVED = "saved"
STATUS_TRASHED = "trashed"


@dataclass
class EpisodeMeta:
    """一条 episode 的全部索引信息。"""

    episode_id: str
    family: str
    task_id: str
    instruction: str
    session: str
    frames: int
    fps: int
    created_at: str
    robot_initial_qpos_rad: list[float]
    wrist_roll_offset_deg: float
    leader_source: str
    status: str = STATUS_SAVED
    encoding: bool = False
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EpisodeMeta:
        known = {key: raw[key] for key in cls.__dataclass_fields__ if key in raw}
        return cls(**known)


def new_session_id() -> str:
    """批次 = 服务进程启动时刻。"""
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def next_episode_id(family: str) -> str:
    """全族自增编号，跨任务唯一，且跨会话不重复（扫描 library + trash + staging）。"""
    used = -1
    for root in (library_root(family), trash_root(family), staging_root(family)):
        if not root.is_dir():
            continue
        for path in root.rglob("episode_*"):
            if not path.is_dir():
                continue
            suffix = path.name.removeprefix("episode_")
            if suffix.isdigit():
                used = max(used, int(suffix))
    return f"episode_{used + 1:06d}"


def staging_dir(family: str, session: str, episode_id: str) -> Path:
    return staging_root(family) / session / episode_id


def _destination(root: Path, meta: EpisodeMeta) -> Path:
    return root / meta.task_id / meta.session / meta.episode_id


def write_staged_episode(
    directory: Path,
    meta: EpisodeMeta,
    arrays: dict[str, np.ndarray],
) -> None:
    """把一条录制落到 staging 目录。"""
    missing = [name for name in STATE_ARRAYS if name not in arrays]
    if missing:
        raise ValueError(f"states 缺少数组：{missing}")
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / STATES_FILENAME, **arrays)
    write_meta(directory, meta)


def write_meta(directory: Path, meta: EpisodeMeta) -> None:
    (directory / META_FILENAME).write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_meta(directory: Path) -> EpisodeMeta:
    raw = json.loads((directory / META_FILENAME).read_text(encoding="utf-8"))
    return EpisodeMeta.from_dict(raw)


def load_states(directory: Path) -> dict[str, np.ndarray]:
    with np.load(directory / STATES_FILENAME) as handle:
        return {name: handle[name] for name in handle.files}


def promote(directory: Path, meta: EpisodeMeta) -> Path:
    """把 staging 目录晋升进 library。"""
    target = _destination(library_root(meta.family), meta)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(directory), str(target))
    return target


def discard(directory: Path) -> None:
    """丢弃一条未保存的录制，零成本。"""
    shutil.rmtree(directory, ignore_errors=True)


def _scan(root: Path, status: str, family: str) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for meta_path in root.glob("*/*/*/" + META_FILENAME):
        directory = meta_path.parent
        try:
            meta = read_meta(directory)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        meta.status = status
        meta.family = family
        row = meta.to_dict()
        row["dir"] = str(directory)
        row["has_preview"] = (directory / PREVIEW_FILENAME).is_file()
        rows.append(row)
    return rows


def list_episodes(family: str, *, include_trash: bool = False) -> list[dict[str, Any]]:
    """列出一个任务族的 episode，按 episode_id 排序。"""
    rows = _scan(library_root(family), STATUS_SAVED, family)
    if include_trash:
        rows.extend(_scan(trash_root(family), STATUS_TRASHED, family))
    rows.sort(key=lambda row: row["episode_id"])
    return rows


def find_episode(family: str, episode_id: str) -> dict[str, Any] | None:
    for row in list_episodes(family, include_trash=True):
        if row["episode_id"] == episode_id:
            return row
    return None


def move_episode(family: str, episode_id: str, *, to_trash: bool) -> dict[str, Any]:
    """标废或恢复一条 episode。"""
    row = find_episode(family, episode_id)
    if row is None:
        raise ValueError(f"找不到 episode {episode_id}")
    source = Path(row["dir"])
    meta = read_meta(source)
    root = trash_root(family) if to_trash else library_root(family)
    target = _destination(root, meta)
    if target == source:
        return row
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(source), str(target))
    meta.status = STATUS_TRASHED if to_trash else STATUS_SAVED
    write_meta(target, meta)
    result = meta.to_dict()
    result["dir"] = str(target)
    result["has_preview"] = (target / PREVIEW_FILENAME).is_file()
    return result


def recover_staging(family: str) -> list[str]:
    """清掉上次异常退出留下的 staging 目录，返回被清掉的路径。"""
    root = staging_root(family)
    if not root.is_dir():
        return []
    removed = []
    for session_dir in sorted(root.iterdir()):
        if session_dir.is_dir():
            removed.append(str(session_dir))
            shutil.rmtree(session_dir, ignore_errors=True)
    return removed


def counts_by_task(family: str) -> dict[str, int]:
    """每个 task_id 已保存的 episode 条数，供前端把任务分成已采集 / 未采集。"""
    counts: dict[str, int] = {}
    for row in list_episodes(family):
        counts[row["task_id"]] = counts.get(row["task_id"], 0) + 1
    return counts


__all__ = [
    "META_FILENAME",
    "PREVIEW_FILENAME",
    "STATES_FILENAME",
    "STATE_ARRAYS",
    "STATUS_SAVED",
    "STATUS_TRASHED",
    "EpisodeMeta",
    "counts_by_task",
    "discard",
    "find_episode",
    "list_episodes",
    "load_states",
    "move_episode",
    "new_session_id",
    "next_episode_id",
    "promote",
    "read_meta",
    "recover_staging",
    "staging_dir",
    "write_meta",
    "write_staged_episode",
]
