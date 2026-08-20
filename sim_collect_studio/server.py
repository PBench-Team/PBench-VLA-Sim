"""FastAPI 服务：REST 控制 + 单帧 JPEG 预览 + 静态前端。

预览刻意用「可取消的单帧 JPEG 轮询」而不是 MJPEG 长连接：长连接切页后会占满浏览器的
6 个连接槽，而单帧轮询后端只要三行、无帧时返回 204，前端用 AbortController 一键取消。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from sim_collect_studio import exporter, library
from sim_collect_studio.leader import (
    DEFAULT_LEADER_ID,
    DEFAULT_WRIST_ROLL_OFFSET_DEG,
)
from sim_collect_studio.paths import STATIC
from sim_collect_studio.registry import FAMILIES, list_tasks
from sim_collect_studio.session import StudioError, StudioSession
from sim_collect_studio.views import PREVIEW_ROLES

app = FastAPI(title="SO101 Sim Collect Studio")
session = StudioSession()

# 同时只允许一个导出任务在跑。
EXPORT_JOB: dict[str, Any] = {"state": "idle"}
_export_lock = threading.Lock()


# ---------------------------------------------------------------- 请求体
class TaskSelect(BaseModel):
    family: str
    task_id: str


class TeleopStart(BaseModel):
    fake: bool = False
    port: str | None = None
    leader_id: str = DEFAULT_LEADER_ID
    wrist_roll_offset_deg: float = DEFAULT_WRIST_ROLL_OFFSET_DEG


class FreeCameraNudge(BaseModel):
    d_azimuth: float = 0.0
    d_elevation: float = 0.0
    d_distance: float = 0.0
    reset: bool = False


class ExportRequest(BaseModel):
    family: str
    name: str
    episode_ids: list[str] | None = None
    task_ids: list[str] | None = None
    overwrite: bool = False


def _guard(call, *args, **kwargs):
    """把 StudioError 转成 400，其它异常转成 500，保证前端总能拿到中文原因。"""
    try:
        return call(*args, **kwargs)
    except StudioError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


# ---------------------------------------------------------------- 页面
@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# ---------------------------------------------------------------- 状态
@app.get("/api/status")
def status() -> dict[str, Any]:
    payload = session.status()
    payload["export"] = dict(EXPORT_JOB)
    return payload


@app.get("/api/tasks")
def tasks() -> dict[str, Any]:
    counts = {family: library.counts_by_task(family) for family in FAMILIES}
    rows = []
    for task in list_tasks():
        row = task.to_dict()
        row["collected"] = counts[task.family].get(task.task_id, 0)
        rows.append(row)
    return {"families": list(FAMILIES), "tasks": rows}


@app.post("/api/task/select")
def select_task(request: TaskSelect) -> dict[str, Any]:
    task = _guard(session.select_task, request.family, request.task_id)
    return task.to_dict()


@app.post("/api/scene/reset")
def reset_scene() -> dict[str, str]:
    _guard(session.reset_scene)
    return {"ok": "scene reset"}


# ---------------------------------------------------------------- 遥操
@app.post("/api/teleop/start")
def teleop_start(request: TeleopStart) -> dict[str, str]:
    _guard(
        session.start_teleop,
        fake=request.fake,
        port=request.port,
        leader_id=request.leader_id,
        wrist_roll_offset_deg=request.wrist_roll_offset_deg,
    )
    return {"ok": "starting"}


@app.post("/api/teleop/stop")
def teleop_stop() -> dict[str, str]:
    session.stop_teleop()
    return {"ok": "stopped"}


@app.post("/api/teleop/estop")
def teleop_estop() -> dict[str, str]:
    session.estop()
    return {"ok": "estopped"}


# ---------------------------------------------------------------- 录制
@app.post("/api/rec/start")
def rec_start() -> dict[str, str]:
    _guard(session.rec_start)
    return {"ok": "recording"}


@app.post("/api/rec/pause")
def rec_pause() -> dict[str, str]:
    session.rec_pause()
    return {"ok": "paused"}


@app.post("/api/rec/save")
def rec_save() -> dict[str, Any]:
    return _guard(session.save)


@app.post("/api/rec/discard")
def rec_discard() -> dict[str, str]:
    session.discard()
    return {"ok": "discarded"}


# ---------------------------------------------------------------- 预览
@app.get("/frame/{role}.jpg")
def frame(role: str) -> Response:
    if role not in PREVIEW_ROLES:
        raise HTTPException(status_code=404, detail=f"未知视角 {role}")
    preview = session.preview
    buffer = preview.latest_jpeg(role) if preview is not None else None
    if not buffer:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    return Response(
        buffer,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/view/free")
def view_free(request: FreeCameraNudge) -> dict[str, float]:
    preview = session.preview
    if preview is None:
        raise HTTPException(status_code=400, detail="场景还没有加载")
    if request.reset:
        return preview.reset_free_camera()
    return preview.nudge_free_camera(
        d_azimuth=request.d_azimuth,
        d_elevation=request.d_elevation,
        d_distance=request.d_distance,
    )


# ---------------------------------------------------------------- episode 库
@app.get("/api/episodes")
def episodes(family: str, include_trash: bool = False) -> dict[str, Any]:
    if family not in FAMILIES:
        raise HTTPException(status_code=404, detail=f"未知任务族 {family}")
    return {"episodes": library.list_episodes(family, include_trash=include_trash)}


@app.post("/api/episodes/{family}/{episode_id}/trash")
def trash_episode(family: str, episode_id: str) -> dict[str, Any]:
    return _guard(library.move_episode, family, episode_id, to_trash=True)


@app.post("/api/episodes/{family}/{episode_id}/restore")
def restore_episode(family: str, episode_id: str) -> dict[str, Any]:
    return _guard(library.move_episode, family, episode_id, to_trash=False)


@app.get("/api/episodes/{family}/{episode_id}/preview.mp4")
def episode_preview(family: str, episode_id: str) -> FileResponse:
    row = library.find_episode(family, episode_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"找不到 episode {episode_id}")
    path = Path(row["dir"]) / library.PREVIEW_FILENAME
    if not path.is_file():
        raise HTTPException(status_code=404, detail="审核视频还没渲染好")
    return FileResponse(path, media_type="video/mp4")


# ---------------------------------------------------------------- 导出
@app.post("/api/export")
def start_export(request: ExportRequest) -> dict[str, Any]:
    with _export_lock:
        if EXPORT_JOB.get("state") == "running":
            raise HTTPException(status_code=409, detail="已有导出任务在运行")
        EXPORT_JOB.clear()
        EXPORT_JOB.update(
            {"state": "running", "family": request.family, "name": request.name}
        )

    def worker() -> None:
        def progress(done: int, total: int, episode_id: str) -> None:
            EXPORT_JOB["progress"] = f"{done}/{total} {episode_id}"

        try:
            manifest = exporter.export(
                family=request.family,
                name=request.name,
                episode_ids=request.episode_ids,
                task_ids=request.task_ids,
                overwrite=request.overwrite,
                progress=progress,
            )
            EXPORT_JOB.update({"state": "done", "manifest": manifest})
        except Exception as error:  # noqa: BLE001 - 失败原因要回给前端
            EXPORT_JOB.update({"state": "failed", "error": str(error)})

    threading.Thread(target=worker, name="studio-export", daemon=True).start()
    return dict(EXPORT_JOB)


@app.get("/api/export/status")
def export_status() -> dict[str, Any]:
    return dict(EXPORT_JOB)


@app.on_event("shutdown")
def _shutdown() -> None:
    session.close()


__all__ = ["app", "session"]
