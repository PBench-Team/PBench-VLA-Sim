"""DESK01 场景编辑与随机布局诊断的本地服务器。

用法：``python tasks/desk01/web/server.py [--port 8000]``，然后浏览器打开提示的地址。

- 静态托管本目录（单文件前端 ``index.html``）。
- 子任务判别、指令生成、结构校验全部复用 ``../catalog.py``，前端不重复实现。
- ``scenes/scenes.json`` 仍是唯一权威存储：GET 现读、POST 校验通过后原子写回。
- 目录编辑路径只用标准库；随机几何按需导入 NumPy，完整准备接口按需导入 MuJoCo。
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE

from tasks.desk01 import catalog  # noqa: E402

CATALOG_PATH = catalog.SCENES_PATH

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".css": "text/css",
}


def layout_meta() -> dict:
    """前端渲染/校验所需的目录与布局常量（从 catalog.py 现取，保证单一来源）。"""
    from tasks.desk01.layout import TABLE_X_BOUNDS_M, TABLE_Y_BOUNDS_M

    return {
        "subtasks": catalog.SUBTASKS,
        "box_ids": list(catalog.ALL_BOX_IDS),
        "block_ids": list(catalog.ALL_BLOCK_IDS),
        "box_attrs": {bid: catalog.box_attrs(bid) for bid in catalog.ALL_BOX_IDS},
        "block_attrs": {bid: catalog.block_attrs(bid) for bid in catalog.ALL_BLOCK_IDS},
        "layout": {
            "TABLE_X_BOUNDS_M": list(TABLE_X_BOUNDS_M),
            "TABLE_Y_BOUNDS_M": list(TABLE_Y_BOUNDS_M),
            "BOX_OUTER_X_M": catalog.BOX_OUTER_X_M,
            "BOX_OUTER_Y_M": catalog.BOX_OUTER_Y_M,
            "BOX_CAPACITY": catalog.BOX_CAPACITY,
            "MAX_BLOCKS_PER_SCENE": catalog.MAX_BLOCKS_PER_SCENE,
            "BLOCK_EXTENT_XY_M": {
                k: list(v) for k, v in catalog.BLOCK_EXTENT_XY_M.items()
            },
            "BOX_CONFIG_WHITELIST": [list(c) for c in catalog.BOX_CONFIG_WHITELIST],
        },
    }


def scenes_payload() -> dict:
    """GET /api/scenes 的响应：展开场景（含派生 subtasks/instruction）+ 全局统计 + 元数据。"""
    scenes = catalog.load_scenes(CATALOG_PATH)
    per_subtask = {sid: 0 for sid in catalog.SUBTASKS}
    unclassified = 0
    for sc in scenes:
        for task in sc["tasks"]:
            if not task["subtasks"]:
                unclassified += 1
            for sid in task["subtasks"]:
                per_subtask[sid] += 1
    return {
        "scenes": scenes,
        "stats": {
            "per_scene_tasks": {sc["scene_id"]: len(sc["tasks"]) for sc in scenes},
            "per_subtask": per_subtask,
            "unclassified": unclassified,
        },
        "meta": layout_meta(),
    }


def classify(body: dict) -> tuple[int, dict]:
    """POST /api/classify：对一组资产 + targets 现算子任务与指令（任务编辑时实时反馈）。"""
    try:
        sc = catalog.expand_scene(
            {"id": "?", "boxes": body["boxes"], "blocks": body["blocks"], "tasks": []}
        )
    except (KeyError, ValueError, TypeError) as exc:
        return 400, {"errors": [f"资产非法: {exc}"]}
    targets = body.get("targets")
    if not isinstance(targets, dict):
        return 400, {"errors": ["targets 必须是对象"]}
    return 200, {
        "subtasks": catalog.classify_targets(sc, targets),
        "instruction": catalog.build_instruction(sc, targets),
    }


def enumerate(body: dict) -> tuple[int, dict]:
    """POST /api/enumerate：枚举一组资产下所有合法任务组合（复用 catalog.enumerate_tasks）。

    入参 ``{boxes, blocks, all}``；``all`` 为 true 时连未归类组合一并返回。
    """
    try:
        sc = catalog.expand_scene(
            {"id": "?", "boxes": body["boxes"], "blocks": body["blocks"], "tasks": []}
        )
    except (KeyError, ValueError, TypeError) as exc:
        return 400, {"errors": [f"资产非法: {exc}"]}
    tasks = catalog.enumerate_tasks(sc, only_classified=not body.get("all"))
    return 200, {"tasks": tasks}


def _scene_task_seed(body: dict) -> tuple[dict, int, int]:
    selected = (
        catalog.expand_scene(body["scene"])
        if isinstance(body.get("scene"), dict)
        else catalog.get_scene(str(body["scene_id"]), CATALOG_PATH)
    )
    errors = catalog.validate_scene(selected)
    if errors:
        raise ValueError("; ".join(errors))
    task_index = int(body.get("task_index", 0))
    if not 0 <= task_index < len(selected["tasks"]):
        raise IndexError(
            f"task_index {task_index} 超出场景 {selected['scene_id']} 的任务范围"
        )
    return selected, task_index, int(body.get("layout_seed", 0))


def sample_layout(body: dict) -> tuple[int, dict]:
    """POST /api/layout/sample：只做确定性几何采样，供前端即时预览。"""
    try:
        selected, task_index, layout_seed = _scene_task_seed(body)
        from tasks.desk01.layout import instantiate_scene, validate_instance_geometry

        instance = instantiate_scene(
            selected,
            layout_seed,
            task_index=task_index,
            sampling_mode=str(body.get("sampling_mode", "initial_clearance_guided")),
        )
        errors = validate_instance_geometry(selected, instance)
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        return 400, {"errors": [str(exc)]}
    task = selected["tasks"][task_index]
    return 200, {
        "success": not errors,
        "instance": instance.to_dict(),
        "geometry_errors": errors,
        "targets": task["targets"],
        "instruction": catalog.build_instruction(selected, task["targets"]),
    }


def prepare_layout(body: dict) -> tuple[int, dict]:
    """POST /api/layout/prepare：物理校验 + 抓取/顺序/路径规划。"""
    try:
        selected, task_index, layout_seed = _scene_task_seed(body)
        settle_steps = int(body.get("settle_steps", 250))
        from tasks.desk01.pipeline import prepare_episode

        prepared = prepare_episode(
            selected,
            task_index,
            layout_seed,
            settle_steps=settle_steps,
            sampling_mode=str(body.get("sampling_mode", "initial_clearance_guided")),
        )
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        return 400, {"errors": [str(exc)]}
    except ImportError as exc:
        return 503, {
            "errors": [f"规划接口需要 so101-nexus MuJoCo 环境，当前导入失败: {exc}"]
        }
    payload = prepared.to_dict()
    targets = selected["tasks"][task_index]["targets"]
    payload["instruction"] = catalog.build_instruction(selected, targets)
    payload["targets"] = targets
    return 200, payload


def _expand_all(body: dict) -> tuple[list[dict] | None, tuple[int, dict] | None]:
    """公共：把 collapse 形式的全量场景展开；失败返回 (None, (状态码, 错误体))。"""
    try:
        return [catalog.expand_scene(raw) for raw in body["scenes"]], None
    except (KeyError, ValueError, TypeError) as exc:
        return None, (400, {"errors": [f"场景数据非法: {exc}"]})


def classify_all(body: dict) -> tuple[int, dict]:
    """POST /api/classify_all：对全量场景的每个任务现算 subtasks + instruction（导出勾选树用）。"""
    expanded, err = _expand_all(body)
    if err:
        return err
    out = []
    for sc in expanded:
        tasks = [
            {
                "subtasks": catalog.classify_targets(sc, t["targets"]),
                "instruction": catalog.build_instruction(sc, t["targets"]),
            }
            for t in sc["tasks"]
        ]
        out.append({"id": sc["scene_id"], "tasks": tasks})
    return 200, {"scenes": out}


def export(body: dict) -> tuple[int, dict]:
    """POST /api/export：把勾选的 (场景, 任务) 导出为 tasks.jsonl / scenes.jsonl 文本。

    入参 ``{scenes, selection, subtasks}``：

    - ``selection``: ``[{"scene": 场景id, "tasks": [任务下标, ...]}]``，导出顺序即此顺序；
    - ``subtasks``: 子任务过滤（如 ``["T1", "T3"]``），空 = 不限制；``"__none__"`` 匹配未归类任务。

    逐行对应：``tasks.jsonl`` 为 ``{"task_index", "task"}``（LeRobot 用），``scenes.jsonl``
    含场景/资产/targets/子任务/指令，``task_index`` 两文件一致。
    """
    expanded, err = _expand_all(body)
    if err:
        return err
    by_id = {sc["scene_id"]: sc for sc in expanded}
    subfilter = set(body.get("subtasks") or [])

    task_lines: list[str] = []
    scene_lines: list[str] = []
    errors: list[str] = []
    idx = 0
    for sel in body.get("selection") or []:
        sc = by_id.get(sel.get("scene"))
        if sc is None:
            errors.append(f"未知场景 id {sel.get('scene')!r}")
            continue
        for ti in sel.get("tasks") or []:
            if not (0 <= ti < len(sc["tasks"])):
                errors.append(f"{sc['scene_id']}: 任务下标 {ti} 越界")
                continue
            targets = sc["tasks"][ti]["targets"]
            subs = catalog.classify_targets(sc, targets)
            if subfilter and not (
                set(subs) & subfilter or ("__none__" in subfilter and not subs)
            ):
                continue
            instr = catalog.build_instruction(sc, targets)
            task_lines.append(
                json.dumps({"task_index": idx, "task": instr}, ensure_ascii=False)
            )
            scene_lines.append(
                json.dumps(
                    {
                        "scene_id": sc["scene_id"],
                        "task_index": idx,
                        "subtasks": subs,
                        "boxes": [b["id"] for b in sc["boxes"]],
                        "blocks": [b["id"] for b in sc["blocks"]],
                        "targets": targets,
                        "instruction": instr,
                    },
                    ensure_ascii=False,
                )
            )
            idx += 1
    if errors:
        return 400, {"errors": errors}
    return 200, {
        "count": idx,
        "tasks_jsonl": "\n".join(task_lines) + ("\n" if task_lines else ""),
        "scenes_jsonl": "\n".join(scene_lines) + ("\n" if scene_lines else ""),
    }


def save(body: dict) -> tuple[int, dict]:
    """POST /api/scenes：校验全量场景并写回 scenes.json。返回 (HTTP 状态码, 响应体)。"""
    raw_scenes = body.get("scenes")
    if not isinstance(raw_scenes, list):
        return 400, {"errors": ["scenes 必须是数组"]}

    errors: list[str] = []
    ids = [str(raw.get("id")) for raw in raw_scenes]
    if len(set(ids)) != len(ids):
        errors.append("场景 id 重复")

    expanded: list[dict] = []
    for raw in raw_scenes:
        try:
            expanded.append(catalog.expand_scene(raw))
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"{raw.get('id', '?')}: {exc}")
    if not errors:
        for sc in expanded:
            errors.extend(catalog.validate_scene(sc))
        if len(expanded) > catalog.MAX_SCENES:
            errors.append(f"场景数 {len(expanded)} 超过上限 {catalog.MAX_SCENES}")
    if errors:
        return 400, {"errors": errors}

    # 重复资产检测：(盒, 块) 多重集相同即冲突，需 force 确认后才落盘。
    if not body.get("force"):
        seen: dict[tuple, str] = {}
        conflicts: list[dict] = []
        for raw in raw_scenes:
            key = (tuple(sorted(raw["boxes"])), tuple(sorted(raw["blocks"])))
            if key in seen:
                conflicts.append({"id": raw["id"], "matches": seen[key]})
            else:
                seen[key] = raw["id"]
        if conflicts:
            return 409, {"conflicts": conflicts}

    catalog.save_scenes(expanded, CATALOG_PATH)
    return 200, scenes_payload()


class Handler(BaseHTTPRequestHandler):
    server_version = "desk01-editor/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        ctype = CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/api/scenes":
            self._send_json(200, scenes_payload())
            return
        rel = (
            "index.html" if self.path in ("/", "/index.html") else self.path.lstrip("/")
        )
        target = (WEB_DIR / rel).resolve()
        if not target.is_relative_to(WEB_DIR.resolve()):  # 防目录穿越
            self.send_error(403)
            return
        self._send_file(target)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"errors": [f"请求体不是合法 JSON: {exc}"]})
            return
        if self.path == "/api/classify":
            status, payload = classify(body)
        elif self.path == "/api/classify_all":
            status, payload = classify_all(body)
        elif self.path == "/api/enumerate":
            status, payload = enumerate(body)
        elif self.path == "/api/export":
            status, payload = export(body)
        elif self.path == "/api/layout/sample":
            status, payload = sample_layout(body)
        elif self.path == "/api/layout/prepare":
            status, payload = prepare_layout(body)
        elif self.path == "/api/scenes":
            status, payload = save(body)
        else:
            self.send_error(404)
            return
        self._send_json(status, payload)

    # def log_message(self, fmt: str, *args) -> None:  # 精简日志
    #     print(f"[server] {self.address_string()} {fmt % args}")

    def log_request(
        self,
        code: int | str = "-",
        size: int | str = "-",
    ) -> None:
        """只记录 HTTP 4xx 和 5xx 响应。"""
        try:
            status_code = int(code)
        except (TypeError, ValueError):
            return

        if status_code >= 400:
            print(
                f"[server] {self.address_string()} "
                f'"{self.requestline}" {status_code} {size}',
                file=sys.stderr,
            )

    def log_error(self, fmt: str, *args: object) -> None:
        """记录 send_error() 产生的错误说明。"""
        print(
            f"[server:error] {self.address_string()} {fmt % args}",
            file=sys.stderr,
        )


def serve(*, port: int = 8000, catalog_path: Path | None = None) -> None:
    global CATALOG_PATH
    if catalog_path is not None:
        CATALOG_PATH = catalog_path
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"DESK01 场景编辑器: http://127.0.0.1:{port}/  (Ctrl+C 退出)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


__all__ = [
    "Handler",
    "classify",
    "classify_all",
    "enumerate",
    "export",
    "prepare_layout",
    "sample_layout",
    "save",
    "scenes_payload",
    "serve",
]
