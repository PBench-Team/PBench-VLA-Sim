"""``python -m sim_collect_studio`` 的命令行。

默认子命令 ``serve`` 起采集台；``export`` 在不开界面的情况下把 library 导成数据集；
``list`` 打印当前库存。
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

from sim_collect_studio.registry import FAMILIES

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8601


def _add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--host",
        default=os.environ.get("SO101_STUDIO_HOST", DEFAULT_HOST),
        help="监听地址；设为 0.0.0.0 会把控制接口暴露给整个局域网，且没有任何认证",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SO101_STUDIO_PORT", DEFAULT_PORT)),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sim_collect_studio")
    # serve 是默认子命令，所以 --host / --port 在顶层也要认，
    # 否则 `python -m sim_collect_studio --port 8601` 会被当成未知子命令。
    _add_serve_arguments(parser)
    subparsers = parser.add_subparsers(dest="command")

    _add_serve_arguments(subparsers.add_parser("serve", help="启动采集台（默认）"))

    export = subparsers.add_parser("export", help="把 episode 库导出成 LeRobot v2.1 数据集")
    export.add_argument("--family", choices=FAMILIES, required=True)
    export.add_argument(
        "--name",
        required=True,
        help="数据集目录后缀，落到 artifacts/datasets/sim/<family>/YYYYMMDDHHmm_<name>/",
    )
    export.add_argument("--task", action="append", dest="task_ids")
    export.add_argument("--episode", action="append", dest="episode_ids")
    export.add_argument("--overwrite", action="store_true")

    listing = subparsers.add_parser("list", help="列出 episode 库")
    listing.add_argument("--family", choices=FAMILIES, required=True)
    listing.add_argument("--include-trash", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    command = args.command or "serve"

    if command == "export":
        from sim_collect_studio.exporter import export

        manifest = export(
            family=args.family,
            name=args.name,
            episode_ids=args.episode_ids,
            task_ids=args.task_ids,
            overwrite=args.overwrite,
            progress=lambda done, total, episode_id: print(
                f"[{done + 1}/{total}] {episode_id}", flush=True
            ),
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if command == "list":
        from sim_collect_studio import library

        rows = library.list_episodes(args.family, include_trash=args.include_trash)
        for row in rows:
            print(
                f"{row['episode_id']}  {row['task_id']:<20} "
                f"{row['frames']:>5} 帧  {row['status']}  {row['created_at']}"
            )
        print(f"共 {len(rows)} 条")
        return

    import uvicorn

    host, port = args.host, args.port
    if host == "0.0.0.0":  # noqa: S104 - 用户显式要求时才走到这里
        print("警告：监听 0.0.0.0，采集台没有任何认证，只在可信网络下使用。")
    print(f"SO101 仿真采集台：http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}")
    uvicorn.run("sim_collect_studio.server:app", host=host, port=port, log_level="warning")


__all__ = ["main"]
