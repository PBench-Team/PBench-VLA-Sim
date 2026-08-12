"""Paper-friendly Markdown reports for evaluation summaries."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from so101_sim_robot.evaluation.results import SUMMARY_SCHEMA
from so101_sim_robot.evaluation.storage import write_text_atomic


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(_cell(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_cell(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def _code(value: Any) -> str:
    text = str(value).replace("`", "ˋ")
    return f"`{text}`"


def _percent(value: Any) -> str:
    return "—" if value is None else f"{100.0 * float(value):.1f}"


def _compact_metric(metric: dict[str, Any] | None) -> str:
    if not metric or metric.get("trials", 0) == 0:
        return "—"
    return (
        f"{_percent(metric['success_rate'])} "
        f"({metric['successes']}/{metric['trials']})"
    )


def _metric_row(scope: str, split: str, metric: dict[str, Any]) -> list[Any]:
    interval = metric.get("wilson_95")
    interval_text = (
        "—"
        if interval is None
        else f"{_percent(interval[0])}–{_percent(interval[1])}"
    )
    return [
        scope,
        split,
        f"{metric['successes']}/{metric['trials']}",
        _percent(metric.get("success_rate")),
        interval_text,
    ]


def _paper_metric_row(label: str, metric: dict[str, Any]) -> list[Any]:
    detailed = _metric_row(label, "总体", metric)
    return [detailed[0], detailed[2], detailed[3], detailed[4]]


def _success_metrics(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = summary.get("success_metrics")
    if isinstance(metrics, dict) and metrics:
        return metrics
    return {
        "primary": {
            "label": "任务成功",
            "overall": summary["overall"],
            "by_dataset": summary.get("by_dataset", {}),
            "by_split": summary.get("by_split", {}),
            "by_dataset_split": summary.get("by_dataset_split", {}),
        }
    }


def _metric_details(summary: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for success_metric in _success_metrics(summary).values():
        label = success_metric["label"]
        rows.append(
            [label, *_metric_row("全部数据集", "总体", success_metric["overall"])]
        )
        rows.extend(
            [label, *_metric_row("全部数据集", split, metric)]
            for split, metric in success_metric.get("by_split", {}).items()
            if metric.get("trials", 0) > 0
        )
        rows.extend(
            [label, *_metric_row(dataset, "总体", metric)]
            for dataset, metric in success_metric.get("by_dataset", {}).items()
            if metric.get("trials", 0) > 0
        )
        rows.extend(
            [label, *_metric_row(dataset, split, metric)]
            for dataset, split_metrics in success_metric.get(
                "by_dataset_split", {}
            ).items()
            for split, metric in split_metrics.items()
            if metric.get("trials", 0) > 0
        )
    return rows


def _result_grid(summary: dict[str, Any]) -> str:
    success_metrics = _success_metrics(summary)
    splits = list(
        dict.fromkeys(
            split
            for metric in success_metrics.values()
            for split in metric.get("by_split", {})
        )
    )
    headers = [
        "指标",
        "数据集",
        *(split.replace("_", "-") for split in splits),
        "总体",
    ]
    rows: list[list[Any]] = []
    for success_metric in success_metrics.values():
        rows.append(
            [
                success_metric["label"],
                "全部数据集",
                *(
                    _compact_metric(success_metric["by_split"].get(split))
                    for split in splits
                ),
                _compact_metric(success_metric["overall"]),
            ]
        )
        for dataset, overall in success_metric.get("by_dataset", {}).items():
            split_metrics = success_metric.get("by_dataset_split", {}).get(
                dataset, {}
            )
            rows.append(
                [
                    success_metric["label"],
                    dataset,
                    *(_compact_metric(split_metrics.get(split)) for split in splits),
                    _compact_metric(overall),
                ]
            )
    return _table(headers, rows)


def _task_metrics(summary: dict[str, Any]) -> list[str]:
    metrics = summary.get("task_metrics", {})
    sections: list[str] = []
    by_scene = metrics.get("by_scene")
    if isinstance(by_scene, dict):
        sections.extend(
            [
                "### 按场景表现",
                "",
                _table(
                    ["场景", "成功/总数", "成功率 (%)", "Wilson 95% CI (%)"],
                    [
                        _paper_metric_row(scene, metric)
                        for scene, metric in by_scene.items()
                    ],
                ),
            ]
        )

    if "placement_success" in metrics and "task_success" in metrics:
        group_labels = {
            "by_split": "数据划分",
            "by_side": "行棋方",
            "by_bucket": "状态桶",
            "by_tactic": "策略类型",
            "by_occupied_count": "已占格数",
        }
        breakdown_rows = []
        for key, label in group_labels.items():
            for value, pair in metrics.get(key, {}).items():
                breakdown_rows.append(
                    [
                        label,
                        value,
                        _compact_metric(pair.get("placement_success")),
                        _compact_metric(pair.get("task_success")),
                    ]
                )
        if breakdown_rows:
            sections.extend(
                [
                    "",
                    "### 分组表现",
                    "",
                    _table(
                        ["分组", "取值", "放置成功率 (%)", "任务成功率 (%)"],
                        breakdown_rows,
                    ),
                ]
            )

    confusion = metrics.get("target_actual_confusion")
    if isinstance(confusion, dict):
        order = confusion["cell_order"]
        sections.extend(
            [
                "",
                "### 目标格–实际落子格混淆矩阵",
                "",
                _table(
                    ["目标格 \\ 实际格", *order],
                    [
                        [target, *row]
                        for target, row in zip(
                            order, confusion["matrix"], strict=True
                        )
                    ],
                ),
            ]
        )
        invalid = confusion.get("invalid_actual_by_failure", {})
        if invalid:
            sections.extend(
                [
                    "",
                    _table(
                        ["无有效落子原因", "次数"],
                        invalid.items(),
                    ),
                ]
            )
    return sections


def _timing_table(summary: dict[str, Any]) -> str | None:
    labels = {
        "round_trip": "端到端往返",
        "model_inference": "模型推理",
        "broker_queue": "Broker 排队",
        "broker_worker_round_trip": "Broker–Worker 往返",
        "broker_batch_wait": "批处理等待",
        "broker_batch_arrival_span": "批请求到达跨度",
    }
    rows = []
    for key, metric in summary.get("timing", {}).items():
        if metric.get("count", 0) == 0:
            continue
        rows.append(
            [
                labels.get(key, key),
                metric["count"],
                f"{metric['mean_ms']:.2f}",
                f"{metric['p50_ms']:.2f}",
                f"{metric['p95_ms']:.2f}",
                f"{metric['max_ms']:.2f}",
            ]
        )
    if not rows:
        return None
    return _table(
        ["环节", "样本数", "Mean (ms)", "P50 (ms)", "P95 (ms)", "Max (ms)"],
        rows,
    )


def _render_control_summary(summary: dict[str, Any]) -> str:
    metadata = [
        ["任务", _code(summary["task"])],
        ["评测来源", _code(summary["source_id"])],
        ["Provider", _code(summary["provider_id"])],
        ["Checkpoint", _code(summary["checkpoint"])],
        ["控制参数 ID", _code(summary["control_id"])],
        ["生成时间（UTC）", summary["generated_at"]],
    ]
    control_rows = [
        [key, value] for key, value in summary.get("control_profile", {}).items()
    ]
    lines = [
        "# 仿真闭环评测结果",
        "",
        "## 运行信息",
        "",
        _table(["项目", "值"], metadata),
        "",
        "## 主要结果",
        "",
        _result_grid(summary),
        "",
        "> 表中单元格为成功率百分比（成功次数/评测次数）。",
        "",
        "## 置信区间",
        "",
        _table(
            [
                "指标",
                "数据集",
                "划分",
                "成功/总数",
                "成功率 (%)",
                "Wilson 95% CI (%)",
            ],
            _metric_details(summary),
        ),
    ]
    task_sections = _task_metrics(summary)
    if task_sections:
        lines.extend(["", "## 任务专属指标", "", *task_sections])
    timing = _timing_table(summary)
    if timing is not None:
        lines.extend(["", "## 推理耗时", "", timing])
    if control_rows:
        lines.extend(
            ["", "## 控制参数", "", _table(["参数", "值"], control_rows)]
        )
    lines.extend(
        [
            "",
            "## 安全统计",
            "",
            _table(
                ["指标", "值"],
                [["动作裁剪步数", summary.get("clipped_action_steps", 0)]],
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _render_sweep_summary(summary: dict[str, Any]) -> str:
    controls = summary.get("controls", [])
    complete_summaries = [
        item for item in controls if isinstance(item.get("summary"), dict)
    ]
    splits = list(
        dict.fromkeys(
            split
            for item in complete_summaries
            for metric in _success_metrics(item["summary"]).values()
            for split in metric.get("by_split", {})
        )
    )
    result_rows = []
    for item in complete_summaries:
        control_summary = item["summary"]
        profile = item["control_profile"]
        for success_metric in _success_metrics(control_summary).values():
            datasets = [("全部数据集", success_metric["overall"])]
            datasets.extend(success_metric.get("by_dataset", {}).items())
            for dataset, overall in datasets:
                split_metrics = (
                    success_metric.get("by_split", {})
                    if dataset == "全部数据集"
                    else success_metric.get("by_dataset_split", {}).get(dataset, {})
                )
                result_rows.append(
                    [
                        item["control_id"],
                        profile.get("execute_horizon", "—"),
                        profile.get("action_ema_alpha", "—"),
                        success_metric["label"],
                        dataset,
                        *(
                            _compact_metric(split_metrics.get(split))
                            for split in splits
                        ),
                        _compact_metric(overall),
                    ]
                )

    lines = [
        "# 仿真闭环评测结果",
        "",
        "## 运行信息",
        "",
        _table(
            ["项目", "值"],
            [
                ["任务", _code(summary["task"])],
                ["评测来源", _code(summary["source_id"])],
                ["Provider", _code(summary["provider_id"])],
                ["Checkpoint", _code(summary["checkpoint"])],
                ["评测是否完整", "是" if summary.get("complete") else "否"],
                ["生成时间（UTC）", summary["generated_at"]],
            ],
        ),
        "",
        "## 运行进度",
        "",
        _table(
            ["控制参数 ID", "状态", "已完成/计划"],
            [
                [
                    item["control_id"],
                    "完成" if item["status"] == "complete" else "未完成",
                    f"{item['completed_episodes']}/{item['planned_episodes']}",
                ]
                for item in controls
            ],
        ),
    ]
    if result_rows:
        lines.extend(
            [
                "",
                "## 主要结果",
                "",
                _table(
                    [
                        "控制参数 ID",
                        "Execute horizon",
                        "EMA α",
                        "指标",
                        "数据集",
                        *(split.replace("_", "-") for split in splits),
                        "总体",
                    ],
                    result_rows,
                ),
                "",
                (
                    "> 表中结果为成功率百分比（成功次数/评测次数）；各控制参数的 "
                    "Wilson 95% 置信区间和任务专属指标见 "
                    "`controls/<控制参数 ID>/summary.md`。"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def render_summary_markdown(summary: dict[str, Any]) -> str:
    if summary.get("schema") == SUMMARY_SCHEMA:
        return _render_control_summary(summary)
    if summary.get("schema") == "so101-sim-sweep-summary-v2":
        return _render_sweep_summary(summary)
    raise ValueError(f"unsupported summary schema: {summary.get('schema')!r}")


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    write_text_atomic(path, render_summary_markdown(summary))


__all__ = ["render_summary_markdown", "write_summary_markdown"]
