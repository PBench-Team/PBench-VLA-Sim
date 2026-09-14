"""Update the ROADMAP 50+50 State replay column from replay summaries."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DATASETS = ("desk01", "microwave", "tic_tac_toe", "toaster")


def _result_text(summary_path: Path, returncode_path: Path) -> tuple[str, int, int] | None:
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        successes = int(summary["successes"])
        episodes = int(summary["episodes"])
        rate = successes / episodes
        percent = "100%" if successes == episodes else f"{rate:.2%}"
        return f"{successes}/{episodes}，{percent}", successes, episodes
    if returncode_path.is_file():
        returncode = returncode_path.read_text(encoding="utf-8").strip()
        return f"回放失败（rc={returncode}）", 0, 0
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--roadmap", type=Path, required=True)
    args = parser.parse_args()

    results: dict[str, tuple[str, int, int]] = {}
    for dataset in DATASETS:
        result = _result_text(
            args.dataset_root
            / dataset
            / "meta"
            / "replay_pos_state"
            / "summary.json",
            args.run_root / f"{dataset}.returncode",
        )
        if result is not None:
            results[dataset] = result

    text = args.roadmap.read_text(encoding="utf-8")
    header = "| 数据集（50+50） | Action 回放 | State 回放 | 相对 50+25 Action |"
    start = text.index(header)
    end = text.find("\n\n", start)
    table = text[start:] if end == -1 else text[start:end]

    for dataset, (state_text, _, _) in results.items():
        pattern = rf"(?m)^\| {re.escape(dataset)} \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$"
        table, count = re.subn(
            pattern,
            lambda match: (
                f"| {dataset} | {match.group(1).strip()} | {state_text} | "
                f"{match.group(3).strip()} |"
            ),
            table,
        )
        if count != 1:
            raise ValueError(f"could not uniquely update ROADMAP row for {dataset}")

    completed = [results[name] for name in DATASETS if name in results and results[name][2]]
    if completed:
        successes = sum(item[1] for item in completed)
        episodes = sum(item[2] for item in completed)
        percent = "100%" if successes == episodes else f"{successes / episodes:.2%}"
        total_state = f"**{successes}/{episodes}，{percent}**"
        total_pattern = (
            r"(?m)^\| \*\*总计（已完成项）\*\* \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$"
        )
        table, count = re.subn(
            total_pattern,
            lambda match: (
                f"| **总计（已完成项）** | {match.group(1).strip()} | "
                f"{total_state} | {match.group(3).strip()} |"
            ),
            table,
        )
        if count != 1:
            raise ValueError("could not uniquely update ROADMAP 50+50 total row")

    updated = text[:start] + table + ("" if end == -1 else text[end:])
    args.roadmap.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
