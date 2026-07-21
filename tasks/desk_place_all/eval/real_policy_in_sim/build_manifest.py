"""从真机任务表构造 18 个任务、100 条 held-out 仿真闭环清单。"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.desk_place_all.scene import SceneSpec, sample_scene  # noqa: E402


DATA_ROOT = Path(os.environ.get("DATA_ROOT_DIR", PROJECT_ROOT / "real_world/datasets"))
DEFAULT_TASKS = DATA_ROOT / "so101_dataset_v21/meta/tasks.jsonl"
DEFAULT_OUTPUT = HERE / "manifests/real_v21_tasks_100_seed300000.json"
DEFAULT_INITIAL_QPOS_RAD = [
    0.0,
    -1.5707963,
    1.5707963,
    0.6457718,
    0.0,
    -0.1102147,
]
COLORS = ("red", "yellow", "blue")
SHAPE_TEXT_TO_KEY = {
    "L-shaped block": "l_block",
    "rectangular block": "cuboid",
    "cube": "cube",
}
INSTRUCTION_RE = re.compile(
    r"^Place (?P<blocks>.+) into the (?P<box_kind>medium|large) "
    r"(?P<box_color>red|yellow|blue) box$"
)
BLOCK_RE = re.compile(
    r"^(?P<color>red|yellow|blue) "
    r"(?P<shape>L-shaped block|rectangular block|cube)$"
)


def parse_instruction(instruction: str) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    """解析真机数据中的固定英文 instruction。"""
    match = INSTRUCTION_RE.fullmatch(instruction)
    if match is None:
        raise ValueError(f"unsupported instruction: {instruction!r}")
    block_texts = (
        match.group("blocks")
        .replace(", and ", ", ")
        .replace(" and ", ", ")
        .split(", ")
    )
    shapes: list[str] = []
    colors: list[str] = []
    for text in block_texts:
        block = BLOCK_RE.fullmatch(text)
        if block is None:
            raise ValueError(f"unsupported block description: {text!r}")
        colors.append(block.group("color"))
        shapes.append(SHAPE_TEXT_TO_KEY[block.group("shape")])
    return (
        match.group("box_kind"),
        match.group("box_color"),
        tuple(shapes),
        tuple(colors),
    )


def scene_signature(scene: SceneSpec) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    return scene.box_kind, scene.box_color, scene.shapes, scene.block_colors


def load_tasks(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if [row["task_index"] for row in rows] != list(range(len(rows))):
        raise ValueError("tasks.jsonl task_index must be contiguous from zero")
    if len(rows) != 18:
        raise ValueError(f"expected 18 real tasks, found {len(rows)}")
    signatures = [parse_instruction(row["task"]) for row in rows]
    if len(set(signatures)) != len(signatures):
        raise ValueError("real task signatures must be unique")
    return rows


def build_manifest(tasks_path: Path, *, start_seed: int, episodes: int) -> dict:
    tasks = load_tasks(tasks_path)
    if episodes < len(tasks):
        raise ValueError(f"episodes must be at least {len(tasks)}")

    base, extra = divmod(episodes, len(tasks))
    quotas = {row["task_index"]: base + int(row["task_index"] < extra) for row in tasks}
    remaining = Counter(quotas)
    task_by_signature = {parse_instruction(row["task"]): row for row in tasks}
    selected: list[dict] = []
    seed = start_seed
    max_seeds_scanned = max(100_000, episodes * 2_000)

    while len(selected) < episodes and seed < start_seed + max_seeds_scanned:
        scene = sample_scene(seed)
        task = task_by_signature.get(scene_signature(scene))
        if task is not None and remaining[task["task_index"]] > 0:
            episode_index = len(selected)
            selected.append(
                {
                    "episode_index": episode_index,
                    "seed": seed,
                    "real_task_index": task["task_index"],
                    "instruction": task["task"],
                    "initial_qpos_rad": DEFAULT_INITIAL_QPOS_RAD,
                    "scene": scene.to_dict(),
                }
            )
            remaining[task["task_index"]] -= 1
        seed += 1

    if len(selected) != episodes:
        raise RuntimeError(
            f"only selected {len(selected)}/{episodes} episodes after "
            f"scanning {seed - start_seed} seeds; remaining={dict(remaining)}"
        )

    return {
        "schema": "so101_real2sim_eval_manifest_v1",
        "purpose": "held-out closed-loop evaluation of the real-v21 policy in MuJoCo",
        "source_tasks": str(tasks_path),
        "start_seed": start_seed,
        "seeds_scanned": seed - start_seed,
        "episodes": episodes,
        "task_quotas": {str(key): value for key, value in quotas.items()},
        "items": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=300000)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()

    payload = build_manifest(args.tasks, start_seed=args.seed, episodes=args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {payload['episodes']} episodes to {args.output}; "
        f"scanned {payload['seeds_scanned']} seeds"
    )


if __name__ == "__main__":
    main()
