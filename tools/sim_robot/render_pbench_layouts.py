"""Render PBench explicit layouts for visual acceptance."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from so101_sim_robot.pbench.layouts import selected_trials, validate_layouts
from so101_sim_robot.pbench.rules import ROUNDS, TASK_IDS
from so101_sim_robot.pbench.scenes import make_scene
from tasks.common.scene_base import THIRD_PERSON_CAMERA_NAMES, make_renderer

SOURCE_TASK = {
    "1-1": "tic_tac_toe",
    "1-2": "desk01_v2",
    "1-3": "desk01_v2",
    "2-1": "toaster",
    "2-2": "toaster",
    "2-3": "toaster",
    "3-1": "microwave",
    "3-2": "microwave",
    "3-3": "microwave",
}
WIDTH = 640
HEIGHT = 480
SETTLE_STEPS = 50
VIEW_ORDER = ("topdown", "left_rear", "right_rear")


def _option() -> mujoco.MjvOption:
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    return option


def _topdown_camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.0, 0.225, 0.0)
    camera.azimuth = 90.0
    camera.elevation = -90.0
    camera.distance = 0.72
    return camera


def _caption(image: np.ndarray, text: str) -> np.ndarray:
    canvas = Image.fromarray(image)
    bar_height = 36
    out = Image.new("RGB", (canvas.width, canvas.height + bar_height), (24, 24, 24))
    out.paste(canvas, (0, bar_height))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    draw.text((12, 10), text, fill=(240, 240, 240), font=font)
    return np.asarray(out)


def render_trial(task_id: str, layout: dict) -> dict[str, np.ndarray]:
    scene = make_scene(task_id, layout)
    try:
        mujoco.mj_forward(scene.model, scene.data)
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(scene.model, scene.data)
        renderer = make_renderer(scene.model, height=HEIGHT, width=WIDTH)
        option = _option()
        frames: dict[str, np.ndarray] = {}
        renderer.update_scene(scene.data, camera=_topdown_camera(), scene_option=option)
        frames["topdown"] = renderer.render().copy()
        for side, name in THIRD_PERSON_CAMERA_NAMES.items():
            renderer.update_scene(scene.data, camera=name, scene_option=option)
            frames[f"{side}_rear"] = renderer.render().copy()
        renderer.close()
        return {view: frames[view] for view in VIEW_ORDER}
    finally:
        scene.close()


def _hstack(images: list[np.ndarray], gap: int = 8, bg: int = 245) -> np.ndarray:
    height = max(image.shape[0] for image in images)
    width = sum(image.shape[1] for image in images) + gap * (len(images) - 1)
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    x = 0
    for image in images:
        canvas[: image.shape[0], x : x + image.shape[1]] = image
        x += image.shape[1] + gap
    return canvas


def _vstack(images: list[np.ndarray], gap: int = 10, bg: int = 245) -> np.ndarray:
    width = max(image.shape[1] for image in images)
    height = sum(image.shape[0] for image in images) + gap * (len(images) - 1)
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    y = 0
    for image in images:
        canvas[y : y + image.shape[0], : image.shape[1]] = image
        y += image.shape[0] + gap
    return canvas


def _default_output(task_id: str, stamp: str) -> Path:
    workspace = ROOT.parent
    return (
        workspace
        / "artifacts"
        / "tasks"
        / SOURCE_TASK[task_id]
        / f"{stamp}_pbench_{task_id}_layout"
    )


def _write_task_grid(
    task_id: str,
    round_ids: tuple[int, ...],
    layouts: dict,
    output: Path,
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for round_id in round_ids:
        layout = layouts["trials"][task_id][str(round_id)]
        frames = render_trial(task_id, layout)
        labeled = []
        for view, image in frames.items():
            title = f"{task_id} round{round_id} {view}"
            path = output / f"sim_{task_id}_r{round_id}_{view}.png"
            imageio.imwrite(path, image)
            print(path)
            labeled.append(_caption(image, title))
        rows.append(_hstack(labeled))
    grid_path = output / f"sim_{task_id}_layout_grid.png"
    imageio.imwrite(grid_path, _vstack(rows))
    print(grid_path)
    return grid_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout-file",
        type=Path,
        default=ROOT / "configs" / "so101-sim-robot" / "pbench_layouts.template.json",
    )
    parser.add_argument("--task-id", choices=TASK_IDS, action="append", dest="task_ids")
    parser.add_argument("--round", choices=ROUNDS, type=int, action="append", dest="rounds")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    selected = selected_trials(args.task_ids, args.rounds)
    raw = json.loads(args.layout_file.expanduser().resolve().read_text(encoding="utf-8"))
    layouts = validate_layouts(raw, selected)
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    shared = args.output_dir.expanduser().resolve() if args.output_dir else None
    if shared is not None:
        shared.mkdir(parents=True, exist_ok=True)
    task_rounds: dict[str, list[int]] = {}
    for task_id, round_id in selected:
        task_rounds.setdefault(task_id, []).append(round_id)
    for task_id, round_ids in task_rounds.items():
        output = shared or _default_output(task_id, stamp)
        _write_task_grid(task_id, tuple(round_ids), layouts, output)


if __name__ == "__main__":
    main()
