"""Render deterministic D1--D5 task-layout review sheets without collecting data."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tasks.desk01_v2.catalog import build_instruction, get_scene
from tasks.desk01_v2.environment import make_env
from tasks.desk01_v2.layout import instantiate_scene


@dataclass(frozen=True)
class PreviewRow:
    task_index: int
    layout_id: str
    applies_to_tasks: tuple[int, ...]


PREVIEW_ROWS = {
    "D1": (
        PreviewRow(0, "blue_left_red_right", (0,)),
        PreviewRow(1, "blue_right_red_left", (1,)),
    ),
    "D2": (PreviewRow(0, "medium_left_5cm", (0,)),),
    "D3": (PreviewRow(0, "medium_right_5cm", (0,)),),
    "D4": tuple(
        PreviewRow(task_index, layout_id, (task_index,))
        for task_index in range(3)
        for layout_id in ("red_left_yellow_right", "red_right_yellow_left")
    ),
    # D5 tasks share the same assets, so each box layout only needs one visual row.
    "D5": (
        PreviewRow(0, "box_middle_right", (0, 1)),
        PreviewRow(0, "box_middle_left", (0, 1)),
    ),
}

CAMERAS = ("overhead_left_camera", "overhead_right_camera")
THUMBNAIL_SIZE = (480, 360)
LABEL_WIDTH = 300
LABEL_HEIGHT = 64


def _label_panel(lines: list[str], height: int) -> Image.Image:
    panel = Image.new("RGB", (LABEL_WIDTH, height), color=(244, 246, 249))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    y = 12
    for line in lines:
        for wrapped in textwrap.wrap(line, width=42) or [""]:
            draw.text((12, y), wrapped, fill=(20, 24, 30), font=font)
            y += 16
    return panel


def _image_with_header(image: Image.Image, text: str) -> Image.Image:
    resized = image.resize(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    panel = Image.new(
        "RGB",
        (THUMBNAIL_SIZE[0], THUMBNAIL_SIZE[1] + LABEL_HEIGHT),
        color=(244, 246, 249),
    )
    panel.paste(resized, (0, LABEL_HEIGHT))
    draw = ImageDraw.Draw(panel)
    draw.text((10, 10), text, fill=(20, 24, 30), font=ImageFont.load_default())
    return panel


def render_layout_previews(
    output_dir: Path,
    *,
    seeds: tuple[int, ...] = (610000, 610001),
    settle_steps: int = 250,
) -> dict[str, Any]:
    """Render two overhead views for multiple random block poses per box layout."""
    import mujoco

    if not seeds:
        raise ValueError("at least one preview seed is required")
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema": "desk01_layout_preview_v1",
        "sampling_mode": "task_layout",
        "seeds": list(seeds),
        "visual_review_required": True,
        "scenes": {},
    }
    for scene_id, preview_rows in PREVIEW_ROWS.items():
        scene = get_scene(scene_id)
        rendered_rows: list[tuple[PreviewRow, list[Image.Image]]] = []
        scene_manifest: dict[str, Any] = {"rows": []}
        scene_dir = output_dir / scene_id
        scene_dir.mkdir()
        for row in preview_rows:
            panels: list[Image.Image] = []
            instances = []
            instruction = build_instruction(
                scene,
                scene["tasks"][row.task_index]["targets"],
            )
            for seed in seeds:
                instance = instantiate_scene(
                    scene,
                    seed,
                    task_index=row.task_index,
                    sampling_mode="task_layout",
                    layout_id=row.layout_id,
                )
                env = make_env(scene, instance=instance)
                try:
                    for _ in range(settle_steps):
                        mujoco.mj_step(env.model, env.data)
                    images = env.render_cameras()
                finally:
                    env.close()
                instance_dir = (
                    scene_dir / f"task{row.task_index}_{row.layout_id}_{seed}"
                )
                instance_dir.mkdir()
                image_paths = {}
                for camera_name, array in images.items():
                    path = instance_dir / f"{camera_name}.png"
                    image = Image.fromarray(np.asarray(array, dtype=np.uint8))
                    image.save(path)
                    image_paths[camera_name] = str(path.relative_to(output_dir))
                    if camera_name in CAMERAS:
                        panels.append(
                            _image_with_header(
                                image,
                                f"seed {seed} | {camera_name.removeprefix('overhead_')}",
                            )
                        )
                instances.append(
                    {
                        "seed": seed,
                        "instance": instance.to_dict(),
                        "images": image_paths,
                    }
                )
            rendered_rows.append((row, panels))
            scene_manifest["rows"].append(
                {
                    "task_index": row.task_index,
                    "applies_to_tasks": list(row.applies_to_tasks),
                    "layout_id": row.layout_id,
                    "instruction": instruction,
                    "instances": instances,
                }
            )

        row_height = THUMBNAIL_SIZE[1] + LABEL_HEIGHT
        sheet = Image.new(
            "RGB",
            (
                LABEL_WIDTH + len(seeds) * len(CAMERAS) * THUMBNAIL_SIZE[0],
                len(rendered_rows) * row_height,
            ),
            color=(228, 232, 238),
        )
        for row_index, (row, panels) in enumerate(rendered_rows):
            y = row_index * row_height
            label = _label_panel(
                [
                    f"{scene_id} task {row.task_index}",
                    row.layout_id,
                    f"applies to tasks {list(row.applies_to_tasks)}",
                ],
                row_height,
            )
            sheet.paste(label, (0, y))
            for panel_index, panel in enumerate(panels):
                sheet.paste(panel, (LABEL_WIDTH + panel_index * THUMBNAIL_SIZE[0], y))
        sheet_path = output_dir / f"{scene_id}_contact_sheet.png"
        sheet.save(sheet_path)
        scene_manifest["contact_sheet"] = str(sheet_path.relative_to(output_dir))
        manifest["scenes"][scene_id] = scene_manifest

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


__all__ = ["PREVIEW_ROWS", "PreviewRow", "render_layout_previews"]
