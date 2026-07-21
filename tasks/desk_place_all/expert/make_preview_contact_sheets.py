"""Build review sheets that expose all three camera views in every preview video."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from imageio_ffmpeg import count_frames_and_secs
from PIL import Image, ImageDraw


def _sample_video(path: Path, samples: int, width: int) -> list[tuple[int, Image.Image]]:
    frame_count, _ = count_frames_and_secs(str(path))
    indices = np.linspace(0, int(frame_count) - 1, samples, dtype=int)
    reader = imageio.get_reader(path)
    output = []
    try:
        for index in indices:
            image = Image.fromarray(reader.get_data(int(index))).convert("RGB")
            height = round(image.height * width / image.width)
            output.append((int(index), image.resize((width, height), Image.Resampling.LANCZOS)))
    finally:
        reader.close()
    return output


def build_sheets(
    dataset: Path,
    *,
    episodes: list[int] | None = None,
    episodes_per_sheet: int = 5,
    samples: int = 4,
    thumbnail_width: int = 320,
) -> dict:
    """Create labeled PNG sheets and return their sampling manifest."""
    info = json.loads((dataset / "meta" / "info.json").read_text())
    total_episodes = int(info["total_episodes"])
    selected_episodes = list(range(total_episodes)) if episodes is None else episodes
    if len(set(selected_episodes)) != len(selected_episodes):
        raise ValueError("episode indices must be unique")
    if any(index < 0 or index >= total_episodes for index in selected_episodes):
        raise ValueError(f"episode indices must be in [0, {total_episodes})")
    output_dir = dataset / "meta" / "preview_contact_sheets"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty")
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_samples = []
    for episode in selected_episodes:
        path = dataset / "videos" / "chunk-000" / "preview" / f"episode_{episode:06d}.mp4"
        if not path.exists():
            raise FileNotFoundError(path)
        frames = _sample_video(path, samples, thumbnail_width)
        episode_samples.append((episode, frames))

    label_height = 24
    sheets = []
    for page_index in range(math.ceil(len(selected_episodes) / episodes_per_sheet)):
        page_rows = episode_samples[
            page_index * episodes_per_sheet : (page_index + 1) * episodes_per_sheet
        ]
        cell_height = page_rows[0][1][0][1].height + label_height
        sheet = Image.new(
            "RGB",
            (thumbnail_width * samples, cell_height * len(page_rows)),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for row, (episode, frames) in enumerate(page_rows):
            for column, (frame_index, frame) in enumerate(frames):
                x = column * thumbnail_width
                y = row * cell_height
                draw.text(
                    (x + 4, y + 4),
                    f"episode {episode:02d} / frame {frame_index}",
                    fill="black",
                )
                sheet.paste(frame, (x, y + label_height))
        filename = f"page_{page_index + 1:02d}.png"
        sheet.save(output_dir / filename)
        sheets.append(filename)

    manifest = {
        "episodes": total_episodes,
        "selected_episodes": selected_episodes,
        "reviewed_episodes": len(selected_episodes),
        "samples_per_episode": samples,
        "episodes_per_sheet": episodes_per_sheet,
        "sheets": sheets,
        "note": "每个缩略图均来自按 wrist、left_rear、right_rear 排列的三视角 preview。",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def main() -> None:
    """Parse CLI arguments and generate contact sheets once."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--episodes-per-sheet", type=int, default=5)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--thumbnail-width", type=int, default=320)
    args = parser.parse_args()
    if min(args.episodes_per_sheet, args.samples, args.thumbnail_width) <= 0:
        parser.error("all numeric arguments must be positive")
    print(
        json.dumps(
            build_sheets(
                args.dataset,
                episodes=args.episodes,
                episodes_per_sheet=args.episodes_per_sheet,
                samples=args.samples,
                thumbnail_width=args.thumbnail_width,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
