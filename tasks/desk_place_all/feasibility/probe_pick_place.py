"""S2 physical pick-and-place probe for T1."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

if platform.system() == "Darwin" and os.environ.get("MUJOCO_GL") == "egl":
    del os.environ["MUJOCO_GL"]

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tasks.common.desk_pick_place_probe import DeskPickPlaceProbe
from tasks.desk_place_all.scene import make_env, target_centers

VIDEOS = HERE / "videos"


def run(box_kind: str, shape: str, name: str) -> bool:
    shapes = ("l_block", "cuboid", "cube") if shape == "all" else (shape,)
    env = make_env(box_kind=box_kind, shapes=shapes)
    probe = DeskPickPlaceProbe(env, VIDEOS / name)
    probe.initialize()
    targets = target_centers(box_kind, shapes)
    motion_ok = True
    for index, block in enumerate(env.blocks):
        if index:
            probe.prepare_for_next()
        result = probe.place(block.name, block.shape, targets[block.shape])
        motion_ok &= result["placed"]
        if not result["placed"]:
            break
    videos = probe.close()
    info = env.get_info()
    probe_success = bool(motion_ok and info["success"])
    result = {
        "task": "desk_place_all",
        "box_kind": box_kind,
        "shapes": list(shapes),
        "motion": probe.results,
        "probe_success": probe_success,
        **info,
        "videos": videos,
    }
    (VIDEOS / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("T1 S2 feasibility:", "PASS" if probe_success else "FAIL")
    return probe_success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--box", choices=("large", "medium", "small"), default="medium")
    parser.add_argument(
        "--shape", choices=("cube", "cuboid", "l_block", "all"), default="cube"
    )
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    if args.box == "small" and args.shape == "all":
        parser.error("the small-box stratum supports one block only")
    VIDEOS.mkdir(exist_ok=True)
    name = args.name or (
        f"{args.box}_{args.shape}_{datetime.datetime.now():%m%d_%H%M%S}"
    )
    raise SystemExit(0 if run(args.box, args.shape, name) else 1)


if __name__ == "__main__":
    main()
