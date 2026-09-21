"""Replay a recorded control step, including its original warmstart and inputs."""

import argparse
import json
from pathlib import Path

from so101_sim_robot.simulation.physics_trace import replay_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=int, default=0, help="Zero-based recorded step")
    args = parser.parse_args()
    result = replay_step(args.directory, args.index)
    print(json.dumps(result, indent=2))
    if not result["exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
