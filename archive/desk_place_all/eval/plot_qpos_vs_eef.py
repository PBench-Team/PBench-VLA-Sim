"""Plot per-episode error traces produced by replay_qpos_vs_eef.py.

Run with an ephemeral matplotlib:
    uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco --with matplotlib \
        python tasks/desk_place_all/eval/plot_qpos_vs_eef.py <results_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

JOINT_NAMES = ("pan", "lift", "elbow", "wrist_flex", "wrist_roll")


def plot_episode(traces_path: Path, plots_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(traces_path)
    frames = np.arange(len(data["cmd_tcp_pos_err"]))
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True)

    ax = axes[0]
    ax.plot(frames, data["cmd_tcp_pos_err"] * 1000, label="指令级 TCP 位置误差", lw=1)
    ax.plot(frames, data["ik_resid"] * 1000, label="IK 残差 (vs eef 目标)", lw=1, alpha=0.7)
    failed = np.flatnonzero(data["ik_failed"])
    if len(failed):
        ax.scatter(failed, data["ik_resid"][failed] * 1000, color="red", s=12, label="IK 失败帧")
    ax.axhline(3.0, color="gray", ls="--", lw=0.8, label="3mm 门禁")
    ax.set_ylabel("mm")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(traces_path.stem)

    ax = axes[1]
    for channel, name in enumerate(JOINT_NAMES):
        ax.plot(frames, data["cmd_joint_abs_err"][:, channel], label=name, lw=1)
    ax.axhline(0.05, color="gray", ls="--", lw=0.8, label="0.05 rad 门禁")
    ax.set_ylabel("指令级关节误差 rad")
    ax.legend(loc="upper right", fontsize=8, ncols=3)

    ax = axes[2]
    ax.plot(frames, data["exec_tcp_div"] * 1000, color="tab:red", lw=1)
    ax.set_ylabel("执行级 TCP 分歧 mm")

    ax = axes[3]
    for route, style in (("joint", "-"), ("eef", "--")):
        timeline = data[f"placed_timeline_{route}"]
        ax.step(timeline[:, 0], timeline[:, 1], style, where="post", label=route)
    ax.set_ylabel("已放置物块数")
    ax.set_xlabel("帧 (25 FPS)")
    ax.set_yticks([0, 1, 2, 3])
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out = plots_dir / f"{traces_path.stem}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    plots_dir = args.results_dir / "plots"
    for traces_path in sorted((args.results_dir / "traces").glob("episode_*.npz")):
        out = plot_episode(traces_path, plots_dir)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
