"""探针自检：确认 adaptive_carry_roll 开关真的改变了搬运途中的手腕 roll。

第二轮扫描中 W_single_radial 与 W_single_radial_carry 结果逐位相同，怀疑开关是 no-op。
本脚本记录 ``move_grasp_center`` 实际收到的 roll（即真正进入 IK 的值），比较开 / 关两种情况。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np  # noqa: E402

from tasks.desk_place_all.expert.expert import (  # noqa: E402
    MotionOnlyRecorder,
    prepare_initial_state,
    sample_initial_qpos,
    sample_motion,
    sample_targets,
)
from tasks.desk_place_all.feasibility.probe_diversity import (  # noqa: E402
    CONFIGS,
    TunedProbe,
    sample_diverse_scene,
)
from tasks.desk_place_all.scene import make_env  # noqa: E402


def collect_rolls(seed: int, adaptive: bool) -> list[float]:
    """跑一次单物块 rollout，返回搬运阶段真正送进 IK 的 roll 序列。"""
    cfg = CONFIGS["W_single_radial"]
    scene = sample_diverse_scene(seed, cfg)
    if scene is None:
        return []

    env = make_env(scene_spec=scene)
    rng = np.random.default_rng(seed + 1_000_003)
    carry_rolls: list[float] = []

    class Traced(TunedProbe):
        """只在 _move_body_center 触发的那些 move_grasp_center 上记录 roll。"""

        tracing = False

        def _move_body_center(self, body_id, target, roll, frames):
            self.tracing = True
            try:
                return super()._move_body_center(body_id, target, roll, frames)
            finally:
                self.tracing = False

        def move_grasp_center(self, target, roll, grip_pct, frames):
            if self.tracing:
                carry_rolls.append(float(roll))
            return super().move_grasp_center(target, roll, grip_pct, frames)

    try:
        for _ in range(20):
            if prepare_initial_state(env, sample_initial_qpos(rng)) is None:
                break
        targets = sample_targets(rng, scene)
        motions = {b.name: sample_motion(rng, b.shape) for b in env.blocks}
        probe = Traced(env, recorder=MotionOnlyRecorder())
        probe.radial_axis = True
        probe.adaptive_carry_roll = adaptive
        block = env.blocks[0]
        probe.place(block.name, block.shape, targets[block.shape], motions[block.name])
        return carry_rolls
    finally:
        env.close()


def main() -> None:
    """Compare the carry-phase rolls with the adaptive flag off and on."""
    for seed in (700003, 700007, 700011):
        off = collect_rolls(seed, adaptive=False)
        on = collect_rolls(seed, adaptive=True)
        identical = (
            len(off) == len(on) and bool(off) and bool(np.allclose(off, on))
        )
        print(f"seed={seed} n_off={len(off)} n_on={len(on)} identical={identical}")
        print(f"  off={np.round(off, 4)}")
        print(f"  on ={np.round(on, 4)}")
        if off and len(off) == len(on):
            print(f"  max|delta|={np.max(np.abs(np.array(on) - np.array(off))):.4f} rad")


if __name__ == "__main__":
    main()
