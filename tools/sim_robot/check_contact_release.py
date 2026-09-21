"""Compare local wall release and the legacy DESK wall contact model.

This reconstructs qpos only: legacy results did not save velocities, controls or
warmstart. It is a withdrawal experiment, not a reproduction of policy scores.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from so101_sim_robot.pbench.scenes import _set_free_body_pose, make_scene
from so101_sim_robot.pbench.scoring import auto_home
from so101_sim_robot.simulation.control import advance_physics
from so101_sim_robot.simulation.physics_trace import PhysicsTrace
from tasks.common.scene_base import ROBOT_INITIAL_QPOS_RAD


def check(case: dict, output_dir: Path, local_wall_pair: bool) -> dict:
    if case["task_id"] not in {"1-2", "1-3"}:
        raise ValueError("Terminal-pose reconstruction supports DESK tasks 1-2/1-3 only")
    scene = make_scene(case["task_id"], case["initial_layout"])
    trace = None
    try:
        model, data = scene.model, scene.data
        if not local_wall_pair:
            model.pair_dim[:] = 6
        final = case["final_state"]
        data.qpos[scene.arm.qadr] = final["robot_qpos_rad"]
        for logical, pose in final["bodies"].items():
            _set_free_body_pose(scene.env, scene.logical_bodies[logical], pose)
        data.qvel[:] = 0
        data.ctrl[scene.arm.aids] = scene.arm.qpos()
        mujoco.mj_forward(model, data)
        label = "local_wall_pair" if local_wall_pair else "legacy_wall_condim6"
        trace = PhysicsTrace(model, scene.arm, output_dir / label)
        frame = 0
        max_depth = 0.0

        def step(steps):
            nonlocal frame, max_depth
            frame += 1
            trace.begin(
                data, frame=frame, prompt="withdrawal", phase="auto_home", steps=steps
            )
            advance_physics(model, data, steps)
            trace.end(data)
            max_depth = max(
                max_depth, max((max(0.0, -c.dist) for c in data.contact), default=0.0)
            )

        result = auto_home(
            scene, ROBOT_INITIAL_QPOS_RAD, np.full(6, 0.04), control_hz=50, step=step
        )
        result.update(
            local_wall_pair=local_wall_pair,
            noslip_iterations=int(model.opt.noslip_iterations),
            final_home_error_rad=np.abs(
                scene.arm.qpos() - ROBOT_INITIAL_QPOS_RAD
            ).tolist(),
            max_sampled_penetration_m=max_depth,
            trace=trace.close(),
        )
        trace = None
        return result
    finally:
        if trace is not None:
            trace.close()
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.result.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "source": str(args.result.resolve()),
        "reconstruction": "terminal qpos with zero velocity; not exact policy replay",
        "runs": [check(case, args.output_dir, enabled) for enabled in (False, True)],
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for row in result["runs"]:
        print(
            f"local_wall_pair={row['local_wall_pair']}: home={row['success']}, "
            f"max_error={max(row['final_home_error_rad']):.6f} rad, "
            f"penetration={row['max_sampled_penetration_m'] * 1000:.3f} mm"
        )


if __name__ == "__main__":
    main()
