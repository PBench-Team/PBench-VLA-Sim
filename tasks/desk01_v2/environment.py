"""MuJoCo environment construction and task evaluation for DESK01."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mujoco

    from tasks.assets.desk.model import BlockInstance, BoxInstance

from tasks.desk01_v2.catalog import TASK_NAME, get_scene, scene_for_task
from tasks.desk01_v2.layout import SceneInstance, block_quaternion_wxyz


@dataclass
class DeskEnv:
    model: mujoco.MjModel
    data: mujoco.MjData
    boxes: tuple[BoxInstance, ...]
    blocks: tuple[BlockInstance, ...]
    scene: dict[str, Any]
    instance: SceneInstance
    _camera_renderer: Any = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        from tasks.common.scene_base import reset_task_data

        reset_task_data(self.model, self.data)

    def evaluate(self, targets: dict[str, str | None]) -> dict[str, Any]:
        return evaluate(self, targets)

    def render_cameras(self) -> dict[str, Any]:
        from tasks.common.scene_base import TaskCameraRenderer

        if self._camera_renderer is None:
            self._camera_renderer = TaskCameraRenderer(self.model)
        return self._camera_renderer.render(self.data)

    def close(self) -> None:
        if self._camera_renderer is not None:
            self._camera_renderer.close()
            self._camera_renderer = None


def make_env(
    scene: dict[str, Any] | SceneInstance,
    *,
    instance: SceneInstance | None = None,
) -> DeskEnv:
    """Compile an exact randomized instance; fixed legacy layouts are unsupported."""
    import mujoco

    from tasks.assets.desk.model import BlockInstance, BoxInstance, compile_model
    from tasks.common.scene_base import reset_task_data

    if isinstance(scene, SceneInstance):
        if instance is not None:
            raise ValueError("instance was provided twice")
        instance = scene
        scene = get_scene(instance.scene_id)
    if instance is None:
        raise ValueError("DESK01 requires an explicit randomized SceneInstance")
    if instance.scene_id != scene["scene_id"]:
        raise ValueError(
            f"instance scene_id={instance.scene_id!r} does not match "
            f"{scene['scene_id']!r}"
        )
    if instance.task_index is None:
        active_scene = scene
    else:
        active_scene = scene_for_task(scene, instance.task_index)
    box_poses = {placement.asset_id: placement for placement in instance.boxes}
    block_poses = {placement.asset_id: placement for placement in instance.blocks}
    boxes = tuple(
        BoxInstance(
            name=box["id"],
            kind=box["size"],
            center_xy=tuple(box_poses[box["id"]].center_m[:2]),
            color=box["color"],
            yaw_rad=box_poses[box["id"]].yaw_rad,
            center_z_m=box_poses[box["id"]].center_m[2],
        )
        for box in active_scene["boxes"]
    )
    blocks = tuple(
        BlockInstance(
            name=block["id"],
            shape=block["shape"],
            center_m=tuple(block_poses[block["id"]].center_m),
            color=block["color"],
            yaw_rad=block_poses[block["id"]].yaw_rad,
            orientation=block_poses[block["id"]].orientation,
            quaternion_wxyz=block_quaternion_wxyz(
                block_poses[block["id"]].yaw_rad,
                block_poses[block["id"]].orientation,
            ),
        )
        for block in active_scene["blocks"]
    )
    model = compile_model(TASK_NAME, boxes, blocks)
    data = mujoco.MjData(model)
    reset_task_data(model, data)
    return DeskEnv(
        model=model,
        data=data,
        boxes=boxes,
        blocks=blocks,
        scene=scene,
        instance=instance,
    )


def evaluate(env: DeskEnv, targets: dict[str, str | None]) -> dict[str, Any]:
    """Require every placed block in its target and every leftover stable on-table."""
    from tasks.desk01_v2.success import placement_metrics

    metrics = placement_metrics(env.model, env.data, env.boxes, env.blocks)
    box_names = [box.name for box in env.boxes]
    per_block: dict[str, bool] = {}
    for block in env.blocks:
        target = targets.get(block.name)
        if target is None:
            representative = metrics[block.name][box_names[0]]
            per_block[block.name] = bool(
                not any(metrics[block.name][name]["in_box"] for name in box_names)
                and representative["table_contact"]
                and representative["released"]
                and representative["stable"]
                and not representative["robot_contact"]
            )
        else:
            per_block[block.name] = bool(metrics[block.name][target]["in_box"])
    return {
        "success": all(per_block.values()),
        "num_blocks": len(env.blocks),
        "num_correct": int(sum(per_block.values())),
        "per_block": per_block,
        "placement_metrics": metrics,
    }


__all__ = ["DeskEnv", "evaluate", "make_env"]
