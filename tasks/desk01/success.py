"""desk01 的放置成功度量：把盒/块语义适配到 ``tasks/common/placement.py`` 的通用内核。

通用内核只认「容器 bounds + 物体 body 名」，这里负责两件事：把 ``BoxInstance`` 换算成
内腔 bounds，以及把通用 key 翻译回 desk 词汇（``in_box`` / ``supported_by_box`` /
``table_contact``），使 ``environment.py::evaluate`` 与诊断接口字段保持稳定。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tasks.assets.desk.model import box_interior
from tasks.common.placement import MIN_SOLID_XY_FRACTION, containment_metrics

if TYPE_CHECKING:
    from collections.abc import Sequence

    import mujoco

    from tasks.assets.desk.model import BlockInstance, BoxInstance

__all__ = ["MIN_SOLID_XY_FRACTION", "placement_metrics"]

# 通用 key → desk 词汇。其余字段（solid_xy_fraction 等）原样透传。
_KEY_ALIASES = {
    "contained": "in_box",
    "supported_by_container": "supported_by_box",
    "support_geom_contact": "table_contact",
    "external_contact": "robot_contact",
}


def placement_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    boxes: Sequence[BoxInstance],
    blocks: Sequence[BlockInstance],
    min_solid_xy_fraction: float = MIN_SOLID_XY_FRACTION,
) -> dict[str, dict[str, dict]]:
    """返回每个 (物块, 盒子) 组合的承托感知放置指标。"""
    containers = {box.name: box_interior(box, clearance_m=0.0) for box in boxes}
    metrics = containment_metrics(
        model,
        data,
        containers,
        [block.name for block in blocks],
        min_solid_xy_fraction=min_solid_xy_fraction,
    )
    return {
        block_name: {
            box_name: {
                _KEY_ALIASES.get(key, key): value for key, value in entry.items()
            }
            for box_name, entry in per_box.items()
        }
        for block_name, per_box in metrics.items()
    }
