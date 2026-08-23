"""任务清单与环境持有层。

任务定义仍以各任务的 ``catalog.py`` 为唯一权威源，这里只做汇总和环境生命周期管理。
采集台**不引入任何成功判据、接触审计或回位检查** —— 它只借用初态。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FAMILIES = ("microwave", "toaster")


@dataclass(frozen=True)
class StudioTask:
    """采集台里可选的一个任务。"""

    family: str
    task_id: str
    instruction: str

    @property
    def key(self) -> str:
        return f"{self.family}/{self.task_id}"

    def to_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "family": self.family,
            "task_id": self.task_id,
            "instruction": self.instruction,
        }


def list_tasks() -> list[StudioTask]:
    """汇总两个任务族的 catalog，顺序与各自 ``TASKS`` 一致。"""
    from tasks.microwave.catalog import TASKS as MICROWAVE_TASKS
    from tasks.toaster.catalog import TASKS as TOASTER_TASKS

    tasks = [
        StudioTask(
            family="microwave",
            task_id=spec.task_id,
            instruction=spec.instruction,
        )
        for spec in MICROWAVE_TASKS
    ]
    tasks.extend(
        StudioTask(
            family="toaster",
            task_id=spec.task_id,
            instruction=spec.instruction,
        )
        for spec in TOASTER_TASKS
    )
    return tasks


def get_task(family: str, task_id: str) -> StudioTask:
    for task in list_tasks():
        if task.family == family and task.task_id == task_id:
            return task
    raise ValueError(f"unknown studio task {family}/{task_id}")


class TaskWorld:
    """持有一个任务族编译好的 MuJoCo 模型。

    同一个族内的任务共用一个编译模型，切任务只换初态和指令，不重新编译。
    """

    def __init__(self, family: str, env: Any) -> None:
        self.family = family
        self.env = env
        self.task_id: str | None = None

    @property
    def model(self) -> Any:
        return self.env.model

    @property
    def data(self) -> Any:
        return self.env.data

    def select(self, task_id: str) -> StudioTask:
        """切换到同族的另一个任务并重置到它的初态。"""
        task = get_task(self.family, task_id)
        if self.family == "toaster":
            from tasks.toaster.instance import instance_for_task

            self.env.instance = instance_for_task(task_id)
        elif self.family == "microwave":
            from tasks.microwave.catalog import get_task as get_microwave_task

            self.env.pose = get_microwave_task(task_id).initial_pose
        self.task_id = task_id
        self.reset()
        return task

    def reset(self) -> None:
        """回到当前任务的初态（物体 + 机器人）。"""
        self.env.reset()

    def render_cameras(self) -> dict[str, Any]:
        return self.env.render_cameras()

    def close(self) -> None:
        self.env.close()


def open_world(family: str) -> TaskWorld:
    """编译一个任务族的场景。跨族切换需要重新编译，耗时数秒。"""
    if family == "microwave":
        from tasks.microwave.environment import make_env

        # 同一个关节拓扑即可覆盖七种 MicrowavePose；select 只重置关节初态。
        return TaskWorld(family, make_env())
    if family == "toaster":
        from tasks.toaster.environment import make_env

        # 六个面包机任务共用默认 ToasterScene，初态由 instance 在运行时施加。
        return TaskWorld(family, make_env())
    raise ValueError(f"unknown task family {family!r}; expected one of {FAMILIES}")


__all__ = [
    "FAMILIES",
    "StudioTask",
    "TaskWorld",
    "get_task",
    "list_tasks",
    "open_world",
]
