# 任务工作区（tasks/）

本目录是 SO101 VLA 的任务工作区。活动任务只保留当前合同；失效实现直接删除，通过 Git 历史
追溯，不在源码树中维护可误运行的兼容副本。

## 当前目录

```text
tasks/
  _template/                 # 新任务模板
  assets/                    # 可复用任务资产
  collection/                # 专家任务（desk01_v2、tic_tac_toe）统一的正式采集入口
  common/                    # 跨任务公共层，只放与具体任务无关的东西
  tools/                     # 开发工具（相机调参页等），不是库
  desk01_v2/                 # S3：D1–D5 命名布局连续夹取/分拣
  tic_tac_toe/               # S3：单棋子指定格位放置、双层判定与专家采集
  microwave/                 # 真机 microwave_v21 回放（real2sim）：场景、任务、判据
  toaster_v2/                # 真机 toaster_v21 回放（real2sim）：场景、任务、判据
```

四个任务族的边界、随机布局定义和门禁见 [`ROADMAP.md`](ROADMAP.md)。
面向操作者的统一验证、采集、合并与发布命令见 [`COMMAND.md`](COMMAND.md)。
real2sim 对照视频的子智能体分批打标与主智能体终审见
[`tools/real2sim_review/README.md`](tools/real2sim_review/README.md)。

任务在 S1 至少包含 `README.md` 和一个权威场景目录；进入采集后增加专家执行与数据写入层，
可行性脚本完成使命后应从活动源码删除，通过 Git 历史追溯，不能长期混在生产入口中。

`common/` 的边界：只放任何任务都能复用的东西 —— 实验台与相机 rig（`scene_base.py`）、
机械臂控制（`arm.py`）、EEF 位姿换算（`eef_pose.py`）、容器无关的放置度量
（`placement.py`）、LeRobot v2.1 写盘（`recorder.py`）。
凡是认识具体资产或任务语义的代码（成功判据的资产适配、抓放探针的形状偏移与阶段名）
一律下沉到任务目录，`common/` 不得反向 import `tasks.assets.*` 或 `tasks.<task>.*`。

## 必须遵守的规则

- 任务 catalog 是采集与闭环 eval 共用的唯一场景源；环境构建、英文 instruction 与成功判据
  必须有单一权威实现。
- 脚本专家采集与固定 benchmark 的 episode 从
  `common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始，必须在不重置物体的前提下碰撞检查
  回位；任务语义成功但机器人未回位仍算失败。
- 生命周期为 S0 资产引入、S1 场景设计、S2 可行性验证、S3 专家采集、S4 训练、S5 闭环 eval、S6 归档。
  S2 默认以多视角视频人工验收作为 S3 前置门禁；任务合同明确声明自动门禁时，必须保留同等视频、结构化日志，并仅在自动检查全部通过后继续。
- 新任务全链路使用弧度。数据集使用 LeRobot v2.1；关节列为
  `observation.pos_state` / `pos_action`，EEF 列为
  `observation.eef_state` / `eef_action`，并由 `modality.json` 声明。
- 每个采集 attempt 都写入 `meta/trials.jsonl`；闭环 eval 必须落盘
  `results.jsonl` 和 `summary.json`，无论成功或失败。
- 每次任务迭代的临时产物单独保存到
  `artifacts/tasks/<task>/YYYYMMDDHHmm_<description>/`；`<task>` 必须与本目录下的任务名一致，
  `<description>` 使用小写 ASCII 英文、数字和下划线。不得将新迭代目录直接放在
  `artifacts/` 顶层。
- 任务迭代过程需要保留完整的策略视频（包含失败部分）；失败 attempt 不进入训练数据并按计划补采，
  数据完整性错误才停止采集。
- 专家任务联合采集保存到 `artifacts/datasets/sim/<run_name>/`，其下固定只有
  `desk01/`、`tic_tac_toe/` 两个正式数据集目录；单任务调试产物
  仍保存到 `artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/`。
- 验收后定版的四个仿真训练数据集统一位于 `artifacts/datasets/train/`，入口与来源见
  [训练数据目录](../../artifacts/datasets/train/README.md)。

- 数据集、权重、MP4 与其他生成产物不进 Git；任务 README、NOTES、结论性 JSON 与代码进 Git。
- 任务文档正文使用中文；文件与目录使用 ASCII 命名。

## 状态看板

| 任务 | 阶段 | 当前状态 |
| --- | --- | --- |
| `desk01_v2` | S3 | D1–D5、9 个 task、422 条生产计划对齐真机；见 [`desk01_v2/README.md`](desk01_v2/README.md)。 |
| `tic_tac_toe` | S2 | 完整格内随机场景已通过全量 S2；数据规划已收敛为 v1 前 150 条，等待正式采集。 |
| `microwave` | real2sim | 专家已删除，按 A/B1/B2 渐进式回放真机 324 条；见 [`microwave/STATUS.md`](microwave/STATUS.md)。 |
| `toaster_v2` | real2sim | 拼接线已删除，按 A/B1/B2 渐进式回放真机 430 条；见 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md)。 |
