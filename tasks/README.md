# 任务工作区（tasks/）

本目录是 SO101 VLA 的任务工作区。活动任务只保留当前合同；失效实现直接删除，通过 Git 历史
追溯，不在源码树中维护可误运行的兼容副本。

## 当前目录

```text
tasks/
  _template/                 # 新任务模板
  assets/                    # 可复用任务资产
  common/                    # 跨任务公共层，只放与具体任务无关的东西
  tools/                     # 开发工具（相机调参页等），不是库
  desk01_v2/                 # S3：D1–D5 命名布局连续夹取/分拣
  tic_tac_toe/               # S3：单棋子指定格位放置、双层判定与专家采集
  microwave/                 # S3：v1 已归档，v2 正式数据自动验证通过、人工复核待完成
  toaster/                   # 历史 S2 实现，保留不改
  toaster_v2/                # 对齐 toaster_v21：十格基线已通过，430 条尚未采集
  toaster_v3/                # 实验：挪家具 / 升降桌面，不改 toaster_v2
```

四个任务族的边界、随机布局定义和门禁见 [`ROADMAP.md`](ROADMAP.md)。
面向操作者的统一验证、采集、合并与发布命令见 [`COMMAND.md`](COMMAND.md)。

任务在 S1 至少包含 `README.md` 和一个权威场景目录；进入采集后增加专家执行与数据写入层，
可行性脚本完成使命后应从活动源码删除，通过 Git 历史追溯，不能长期混在生产入口中。

`common/` 的边界：只放任何任务都能复用的东西 —— 实验台与相机 rig（`scene_base.py`）、
机械臂控制（`arm.py`）、EEF 位姿换算（`eef_pose.py`）、容器无关的放置度量
（`placement.py`）、LeRobot v2.1 写盘（`recorder.py`）、轨道相机录像（`video.py`）、
leader 读数到仿真弧度的换算（`leader_map.py`）。
凡是认识具体资产或任务语义的代码（成功判据的资产适配、抓放探针的形状偏移与阶段名）
一律下沉到任务目录，`common/` 不得反向 import `tasks.assets.*` 或 `tasks.<task>.*`。

遥操采集台在仓库根的 [`../sim_collect_studio/`](../sim_collect_studio/)，与 `tasks/` 平级：
它单向借用这里的 catalog 与初态，不反过来被 `tasks/` 依赖。

## 必须遵守的规则

- 任务 catalog 是采集与闭环 eval 共用的唯一场景源；环境构建、英文 instruction 与成功判据
  必须有单一权威实现。
- 脚本专家采集与固定 benchmark 的 episode 从
  `common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始，必须在不重置物体的前提下碰撞检查
  回位；任务语义成功但机器人未回位仍算失败。
- 物理 leader 遥操采集走 `../sim_collect_studio/`，是**独立的第二条路线**：每条 attempt 把
  仿真机器人同步到 leader 当前姿态（该姿态写入 episode 元数据），并且**不做任何自动判据**
  —— 没有成功判据、回位检查、接触审计和穿透门禁，成不成立完全由人工确认。原因是真机遥操
  做不到仿真那种"零非预期接触 + 精确回位"，硬门禁会让 episode 永远进不了数据集。
  这条路线产出的数据集 `quality_gate` 恒为 `human_only`，与脚本专家数据在 meta 上可区分，
  两条路线不要混淆。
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
- 数据集产物保存到 `artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/`

- 数据集、权重、MP4 与其他生成产物不进 Git；任务 README、NOTES、结论性 JSON 与代码进 Git。
- 任务文档正文使用中文；文件与目录使用 ASCII 命名。

## 状态看板

| 任务 | 阶段 | 当前状态 |
| --- | --- | --- |
| `desk01_v2` | S3 | D1–D5、9 个 task、450 条生产计划已冻结；见 [`desk01_v2/README.md`](desk01_v2/README.md)。 |
| `tic_tac_toe` | S2 | 完整格内随机场景已通过全量 S2；数据规划已收敛为 v1 前 150 条，等待正式采集。 |
| `microwave` | S3 | v1 的 324 条保留为历史版本；v2 的 324 条已通过 7-worker 自动验证，等待人工三视角复核；见 [`microwave/S3_STATUS.md`](microwave/S3_STATUS.md)。 |
| `toaster` | S2（历史） | 旧实现保留不改。见 [`toaster/README.md`](toaster/README.md)。 |
| `toaster_v2` | 仿真对齐真机 | 十格基线 10/10 已通过；家具坐标未改；430 条配额尚未采集。见 [`toaster_v2/STATUS.md`](toaster_v2/STATUS.md)。 |
| `toaster_v3` | 实验：家具/桌面位姿 | 不改动作。共享桌面 +8 mm 后 55/82（不改位置 31/82；v2 改动作 65/82）。见 [`toaster_v3/STATUS.md`](toaster_v3/STATUS.md)。 |
