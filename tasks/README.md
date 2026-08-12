# 任务工作区（tasks/）

本目录是 SO101 VLA 的 v2 任务工作区。新任务只在这里开发；已失效的实现迁入 `../archive/`，
只作为 legacy 参考，不再新增实现（`../archive/picklift_v1/` 是 v1 数据管线，
`../archive/desk01_v1/` 是2026-08-02 重构前的实验密集版本；归档均已冻结、不可直接运行）。

## 当前目录

```text
tasks/
  _template/                 # 新任务模板
  assets/                    # 可复用任务资产
  common/                    # 跨任务公共层，只放与具体任务无关的东西
  tools/                     # 开发工具（相机调参页等），不是库
  desk01/                    # S3：D1/D2 连续桌面夹取/分拣
  tic_tac_toe/               # S3：唯一随机活动棋子场景、双层判定与专家采集
  microwave/                 # S0：开门、抽屉、按钮（待补充）
  toaster/                   # S1：面包机、双格面包盒与两套机械联动装配
```

四个任务族的边界、随机布局定义和门禁见 [`ROADMAP.md`](ROADMAP.md)。

任务在 S1 至少包含 `README.md` 和一个权威场景目录；进入采集后增加专家执行与数据写入层，
历史可行性脚本完成使命后应归档，不能长期混在生产入口中。

`common/` 的边界：只放任何任务都能复用的东西 —— 实验台与相机 rig（`scene_base.py`）、
机械臂控制（`arm.py`）、EEF 位姿换算（`eef_pose.py`）、容器无关的放置度量
（`placement.py`）、LeRobot v2.1 写盘（`recorder.py`）、轨道相机录像（`video.py`）。
凡是认识具体资产或任务语义的代码（成功判据的资产适配、抓放探针的形状偏移与阶段名）
一律下沉到任务目录，`common/` 不得反向 import `tasks.assets.*` 或 `tasks.<task>.*`。

## 必须遵守的规则

- 任务 catalog 是采集与闭环 eval 共用的唯一场景源；环境构建、英文 instruction 与成功判据
  必须有单一权威实现。
- 所有 episode 从 `common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始；任务动作完成后必须在
  不重置物体的前提下碰撞检查回到同一姿态。任务语义成功但机器人未回位仍算失败。
- 生命周期为 S0 资产引入、S1 场景设计、S2 可行性验证、S3 专家采集、S4 训练、S5 闭环 eval、S6 归档。
  S2 默认以多视角视频人工验收作为 S3 前置门禁；任务合同明确声明自动门禁时，必须保留同等
  视频、结构化日志和校验和，并仅在自动检查全部通过后继续。
- 新任务全链路使用弧度。数据集使用 LeRobot v2.1；关节列为
  `observation.pos_state` / `pos_action`，EEF 列为
  `observation.eef_state` / `eef_action`，并由 `modality.json` 声明。
- 每个采集 attempt 都写入 `meta/trials.jsonl`；闭环 eval 必须落盘
  `results.jsonl` 和 `summary.json`，无论成功或失败。
- 每次任务迭代的临时产物单独保存到
  `artifacts/tasks/<task>/YYYYMMDDHHmm_<description>/`；`<task>` 必须与本目录下的任务名一致，
  `<description>` 使用小写 ASCII 英文、数字和下划线。不得将新迭代目录直接放在
  `artifacts/` 顶层。
- 数据集产物保存到 `artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/`

- 数据集、权重、MP4 与其他生成产物不进 Git；任务 README、NOTES、结论性 JSON 与代码进 Git。
- 任务文档正文使用中文；文件与目录使用 ASCII 命名。

## 状态看板

| 任务 | 阶段 | 当前状态 |
| --- | --- | --- |
| `desk01` | S3 | D1/D2 连续轨迹各 50 条已完成；D2 Success@2 89.3%，D1 第一轮优化 76.7%，继续定向优化；见 [`desk01/STATUS.md`](desk01/STATUS.md)。 |
| `tic_tac_toe` | S3 | 唯一 `randomized_active` 场景与自动门禁已实现；保留原 orbit split，正在重采 300 条数据。 |
| `microwave` | S0 | 已建立范围占位；资产与任务细节待补充。 |
| `toaster` | S1 | 15 件 Onshape STL 已组装；滑杆和黑白按钮摇臂联动可操作，任务动作与成功判据待冻结。 |
