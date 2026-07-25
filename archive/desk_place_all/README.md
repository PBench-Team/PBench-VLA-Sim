# 任务卡：桌面全部物块放入盒子

> **⚠️ 已冻结归档（2026-07-25）**
>
> 本目录原为 `tasks/desk_place_all/`，已失效，仅作为设计、参数与实验结论的参考保留。
>
> - 代码 `import tasks.common.*`。`tasks/common/` 已完成拆分（`expert_lib` → `arm` +
>   `video`，`desk_success` → `common/placement` + `desk01/success`，
>   `desk_pick_place_probe` 移入 `desk01/feasibility/`），因此**本目录不可直接运行**。
> - 本目录及其子文档中的所有路径均为归档前路径（`tasks/desk_place_all/...`），不再逐条改写。
> - 新一代实现见 [`tasks/desk01/`](../../tasks/desk01/)：它把 `desk_place_all`、
>   `desk_sort_same_color`、`desk_sort_diff_color` 统一成同一个任务。

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | 在现有公共桌面上，把场景中的所有物块放入唯一盒子 |
| 语言指令 | 由 `SceneSpec` 唯一生成，逐个描述物块颜色、大小、形状及目标盒大小、颜色 |
| 成功判据 | 所有物块实体投影至少 50% 位于盒内，并由盒子直接或间接承托 |
| 所用资产 | `assets/desk/` |
| 当前阶段 | S3 白色正式集自动门禁完成；等待人工视频验收和发布，S4 训练尚未启动 |
| 数据计划 | [`DATA_COLLECTION_PLAN.md`](DATA_COLLECTION_PLAN.md) |
| 训练与闭环计划 | [`TRAINING_EVAL_PLAN_QWEN35_0P8B_JOINT_VS_EEF.md`](TRAINING_EVAL_PLAN_QWEN35_0P8B_JOINT_VS_EEF.md)（joint vs EEF 双动作空间对比） |

> **2026-07-18 数据集格式统一改造（与真机 collect-studio 完全对齐）**：
> 关节列改名 `observation.pos_state` / `pos_action`；EEF 列改名
> `observation.eef_state` / `eef_action` 并改为 7 维 `[x,y,z,roll,pitch,yaw,gripper]`
> 绝对位姿（`eef_action` 由 `pos_action` 关节 FK 得到，不再是相邻帧增量）；
> `codebase_version` 升到 **v2.1**；parquet 改 `fixed_size_list<float32>`；
> 统计量由 `meta/stats.json`（全局）改为 **`meta/episodes_stats.jsonl`（逐集）**；
> 相机视频键改用真机命名 **`left_rear` / `right_rear`**（MuJoCo 相机名不变）。
> 详见 [`DATA_COLLECTION_PLAN.md`](DATA_COLLECTION_PLAN.md) §3.2 与 §4.2。
> **下文各次采集记录中的「EEF 位置 delta 重建误差」是改造前旧格式下的历史实测值**，
> 新格式已用「gripper 通道一致性 + 欧拉角范围 + action↔state 追踪差」取代该判据。

## 首轮可行性范围

- 大盒、中盒：验证 1–3 个物块，包含立方体、长方体和 L 形块。
- 原始小盒：只验证单物块；立方体、长方体和 L 形块均为正向用例。
- 所有盒子和物块均叠加在 `tasks/common/scene_base.py` 的 `450×450 mm` 公共桌面上。

## 阶段记录

### S0 资产引入

- [x] 原始二进制 STL 复制到 ASCII 资产路径并记录 SHA-256、尺寸和单位。
- [x] 盒子使用底板和四面墙碰撞；三种物块使用规则 primitive 碰撞。
- [x] 静置、视觉对齐与接触探针完成。

### S1 场景设计

- [x] `scene.py` 提供唯一 `make_env()`、固定语言指令和逐物块成功指标。
- [x] 使用公共桌面、公共机械臂基座和固定双相机。
- [x] 无头编译、reset、渲染和出生穿透验证完成。

### S2 可行性验证

- [x] 单物块抓取、越过盒壁、释放和撤臂。
- [x] 中盒/大盒三物块完整链。
- [x] 小盒三种单物块；L 形块斜放由松包含判据验收通过。
- [x] 多视角视频和数据集双视角视频人工验收。
- [x] `feasibility/NOTES.md` 固化参数边界。

### S3 专家采集

- [x] 场景随机化、轻量机械臂初态扰动、直接高位搬运专家与失败日志落地。
- [x] 300 个种子采样约束测试、50 个连续种子无渲染闭环探针通过。
- [x] 89 服务器 3 条 smoke 采集与数据质量检查通过。
- [x] 使用 starVLA `LeRobotSingleDataset` 加载 smoke，并解码双视角、state、action 与语言。
- [x] 采集 30 条分层 pilot；自动双视角门禁通过，用户已完成人工 preview 验收。
- [x] 三相机 writer、6 条 smoke 和 36 条 pilot 自动门禁通过。
- [x] 用户批准白色渲染版本复用黄色 pilot 验收结论，并直接启动 504 条正式训练集采集。
- [x] 白色 504 条正式训练集完成自动门禁和 starVLA 全轨迹加载。
- [ ] 用户完成人工抽查后原子发布白色正式训练集。

## S3 三相机 smoke 与 pilot 结果（2026-07-17）

- 阶段 A：三相机 `StepRecord`、writer、动态 instruction、validator 和 starVLA 独立数据注册已
  完成；定向测试 `22 passed`。负向测试可发现缺失右路、左右视频交换和 instruction 不一致。
- 阶段 B：89 服务器对 seed `20000–20059` 执行 60 条无图连续探针，结果 `60/60` 成功。
- 三相机 smoke：89 服务器 GPU 4 采集
  `datasets/desk_place_all_lerobot_v2_tricam_smoke_20260717`，`6/6` attempt 成功，共 1936 帧；
  六个 `(N, 盒型)` 各 1 条，自动门禁通过。
- 三相机 pilot：采集前 89 的空闲卡被 VLLM 占用，重新检查后切换到 87 服务器 GPU 7；输出
  `datasets/desk_place_all_lerobot_v2_tricam_pilot_20260717`，扫描 seed `30000–30081`，跳过 46 个
  不符合剩余配额的 seed，实际 `36/36` attempt 成功，共 11465 帧。
- pilot 配额：`N=1/2/3` 各 12 条，中盒 / 大盒各 18 条，每个 `(N, 盒型)` 6 条；N=1 三种单
  形状、N=2 三种双形状组合均各 4 条，N=3 为 12 条。
- pilot 信号：最大 action 跳变 `0.1620 rad`，最长 idle 18 帧，EEF 位置 delta 重建误差为 0；
  108 路训练 MP4 和 36 个 preview 的帧数均与 parquet 一致，三组相机流均无重复。
- pilot 颜色：盒子红 / 黄 / 蓝为 15 / 13 / 8 条；72 个物块实例红 / 黄 / 蓝为 19 / 26 / 27 个。
  颜色按计划独立随机，不为凑计数筛选 seed。
- starVLA loader：从 release 仓加载全部 36 条轨迹 / 11465 steps，N=1/2/3 代表样本均为三张
  `224×224 RGB` 图、`state=(1,6)`、`action=(8,6)`、动态语言和
  `robot_tag=new_embodiment`；图像顺序固定为 wrist、overhead_left、overhead_right。
- 人工门禁：`meta/preview_contact_sheets/` 已生成 12 页，每条 episode 取 8 个时间点。全部 36 条
  preview 的人工视频验收已由用户完成。

## 白色机械臂视觉版本（2026-07-17）

- 用户完成人工验收后要求把机械臂黄色主体改为白色。按默认门禁应重新采 pilot；用户确认该变更
  仅涉及渲染属性并接受复用黄色 pilot 验收结论，本轮作为一次性例外直接放行白色正式集。
- `so101_new_calib.xml` 中 11 个原黄色结构件统一改为中性白
  `rgba="0.92 0.92 0.92 1"`，黑色舵机与全部物理参数保持不变。
- 白色 smoke 为 `6/6` attempt 成功、1936 帧，自动质量报告通过。正式集使用独立
  `tricam_white` 命名，不覆盖黄色版本；2026-07-17 在 87 服务器 GPU 7 启动，PID `2249889`，
  staging 目录为 `datasets/.desk_place_all_lerobot_v2_tricam_white_20260717.partial`。
- 白色正式集为 `504/505` attempt 成功，共 160771 帧；唯一失败是 seed `100157` 的
  `expert_rollout_failed`。`meta/quality_report.json` 为 `pass=true`，最大 action 跳变
  `0.1720 rad`、最长 idle 18 帧、EEF delta 误差为 0，全部视频帧数正确且三路相机无重复。
- starVLA 已从全部 504 条轨迹各解码一个三相机样本，N=1/2/3 代表样本的图像、state、action、
  语言和 `robot_tag` 契约通过。
- `meta/formal_review_selection.json` 选出 20 条分层与边界样本，5 页 contact sheets 位于
  `meta/preview_contact_sheets/`。等待用户人工验收，验收前保持 `.partial`。

## S3 数据采集计划（历史双相机首版）

本节记录 2026-07-17 已完成的双相机 pilot 设计和结果。最终三相机数据的格式、配额、门禁、训练
与闭环 eval 接入以 [`DATA_COLLECTION_PLAN.md`](DATA_COLLECTION_PLAN.md) 为准。

### 首版分布

| 维度 | 采样方式 | 说明 |
| --- | --- | --- |
| 盒子数量 | 固定 1 个 | 不出现空场景或多盒歧义 |
| 盒子规格 | 中盒 / 大盒各 50% | 小盒首版排除；它无法容纳多块，L 形块也没有 10 mm 边缘余量 |
| 物块数量 | `N=1/2/3` 各占三分之一 | pilot 精确各 10 条；正式集精确各 100 条 |
| 物块形状 | 从 L 形块、长方体、立方体无放回抽取 | `N=1` 平衡三形状，`N=2` 平衡三种形状组合，`N=3` 使用全部形状 |
| 颜色 | 盒子和每个物块独立从红 / 绿 / 蓝有放回抽取 | 允许同色和重复色；任务与颜色匹配无关 |
| 盒子中心 | `x∈[-0.020,0.020] m`，`y∈[0.335,0.340] m` | 保留桌边余量并限制在 S2 可达区 |
| 物块中心 | 围绕 S2 已验证出生点独立扰动 `±8 mm` | 几何拒绝采样保证物块之间、物块与盒子之间至少 `8 mm` 平面间隙 |
| 盒内目标 | 已验证槽位附近扰动 `±3 mm` | 每个物块实体包围盒到盒口边界至少保留 `10 mm`；目标之间至少 `8 mm` |

物块抓取顺序固定为“前景大物体优先”：L 形块 → 长方体 → 立方体，只跳过本 episode
不存在的形状。随机打乱顺序会让机械臂越过尚未移走的前景物块，20 种子探针已复现碰撞风险，
因此不把它当作有价值的路径多样性。

### 机械臂初态

代码层面的原始 `MjData` 默认是六关节全零；通用环境默认 rest 为
`[0,-π/2,π/2,0.660,0,-1.100] rad`，并使用每关节 `±0.02 rad` 均匀噪声。当前任务 S2
实际验证的起点是 `PARK=[0,-π/2,π/2,0.660,-1.580,-1.100] rad`。首版采集只围绕
`PARK` 扰动：`[±0.015,±0.010,±0.010,±0.010,±0.020,0] rad`。

2026-07-20 已将采集和闭环 eval 的默认初态显式统一为 `PARK`。此前误用的收缩姿态
TCP 高度仅 `21.49 mm`，无法通过 `45 mm` 初态门禁；`PARK` 实测为 `52.36 mm`，并可通过
接触与静置检查。定向测试同时验证初态抽样可复现，以及 EEF 基坐标系计算使用
`EefPoseHelper` 的当前接口。

每次 attempt 在录像前执行以下预检：末端高度不低于 `45 mm`；机械臂不与桌面、盒子或物块
接触；静置 5 个控制周期后物块漂移不超过 `2 mm`。不合格初态直接重采，并把拒绝原因写入
`meta/trials.jsonl`，不通过额外绕行轨迹补救。

### 轨迹多样性

只保留一种必要的几何路径族：上方接近 → 双指接触 → 垂直抬升 → 在 `112–120 mm` 安全高度
直线平移 → 盒内中心区下降 → 释放 → 垂直撤离。多样性来自场景位置、抓取顺序、盒内目标、
携带高度及 `1.00–1.06×` 时长扰动，不增加横向绕路、怪异翻腕或桌面边缘目标。

L 形块若在 52% 张爪后仍挂在固定指垫上，允许继续张爪至最多 70%，并仅在接触仍存在时沿
夹爪轴离开 `6 mm`；50 个连续种子探针中该规则使专家成功率达到 `50/50`，正常释放样本不会
增加这段动作。

### 分阶段数量与门禁

1. smoke：3 条，覆盖 `N=1/2/3` 和中 / 大盒；已经完成。
2. pilot：30 条，`N=1/2/3` 各 10 条；人工抽查全部 preview，并统计形状、颜色、盒型和位置。
3. 正式首版：300 条，`N=1/2/3` 各 100 条；只有 pilot 通过后才在服务器放量。

pilot / 正式集共同门禁：专家 attempt 成功率至少 95%；所有成功 episode 同时包含 wrist 和
第三方 MP4，且视频帧数与 parquet 一致；最大相邻 action 跳变不超过 `0.20 rad`；最长 idle
不超过 25 帧（1 秒）；EEF gripper 通道与关节第 6 维逐帧相等、欧拉角 `|rpy| ≤ π`、
`eef_action` 与下一帧 `eef_state` 的位置差在阈值内（默认 `0.05 m`）；成功判据为 `scene.py` 的权威结果；最后必须用
starVLA `LeRobotSingleDataset` 实际加载。失败 attempt 只留 `trials.jsonl`，不混入训练集。

训练集使用一段连续 seed，held-out eval 使用独立 seed 段；正式采集前仍需重新检查两台服务器
负载，不能沿用本次 smoke 的 GPU 分配。

## S3 smoke 结果（2026-07-16）

- 服务器：cistn02（89），EGL 使用当时空闲的物理 GPU 4（A40）。
- 数据集：`datasets/desk_place_all_lerobot_v2_smoke_20260716`。
- 覆盖：seed 100/101/102，对应 3 块 / 1 块 / 2 块，中盒 / 大盒均出现。
- 结果：3 次 attempt 全部成功，共 968 帧，episode 长度 493 / 149 / 326 帧。
- 视频：每条都有 `observation.images.wrist`、`observation.images.overhead` 和双视角 `preview`；
  三路目录均为 3 个 MP4。第三方视角使用固定 `overhead_cam`，不是腕部画面的副本。
- 信号：最大 action 跳变 `0.1371 rad`，最长 idle 18 帧，EEF 位置 delta 重建误差为 0。
- 完整性：parquet 与两路 MP4 帧数逐条一致；腕部 / 第三方抽样画面平均绝对差为
  60.96 / 62.64 / 59.17，检查通过。
- starVLA loader：成功加载 3 条轨迹 / 968 steps；单样本含 2 张 `224×224 RGB` 图像、
  `state=(1,6)`、`action=(8,6)` 以及正确语言指令。
- 质量报告：`datasets/desk_place_all_lerobot_v2_smoke_20260716/meta/quality_report.json`。
- 首次采集中途观察到的缺第三方文件来自 episode 尚在按“parquet → wrist → overhead”顺序写盘；
  该目录已改名为 `_incomplete`，重采时先写隐藏 staging，完整校验后才发布正式目录。

## S3 pilot 结果（2026-07-17）

- 服务器：cistn02（89），EGL 使用采集前确认空闲的物理 GPU 4（A40）；两台服务器均未检测到
  `train_starvla` 进程。
- 数据集：`datasets/desk_place_all_lerobot_v2_pilot_20260717`；完成所有门禁前只写入隐藏
  `.desk_place_all_lerobot_v2_pilot_20260717.partial`，通过后再发布。
- 稳定性：正式采集前先对 seed 10000–10062 运行 63 条无渲染闭环探针，结果 `63/63`；实际
  采集 `30/30` attempt 成功，无失败样本，共 9568 帧。
- 分层：`N=1/2/3` 各 10 条，中盒 / 大盒各 15 条，每个 `(N, 盒型)` 精确 5 条；`N=1` 三形状
  为 4 / 3 / 3 条，`N=2` 三种形状组合为 4 / 3 / 3 条，`N=3` 为全部三形状。
- 随机颜色：盒子红 / 绿 / 蓝为 13 / 11 / 6 条；60 个物块实例的红 / 绿 / 蓝为
  12 / 23 / 25 个。颜色仍为独立有放回采样，不为追求计数均匀而筛 seed。
- 视频：30 条 episode 均同时包含 `observation.images.wrist`、
  `observation.images.overhead` 和双视角 `preview`；三路视频帧数均与 parquet 逐条一致，用户已
  完成人工 preview 验收。
- 信号：episode 长度 144–490 帧；最大 action 跳变 `0.1651 rad`，最长 idle 18 帧，idle
  transition 占比 `15.80%`，EEF 位置 delta 重建误差为 0。
- 双视角：30 条腕部 / 第三方抽样画面平均绝对差为 `56.90–66.93`，不存在重复相机流。
- starVLA loader：按训练配置 `include_state=true` 成功加载 30 条轨迹 / 9568 steps；单样本含
  2 张 `224×224 RGB` 图像、`state=(1,6)`、`action=(8,6)`、正确语言指令和
  `robot_tag=new_embodiment`。
- 质量报告：
  `datasets/desk_place_all_lerobot_v2_pilot_20260717/meta/quality_report.json`；精确配额和所选 seed
  记录在同目录的 `collection_manifest.json`。
