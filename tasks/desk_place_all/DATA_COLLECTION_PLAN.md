# desk_place_all 三相机数据采集与训练计划书

## 1. 文档信息

| 项 | 内容 |
| --- | --- |
| 任务 | `desk_place_all` |
| 版本日期 | 2026-07-17 |
| 当前阶段 | S3 专家采集规格重定版 |
| 正式集目标 | 504 条成功轨迹 |
| 数据标准 | LeRobot v2.1 + EEF 扩展 + GR00T `modality.json` |
| 关节单位 | 全链路弧度 |
| 控制 / 采样频率 | MuJoCo 50 Hz 控制，每 2 个控制 tick 记录一次，即数据集 25 FPS |
| 训练框架 | starVLA，三视角图像 + 关节状态 → 8 步绝对关节动作块 |

本文档是本轮正式数据采集、训练接入和闭环评测的执行依据。旧的双视角 smoke / pilot
只保留为历史验证材料，不与本轮三相机数据混合训练。

## 2. 已冻结决策

1. SO101 机械臂基座位置保持不变，采集与闭环 eval 默认使用当前 S2 已验证的 `PARK` 初态和高位
   搬运轨迹，不引入机械臂向桌面方向平移 4 cm 的变化。`PARK` 的 TCP 高度为 `52.36 mm`，满足
   `45 mm` 初态门禁；不使用 TCP 仅 `21.49 mm` 的收缩姿态。
2. 数据集固定采集三路 RGB：腕部、左后上方、右后上方。
3. 三路相机内外参在 episode 之间不随机化；三路原生分辨率均为 `640×480`。
4. 盒子和物块颜色使用红、黄、蓝；颜色与形状、盒型和位置相互独立。
5. 语言指令逐场景生成，明确列出物块的颜色、大小、形状，以及目标盒子的大小和颜色。
6. 物块数量、盒型、形状类型和形状组合使用精确配额；位置使用连续随机种子采样，不做位置网格、
   象限或左右区间的精确平衡。
7. 专家抓取顺序固定为 L 形块 → 长方体 → 立方体，只跳过当前 episode 中不存在的形状。
8. 失败 attempt 全部记录到 `meta/trials.jsonl`，但不写入行为克隆训练集。

## 3. 三相机定义与顺序

### 3.1 仿真相机名

| 顺序 | 视角 | MuJoCo camera | 环境 observation |
| ---: | --- | --- | --- |
| 0 | 腕部 | `wrist_cam` | `wrist_camera` |
| 1 | 左后上方 | `overhead_left_cam` | `overhead_left_camera` |
| 2 | 右后上方 | `overhead_right_cam` | `overhead_right_camera` |

### 3.2 数据集视频键

> ⚠️ **MuJoCo 相机名与数据集视频键刻意不同名**：仿真里相机物理上是俯视安装，MuJoCo 名字
> 保持 `overhead_left_camera` / `overhead_right_camera` 如实描述机位；但**数据集视频键**
> 统一采用真机 collect-studio 的 `left_rear` / `right_rear`，这样一份 starVLA data_config
> 的 `video_keys` 能同时吃仿真和真机数据。映射关系固定为
> `overhead_left_camera → observation.images.left_rear`、
> `overhead_right_camera → observation.images.right_rear`。

训练、采集、preview、质量检查和闭环 eval 必须始终使用以下顺序：

```text
observation.images.wrist
observation.images.left_rear
observation.images.right_rear
```

starVLA 输入图像列表固定为：

```python
[
    wrist,
    left_rear,
    right_rear,
]
```

图像列表没有额外的相机名称张量，模型主要通过图像 token 的固定位置区分视角。因此任何阶段都
不得交换左右相机，也不得把旧 `observation.images.overhead` 临时解释成左相机。

## 4. 最终数据契约

### 4.1 数据集命名

本轮数据与旧双相机数据不兼容，使用独立目录：

```text
datasets/desk_place_all_lerobot_v2_tricam_smoke_<YYYYMMDD>
datasets/desk_place_all_lerobot_v2_tricam_pilot_<YYYYMMDD>
datasets/desk_place_all_lerobot_v2_tricam_<YYYYMMDD>
```

`tricam` 表示观测 schema，不改变 LeRobot 的 `codebase_version: v2.1`。

### 4.2 parquet 字段

| 字段 | 类型 / 形状 | 语义 |
| --- | --- | --- |
| `observation.pos_state` | `float32[6]` | 当前六关节位置，弧度 |
| `pos_action` | `float32[6]` | 当前帧实际执行的六关节绝对控制目标，弧度 |
| `observation.eef_state` | `float32[7]` | 机器人 base 坐标系下的 TCP 绝对位姿 `[x,y,z,roll,pitch,yaw,gripper]`，由观测关节 FK 得到 |
| `eef_action` | `float32[7]` | 机器人 base 坐标系下的 TCP **绝对目标**位姿，同结构；由 `pos_action` 关节 FK 得到（不是增量） |

欧拉角为 RPY(extrinsic xyz)，`R = Rz(yaw)·Ry(pitch)·Rx(roll)`，取值 `[-π, π]`；
gripper 通道与关节第 6 维同值同单位（弧度）。列序即上表顺序，
`validate_dataset.py:EXPECTED_COLUMNS` 与之做精确元组比较。
| `timestamp` | `float32[1]` | `frame_index / 25` |
| `frame_index` | `int64[1]` | episode 内帧号 |
| `episode_index` | `int64[1]` | 成功 episode 编号 |
| `index` | `int64[1]` | 数据集全局帧号 |
| `task_index` | `int64[1]` | 指向 `meta/tasks.jsonl` 的语言指令 |

### 4.3 视频目录

每条成功 episode 必须同时产生：

```text
videos/chunk-000/observation.images.wrist/episode_<index>.mp4
videos/chunk-000/observation.images.left_rear/episode_<index>.mp4
videos/chunk-000/observation.images.right_rear/episode_<index>.mp4
videos/chunk-000/preview/episode_<index>.mp4
```

三路 MP4 必须来自同一批记录时刻，均为 25 FPS，帧数必须与对应 parquet 完全一致。preview
按“腕部 | 左后上方 | 右后上方”排列，只用于人工验收，不进入训练。

### 4.4 元数据

数据集必须包含：

```text
meta/info.json
meta/episodes_stats.jsonl
meta/modality.json
meta/tasks.jsonl
meta/episodes.jsonl
meta/trials.jsonl
meta/collection_manifest.json
meta/expert_traces/
```

`info.json` 中 `total_videos = total_episodes × 3`。`episodes_stats.jsonl` 每集一行，必须分别包含三路图像统计，
不能复用旧双相机数据集的统计。

`meta/modality.json` 的视频部分固定为：

```json
{
  "video": {
    "wrist": {
      "original_key": "observation.images.wrist"
    },
    "left_rear": {
      "original_key": "observation.images.left_rear"
    },
    "right_rear": {
      "original_key": "observation.images.right_rear"
    }
  }
}
```

state、action、EEF 和语言 annotation 沿用当前已由 starVLA loader 验证的定义。

## 5. 正式采集前的代码改造

当前仿真已经能渲染三路相机，但采集端仍使用 legacy `StepRecord` 的单个 `overhead_image` 槽位，
右后上方画面尚未进入数据集。因此在完成本节前禁止开始新 smoke 或正式采集。

| 改造项 | 要求 | 验证方式 |
| --- | --- | --- |
| v2 `StepRecord` | 显式包含 wrist、left_rear、right_rear 三张图 | 构造记录时静态类型和单测通过 |
| `DatasetStepRecorder` | 从同一 `MjData` 状态捕获三路图像 | 单帧像素检查 + 时间索引一致 |
| v2 LeRobot writer | 写三路目录、feature、stats、modality，`total_videos×3` | 1 条临时 episode 结构检查 |
| preview | 三画面固定顺序 | 人工查看文字标签与画面方向 |
| 动态 instruction | 由 `SceneSpec` 唯一生成，不从 CLI 手填 | trial、tasks.jsonl、parquet 交叉检查 |
| 颜色 | 资产色表和场景采样改为红 / 黄 / 蓝 | 三相机渲染人工验收 |
| 数据校验器 | 检查三路文件、帧数、非重复、指令和场景一致性 | 对故意缺一路/交换一路的数据能报错 |
| preview contact sheet | 一页同时展示三路关键帧 | pilot 全量人工复核 |
| starVLA 数据注册 | 新增三路 `video_keys` 和独立 data mixture | loader 单样本 `len(image)==3` |
| 闭环 eval | 按同一顺序向 policy server 发送三图 | server 请求探针记录顺序 |

`so101-nexus/data_collection/` 是 v1 legacy，只读。三相机 writer 应在 `tasks/common/recorder.py`
落地，不能直接扩展 legacy PickLift writer。

## 6. 颜色与语言指令

### 6.1 固定词汇

| 场景实体 | 英文描述模板 |
| --- | --- |
| 立方体 | `small {color} cube` |
| 长方体 | `medium {color} rectangular block` |
| L 形块 | `large {color} L-shaped block` |
| 中盒 | `medium {color} box` |
| 大盒 | `large {color} box` |

颜色词固定使用 `red`、`yellow`、`blue`，不引入同义词或随机改写。

### 6.2 指令模板

单物块示例：

```text
Place the small red cube into the large blue box
```

三物块示例：

```text
Place the large blue L-shaped block, the medium yellow rectangular block, and the small red cube into the large red box
```

指令本体不带句号，训练配置统一包装为：

```yaml
CoT_prompt: "Your task is {instruction}."
```

物块列举顺序必须与专家顺序一致。每条成功 episode 的 `trial.task_description`、
`tasks.jsonl` 和 parquet `task_index` 必须指向完全相同的字符串。

本任务始终要求把所有物块放入唯一盒子，颜色、大小和形状描述主要用于完整记录场景语义；它们
不能单独证明模型学会了语言 grounding。需要验证语言 grounding 时，应另建“只抓指定物块”或
“多个目标盒”的反事实任务，不在本次采集中额外扩展。

## 7. 504 条正式集分布

### 7.1 精确分类配额

| 物块数量 | 中盒 | 大盒 | 合计 |
| ---: | ---: | ---: | ---: |
| N=1 | 84 | 84 | 168 |
| N=2 | 84 | 84 | 168 |
| N=3 | 84 | 84 | 168 |
| 合计 | 252 | 252 | 504 |

形状和组合配额：

| 场景类型 | 每个盒型 | 两种盒型合计 |
| --- | ---: | ---: |
| N=1，L 形块 | 28 | 56 |
| N=1，长方体 | 28 | 56 |
| N=1，立方体 | 28 | 56 |
| N=2，L 形块 + 长方体 | 28 | 56 |
| N=2，L 形块 + 立方体 | 28 | 56 |
| N=2，长方体 + 立方体 | 28 | 56 |
| N=3，三种形状全部出现 | 84 | 168 |

### 7.2 颜色采样

盒子和每个物块分别从红、黄、蓝中独立均匀采样，允许：

- 多个物块同色；
- 物块与盒子同色；
- 同一形状在不同 episode 中使用不同颜色。

颜色不做“颜色 × 位置”或“颜色 × 形状”的联合精确配额。正式集完成后仅做审计：盒子颜色和
全部物块实例颜色应分别接近三等分；相对期望值偏差超过 10% 时检查随机采样逻辑，但不为凑精确
颜色数而筛选位置。

### 7.3 位置与轨迹随机化

位置全部由随机种子在当前 S2 安全包络内连续采样：

| 维度 | 规则 |
| --- | --- |
| 盒子中心 | `x∈[-0.020,0.020] m`，`y∈[0.335,0.340] m` 连续均匀采样 |
| 物块中心 | 围绕各形状已验证出生锚点独立扰动 `±8 mm` |
| 出生间距 | 物块之间、物块与盒子之间至少 `8 mm` 平面间隙 |
| 盒内目标 | 已验证槽位附近独立扰动 `±3 mm` |
| 目标边界 | 物块实体包围盒到盒口边界至少 `10 mm` |
| 目标间距 | 物块目标之间至少 `8 mm` |
| 机械臂初态 | 围绕当前已验证 `PARK` 使用既有逐关节小扰动 |
| 携带高度 | `112–120 mm` 连续采样 |
| 轨迹时长 | `1.00–1.06×` 连续采样 |

不建立左/中/右、四象限或固定网格配额。质量报告只记录位置范围、均值和分布图，用于发现采样器
失效或异常聚集，不把“位置精确平衡”作为通过门禁。

### 7.4 seed 隔离

建议使用互不重叠的 seed 段，并将实际扫描范围写入 manifest：

| 用途 | 起始 seed 建议 |
| --- | ---: |
| 三相机 smoke | 20000 |
| 三相机 pilot | 30000 |
| 504 条正式训练集 | 100000 |
| train-seen eval | 从正式集 manifest 中抽取 |
| held-out eval | 900000 |

分类 quota 可以筛选 seed；位置仍使用被选 seed 的连续随机结果，不根据位置再次筛选。

## 8. 分阶段执行计划

### 8.1 阶段 A：代码与结构单测

完成第 5 节全部改造后执行：

1. 公共三相机渲染测试：键集合、分辨率、dtype、左右非重复。
2. writer 临时单 episode 测试：三个视频键、三份 stats、`total_videos=3`。
3. 缺失右路、交换左右路、错误 instruction 的负向校验测试。
4. starVLA 数据注册发现测试。

通过标准：相关单元测试全部通过，且没有修改 v1 legacy 数据格式。

### 8.2 阶段 B：无图专家稳定性探针

相机不改变物理轨迹，但正式采集前仍对最终代码运行 60–100 个连续 seed：

- 不渲染视频；
- 保留完整场景、颜色、目标和初态随机化；
- 汇总每个失败原因和形状组合。

通过标准：最低成功率 95%，目标为连续 seed 全部成功。任何系统性形状失败必须先修复专家，不能
依赖正式采集时跳过大量失败 seed。

### 8.3 阶段 C：三相机 smoke，6 条

覆盖六个 `(N, 盒型)`：

| episode 类型 | 中盒 | 大盒 |
| --- | --- | --- |
| N=1 | 1 | 1 |
| N=2 | 1 | 1 |
| N=3 | 1 | 1 |

smoke 必须完整保存 preview，并逐条验证：

1. 三路 MP4 存在且帧数与 parquet 相等；
2. 三画面顺序和左右方向正确；
3. 黄色在三路图像中无明显过曝或接近白色；
4. 动态指令与画面中的颜色、大小、形状和盒子一致；
5. starVLA loader 返回三张 `224×224 RGB` 图、`state=(1,6)`、`action=(8,6)`；
6. loader 图像顺序为 wrist、left、right。

完成改造后，服务器采集命令形式如下：

```bash
MUJOCO_GL=egl uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco \
  python tasks/desk_place_all/expert/collect.py \
  --episodes 6 \
  --max-attempts 12 \
  --seed 20000 \
  --stratified \
  --output-dir datasets/desk_place_all_lerobot_v2_tricam_smoke_<YYYYMMDD>
```

### 8.4 阶段 D：三相机 pilot，36 条

pilot 配额：

- N=1/2/3 各 12 条；
- 中盒 / 大盒各 18 条；
- 每个 `(N, 盒型)` 6 条；
- N=1 每种单形状 4 条；
- N=2 每种双形状组合 4 条；
- N=3 共 12 条。

采集命令形式：

```bash
MUJOCO_GL=egl uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco \
  python tasks/desk_place_all/expert/collect.py \
  --episodes 36 \
  --max-attempts 44 \
  --seed 30000 \
  --stratified \
  --output-dir datasets/desk_place_all_lerobot_v2_tricam_pilot_<YYYYMMDD>
```

pilot 必须人工检查全部 36 条 preview。关键帧至少覆盖初态、每次接近、夹爪闭合、抬升、越盒壁、
释放和最终状态。需要确认：

- 初态下左右第三视角均能看到全部物块和完整盒口；
- 抓取接触时，腕部或至少一个第三视角没有被机械臂完全遮挡；
- 放置和释放阶段至少一个第三视角清楚看到物块与盒口关系；
- 左右视角互补且没有镜像、裁切、交换或重复；
- 黄色物体和黄色盒子在不同空间位置都可稳定辨认；
- 每条 instruction 与场景逐字匹配。

pilot 不并入 504 条正式集。pilot 之后若修改任何相机参数、颜色、instruction、场景几何、专家
轨迹或数据 schema，必须重新采 pilot。

### 8.5 阶段 E：504 条正式集

只有 pilot 的自动门禁和人工验收全部通过后，才在服务器放量：

```bash
MUJOCO_GL=egl uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco \
  python tasks/desk_place_all/expert/collect.py \
  --episodes 504 \
  --max-attempts 560 \
  --seed 100000 \
  --stratified \
  --output-dir datasets/.desk_place_all_lerobot_v2_tricam_<YYYYMMDD>.partial
```

采集前必须检查两台服务器：

1. `ps -ef | grep train_starvla | grep -v grep`，确认不影响正在运行的训练；
2. `nvidia-smi`，选择当时空闲 GPU；
3. 确认 Mutagen 当前没有在另一台机器并发修改同一数据集目录；
4. 长任务后台运行并保存完整日志。

完成后先在 `.partial` 目录执行全部校验。只有质量报告通过、人工抽查通过、starVLA 全集 loader
通过，才原子发布为无前导点的正式数据集目录。不得用 `--overwrite` 覆盖已经通过验收的数据集。

## 9. 数据质量门禁

### 9.1 自动门禁

| 指标 | 要求 |
| --- | --- |
| 成功 episode | 正式集恰好 504 条 |
| 专家 attempt 成功率 | ≥95% |
| 分类配额 | 与第 7.1 节完全一致 |
| 三路视频完整率 | 100% |
| 视频 / parquet 帧数 | 每个 episode、每路完全一致 |
| 非有限 state/action | 0 |
| 最大相邻 action 跳变 | ≤`0.20 rad` |
| 最长 idle | ≤25 帧，即 1 秒 |
| EEF 位置 delta 重建误差 | ≤`1e-5 m` |
| 最终成功判据 | 所有保存 episode 均由 `scene.py` 权威判据确认成功 |
| 三相机重复流 | 0 |
| instruction / scene 不一致 | 0 |
| 关节单位 | 所有成功 trial 标记为 `radian` |
| manifest | 请求配额、实际配额和 episode seed 完整一致 |

### 9.2 人工门禁

smoke 和 pilot 全量观看；正式集至少按以下方式抽查：

- 首、中、尾各抽取 episode；
- 每个 `(N,盒型)` 至少抽查 3 条；
- 每种盒子颜色至少抽查 5 条；
- 每种物块形状与颜色至少抽查若干条；
- 所有自动校验产生的边界 episode 必须人工复核。

### 9.3 starVLA loader 门禁

smoke、pilot、正式集都必须实际加载，而不是只检查 JSON：

```text
len(sample["image"]) == 3
sample["image"][0] == wrist
sample["image"][1] == left_rear
sample["image"][2] == right_rear
sample["state"].shape == (1, 6)
sample["action"].shape == (8, 6)
sample["lang"] == 对应 SceneSpec 生成的详细指令
sample["robot_tag"] == "new_embodiment"
```

## 10. starVLA 训练接入计划

### 10.1 独立任务入口

新增：

```text
starVLA/examples/desk01_sim_qwenoft/
  README.md
  train_files/
    data_registry/data_config.py
    starvla_so101_desk_place_all.yaml
    run_so101_desk_place_all.sh
  eval_files/
    run_policy_server.sh
```

不得继续使用 `so101_picklift_red` 的 dataset mixture 或 run_id。

### 10.2 数据注册

新 `data_config.py` 固定为：

```python
video_keys = [
    "video.wrist",
    "video.left_rear",
    "video.right_rear",
]

state_keys = [
    "state.single_arm",
    "state.gripper",
]

action_keys = [
    "action.single_arm",
    "action.gripper",
]

language_keys = [
    "annotation.human.action.task_description",
]
```

建议注册名称：

```text
robot_type: so101_desk_place_all
data_mix: so101_desk_place_all_tricam
dataset: desk_place_all_lerobot_v2_tricam_<YYYYMMDD>
```

关节状态和动作仍是弧度绝对关节量，使用数据集自己的 min/max stats 归一化。不得复制 v1
data config 中关于 leader-units 的旧注释或换算逻辑。

### 10.3 训练 YAML 必须修改的字段

```yaml
run_id: so101_desk_place_all_<route>

framework:
  action_model:
    action_dim: 6
    state_dim: 6
    action_horizon: 8

datasets:
  vla_data:
    data_root_dir: ${DATA_ROOT_DIR}
    data_mix: so101_desk_place_all_tricam
    include_state: true
    action_type: abs_qpos
    CoT_prompt: "Your task is {instruction}."
    video_backend: torchvision_av
```

必须新建：

- 新 run_id；
- 新 checkpoint 目录；
- 新 dataset statistics；
- 新 `unnorm_key`；
- 与三相机数据对应的 policy server 配置。

不得复用旧双相机 pilot 的 stats、旧 PickLift stats 或旧 checkpoint 作为同一 run 的继续训练状态。
是否从通用预训练 VLM 初始化、使用 LoRA 还是全量微调，在开训前根据两台服务器的实时空闲 GPU
再确定。

### 10.4 batch、显存和训练量

三张图相对旧两张图会增加约 50% 的视觉输入 token，训练前必须运行 10–50 optimizer step 的
显存和吞吐探针。

若降低 `per_device_batch_size`，必须同时调整：

1. 训练 YAML 的 `trainer.gradient_accumulation_steps`；
2. 当前 run 实际加载的 DeepSpeed config 中的 `gradient_accumulation_steps`。

始终保持：

```text
per_device_batch_size × gradient_accumulation_steps × GPU 数量 = 64
```

按旧 pilot 平均每条约 319 帧估算，504 条约有 16.1 万个训练 step。effective batch=64 时：

| 训练覆盖量 | 约 optimizer 更新数 |
| ---: | ---: |
| 1 epoch | 2510 |
| 8 epochs | 20100 |
| 12 epochs | 30100 |
| 16 epochs | 40200 |

最终训练量按真实 optimizer 更新数决定，不能直接照搬旧配置中的标称 `max_train_steps`。

### 10.5 训练前探针

1. 从 N=1/2/3 各取一个样本，验证三图顺序、state、action 和语言。
2. 跑短训练，确认 loss 为有限值并持续下降。
3. 打印或断言 processor 实际收到三张图，避免第三路虽然存在于数据集但未进入模型。
4. 用新 stats 做一次 action 归一化 → 反归一化往返探针，确认恢复结果仍为弧度。
5. 保存临时 checkpoint，并由 policy server 实际加载一次。

## 11. 闭环 eval 接入计划

`desk_place_all` 的 eval 必须 import 与采集相同的 `scene.py::make_env()`、场景采样和 instruction
生成函数。向 policy server 发送：

```python
example = {
    "image": [
        wrist,
        left_rear,
        right_rear,
    ],
    "lang": scene_instruction,
    "state": normalized_qpos,
}
```

闭环评测分为：

| 模式 | seed | 目的 |
| --- | --- | --- |
| train-seen | 从正式 manifest 抽取 | 判断训练场景能否闭环复现 |
| held-out | 独立 seed 段 | 判断同分布新位置、新颜色组合的泛化 |

每个 episode 均写入 `results.jsonl`，最终写 `summary.json`。结果至少记录 seed、完整 SceneSpec、
instruction、成功与否、完成步数、逐物块最终指标、视频路径、run_id 和 checkpoint 标识。成功和失败
视频分目录保存。

policy server 的输入图像顺序必须与训练 `video_keys` 顺序相同。任何左右交换都视为不同观测分布，
不能通过在 eval 中镜像图像补救。

## 12. 资源估算

根据旧 30 条 pilot 的 9568 帧估算：

- 504 条正式集约 16.1 万条 parquet 记录；
- 三路相机合计约 48.2 万个编码视频帧；
- 含 preview 的数据集预计约 1.2–1.5 GB；
- 三路渲染相对旧两路会增加采集耗时；
- 训练显存和单步时间必须以短训练探针实测，不能只按相机数量线性推断。

## 13. Go / No-Go 清单

### 13.1 允许采 smoke

- [x] 三路 `StepRecord` 和 writer 已完成；
- [x] 三路 `modality.json` 已完成；
- [x] 红 / 黄 / 蓝和动态 instruction 已完成；
- [x] 三路结构与负向测试通过；
- [x] 无图专家稳定性探针通过（seed 20000–20059，60/60）。

### 13.2 允许采 pilot

- [x] 6 条 smoke 全部成功；
- [x] 三路 MP4、parquet、stats、tasks、manifest 全部通过；
- [x] starVLA smoke loader 返回三张图；
- [ ] smoke preview 人工验收通过。

### 13.3 允许采 504 条正式集

- [x] 36 条 pilot 自动门禁全部通过；
- [ ] 36 条 preview 全量人工验收通过；
- [ ] pilot starVLA loader 和短训练探针通过（loader 已通过，短训练待正式采集前执行）；
- [ ] pilot 后未修改相机、场景、颜色、instruction、专家或 schema；
- [ ] 服务器训练进程、GPU 和 Mutagen 状态已检查。

### 13.4 允许正式训练

- [x] 504 条正式成功轨迹完成；
- [x] 正式质量报告通过；
- [x] 正式集三图 loader 覆盖全部 504 条轨迹；
- [ ] 正式集抽样视频人工验收并原子发布；
- [ ] 新 data registry、mixture、YAML 和 run_id 已完成；
- [ ] batch / 梯度累积 / DeepSpeed 探针确认 effective batch=64；
- [ ] policy server 能加载测试 checkpoint。

## 14. 归档要求

完成每一阶段后更新 `tasks/desk_place_all/README.md` 和 `tasks/README.md` 状态看板，记录：

- 数据集目录和 seed 范围；
- 成功 / 失败 attempt 数量；
- 三相机质量检查结果；
- 分类与颜色分布；
- loader 和短训练探针结果；
- 正式训练 run_id；
- train-seen / held-out 闭环结果索引。

数据集和视频不进 git；计划书、任务卡、质量结论、`results.jsonl` 和 `summary.json` 进入 git。

## 15. 白色机械臂视觉版本变更

2026-07-17，黄色机械臂三相机 pilot 完成人工验收后，机械臂主体视觉材质改为中性白
`rgba="0.92 0.92 0.92 1"`，黑色舵机和物理参数不变。由于该变更会改变三路图像观测分布，
第 8.4 节的重新采 pilot 规则生效，黄色版本不得直接放行正式采集。

白色版本使用独立目录：

```text
datasets/desk_place_all_lerobot_v2_tricam_white_smoke_20260717
datasets/desk_place_all_lerobot_v2_tricam_white_pilot_20260717
datasets/desk_place_all_lerobot_v2_tricam_white_20260717
```

白色版本门禁：

- [x] 机械臂材质编译与三相机实渲染测试通过；
- [x] 6 条 white smoke 自动门禁通过：`6/6` attempt 成功，共 1936 帧；
- [x] 用户确认白色仅为渲染属性变更，并批准本轮复用黄色 pilot 验收结论、跳过 white pilot；
- [x] 504 条 white 正式集已在 87 服务器 GPU 7 启动，PID 为 `2249889`；
- [x] 504 条 white 正式成功轨迹完成并通过自动质量门禁与全轨迹 loader；
- [ ] 用户完成人工抽样视频验收后原子发布正式目录。

上述跳过 white pilot 是 2026-07-17 经用户明确批准的本轮一次性例外，不改变第 8.4 节对后续
相机、颜色、instruction、场景几何、专家轨迹或数据 schema 变更的默认重新验收规则。正式集写入
`datasets/.desk_place_all_lerobot_v2_tricam_white_20260717.partial`，完整日志写入
`datasets/.desk_place_all_lerobot_v2_tricam_white_20260717.collect.log`。

## 16. 白色正式集验收结果（2026-07-18）

- 采集结果：`504/505` attempt 成功，唯一失败为 attempt 158、seed `100157` 的
  `expert_rollout_failed`；成功 seed 范围为 `100000–100617`，共 160771 帧。
- 精确配额：`N=1/2/3` 各 168 条，中盒 / 大盒各 252 条，六个 `(N,盒型)` 各 84 条；
  N=1 三种形状、N=2 三种形状组合各 56 条，N=3 为 168 条。
- 自动质量报告：`pass=true`、无 errors；最大 action 跳变 `0.1720 rad`，最长 idle 18 帧，EEF
  位置 delta 重建误差为 0，训练视频和 preview 均无帧数错误，三路相机均无重复。
- starVLA loader：全部 504 条轨迹各实际解码一个三相机样本；N=1/2/3 代表样本的三图顺序、
  `224×224 RGB`、`state=(1,6)`、`action=(8,6)`、动态语言和 `robot_tag` 均通过。
- 人工抽查：`meta/formal_review_selection.json` 选出 20 条，覆盖首中尾、信号与长度边界、六个
  `(N,盒型)`、三种盒色和九种“形状×颜色”；`meta/preview_contact_sheets/` 生成 5 页，每条取
  8 个关键时间点。等待用户人工验收，验收前保持 `.partial`，不得进入正式训练。
