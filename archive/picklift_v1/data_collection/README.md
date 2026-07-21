# SO101 PickLift 数据采集

这个目录放的是个人数据采集系统，不属于 `examples/` 里的官方示例代码。当前目标很窄：在 MuJoCo 的 `MuJoCoPickLift-v1` 基础夹取任务上，用 scripted expert 自动采集成功轨迹，并把每次尝试的物体位置、机器人参数、移动规则和最终结果记录下来，方便后续分析和扩展。

## 目录结构

```text
data_collection/
  collect_picklift_dataset.py      # CLI 入口，只负责参数解析、校验和主循环
  picklift_collection/
    config.py                      # 数据结构：物体位置、移动规则、机器人参数、trial、step record
    env.py                         # MuJoCo PickLift 环境构造
    expert.py                      # scripted expert、IK、夹爪单位转换、辅助夹取
    rollout.py                     # 执行一次采集尝试，返回成功标记、轨迹记录、trial 信息
    writer.py                      # LeRobot v2.0 标准 parquet/video/meta writer
```

## 各部分职责

`collect_picklift_dataset.py`

这是命令行入口。它不实现具体采集逻辑，只做：

- 解析 CLI 参数
- 校验参数范围
- 根据 `--episodes` / `--max-attempts` 循环采集
- 成功 episode 写入数据集
- 失败 attempt 写入 `meta/trials.jsonl`
- 可选将失败 episode 写入独立的 LeRobot 数据集

`picklift_collection/config.py`

这里定义采集系统的核心数据结构：

- `ObjectPlacement`：环境 reset 后物体实际 pose。
- `MotionRule`：一个相对于物体的移动规则，比如到物体上方、下降、闭合夹爪、抬升。
- `RobotTrialConfig`：一次尝试里的机器人参数，比如是否辅助夹取、夹爪开合比例、抓取 offset、接近 offset、抬升 offset。
- `TrialSpec`：一次尝试的完整配置，包含 seed、物体位置、机器人参数和移动规则。
- `StepRecord`：每一帧写入数据集和 trace 的记录。

`picklift_collection/env.py`

负责创建 `MuJoCoPickLift-v1` 环境。当前固定使用：

- 红色 cube
- wrist camera + overhead camera
- `pd_joint_pos` 控制模式
- 可配置物体 spawn 半径、spawn 角度、相机随机化、初始关节噪声

`picklift_collection/expert.py`

负责把 `MotionRule` 转成具体关节目标，并在 rollout 中提供动作。当前默认移动流程是：

```text
approach_above -> descend -> close_gripper -> lift -> success_hold
```

其中 `approach_above`、`descend`、`lift` 会用 IK 求解目标 grasp center；`close_gripper` 和 `success_hold` 复用上一阶段关节位姿，只改变或保持夹爪状态。

`picklift_collection/rollout.py`

负责执行一次 attempt：

1. 创建环境
2. 采样 `RobotTrialConfig`
3. reset 环境并读取物体位置
4. reset expert，生成 motion plan
5. 循环 env.step
6. 记录每帧 `StepRecord`
7. 返回 `(success, records, trial)`

`picklift_collection/writer.py`

负责落盘。成功 episode 会写：

- `data/chunk-000/episode_XXXXXX.parquet`
- `videos/chunk-000/observation.images.wrist/episode_XXXXXX.mp4`
- `videos/chunk-000/observation.images.overhead/episode_XXXXXX.mp4`
- `meta/expert_traces/episode_XXXXXX.json`
- `meta/episodes.jsonl`

每次 attempt，无论成功失败，都会写入：

- `meta/trials.jsonl`

`trials.jsonl` 是后续分析多样性和失败原因的关键文件。

## 快速使用

从仓库根目录运行：

```bash
uv run --package so101-nexus-mujoco python data_collection/collect_picklift_dataset.py \
  --episodes 10 \
  --max-attempts 50 \
  --debug-live-episodes 0 \
  --output-dir datasets/picklift_cube_lerobot_v2 \
  --save-failed-episodes \
  --failure-output-dir datasets-failure/picklift_cube_lerobot_v2 \
  --overwrite
```

参数含义：

- `--episodes`：需要保存的成功 episode 数量。
- `--max-attempts`：最多尝试多少次。失败 attempt 不写 episode，但会写 `trials.jsonl`。
- `--debug-live-episodes`：前多少个成功 episode 用 MuJoCo viewer 可视化。普通批量采集建议设为 `0`。
- `--output-dir`：输出数据集目录。
- `--save-failed-episodes`：将失败轨迹完整保存到独立数据集；默认关闭。
- `--failure-output-dir`：失败数据集目录，默认 `datasets-failure/picklift_cube_lerobot_v2`。
- `--overwrite`：如果输出目录已存在，先清空再写；启用失败保存时也会清空失败目录。

失败数据集包含 parquet、双路视频、preview、expert trace 和 metadata，但它不应直接混入
成功示范的 BC 训练集。主数据集的 `meta/trials.jsonl` 仍记录全部成功和失败 attempt。

## 常用参数

物体随机范围：

```bash
--spawn-min-radius 0.08
--spawn-max-radius 0.18
--spawn-angle-half-range-deg 120
```

这些参数控制物体出现在机器人前方的极坐标扇区内。当前还没有单独的 reachability checker，所以推荐先保持保守范围。

机器人和抓取参数：

```bash
--robot-init-qpos-noise 0.0
--wrist-roll-rad-min 2.04
--wrist-roll-rad-max 2.24
--open-gripper-percent-min 35
--open-gripper-percent-max 45
--closed-gripper-percent-min 5
--closed-gripper-percent-max 12
--grasp-z-offset-min -0.002
--grasp-z-offset-max 0.006
--approach-z-offset-min 0.055
--approach-z-offset-max 0.075
--lift-z-offset-min 0.100
--lift-z-offset-max 0.130
```

相机随机化：

```bash
--no-camera-randomization
```

加上这个参数后，wrist camera 的 FOV、pitch 和位置噪声会固定，便于调试。

物理成功模式：

```bash
--strict-physics
```

默认会启用 assisted grasp，因为当前小 cube 和 SO101 gripper 的严格物理抓取成功率不稳定。加上 `--strict-physics` 后会关闭辅助夹取，更接近真实物理，但可能采不到足够成功轨迹。

## 输出内容

输出目录大致如下：

```text
datasets/picklift_cube_lerobot_v2/
  data/chunk-000/
    episode_000000.parquet
  videos/chunk-000/
    observation.images.wrist/
      episode_000000.mp4
    observation.images.overhead/
      episode_000000.mp4
    preview/
      episode_000000.mp4
  meta/
    info.json
    stats.json
    modality.json
    tasks.jsonl
    episodes.jsonl
    trials.jsonl
    expert_traces/
      episode_000000.json
```

数据集是标准 **LeRobot v2.0**（`info.json` 的 `codebase_version: v2.0`）。`info.json` 含完整字段
（`total_frames/total_tasks/total_videos/total_chunks/chunks_size/splits/data_path/video_path/features`），
`stats.json` 含每个 feature 的全局 `mean/std/min/max/count`（图像统计为逐通道、形状 `(C,1,1)`，按
`[0,1]` 归一化像素计算）。

`parquet` 列分两类。**标准 LeRobot v2.0 列**（训练直接使用）：

- `observation.state`
- `action`
- `timestamp`
- `frame_index`
- `episode_index`
- `index`（跨整个数据集递增的全局帧号）
- `task_index`

**非标准扩展列**（自定义，HuggingFace `LeRobotDataset` 会当作额外 feature；GR00T/starVLA 经
`modality.json` 的 `original_key` 显式引用）：

- `observation.state.eef`（绝对末端位姿,7 维 `[x,y,z,qw,qx,qy,qz]`,米 + 四元数,世界系）
- `action.eef`（相邻帧末端**增量**,7 维 `[dx,dy,dz,dqw,dqx,dqy,dqz]`,delta 四元数已规范化 `qw≥0`,**首帧**为单位 delta）

> 命名说明:`observation.state.eef`/`action.eef` **不是** LeRobot 标准列(标准只有单一 `observation.state`/`action`),
> 是本仓库的扩展。它们不破坏标准工具加载(只是多了两个 feature),但跨工具链复用时需知道它们非标准。
>
> 关节动作与 EEF 动作是**同一段轨迹的两套表示**,逐帧对齐(含动作时序)。因 obs/pose 在
> `env.step` **之后**记录,`action[t]` 是「到达第 t 帧」的命令,故 `action.eef[t] = pose[t-1]→pose[t]`
> (到达当前帧的增量,首帧单位 delta),与关节 `action` 同语义。EEF 为笛卡尔空间,
> **不套关节那套 [-100,100] 归一化**;`stats.json` 已包含它们的统计量(供标准工具使用)。
> 训练时策略只学习一个 `action` 字段——存两套是为了将来可切换关节策略或 EEF 策略,
> 而非同一策略同时输出两套。`action.eef` 不含夹爪(夹爪命令在关节 `action`/`observation.state` 里)。

> 逐帧 `success` 不进 parquet（保持严格标准 v2.0），它保留在 `meta/expert_traces/` 里供调试查看。
> `meta/stats.json` 供标准 LeRobot/HuggingFace 工具链使用。注意 **starVLA/GR00T 不读它**——
> 它会从 parquet 现算并缓存到自己的 `meta/stats_gr00t.json`(可删,会重建)。

`meta/modality.json` 是 GR00T/starVLA 专有的模态切分文件（标准 v2.0 之外的扩展），把 joint 和 EEF
两套表示都定义好:`state`/`action` 各含 `single_arm`(0–5)、`gripper`(5–6),以及通过 `original_key`
指向 `observation.state.eef`/`action.eef` 的 `eef_position`(0–3)、`eef_rotation`(3–7);`video` 映射
两路相机,`annotation.human.action.task_description` 通过 `original_key: task_index` 复用标准 `task_index`
列关联 `tasks.jsonl`(避免在 parquet 里再materialize一份注释列)。EEF 朝向(四元数 wxyz)未声明
`rotation_type`,GR00T 当作普通浮点按 `stats.json` 归一化;如需 GR00T 的旋转感知变换,再按其四元数
约定补 `rotation_type`/`absolute`。
>
> ✅ 已用 starVLA `LeRobotSingleDataset` 实测验证(conda env `starVLA`):数据集成功加载(100 episodes /
> 25373 steps);`get_state_or_action` 通过 `original_key` 读到独立的 `observation.state.eef`/`action.eef`
> 列并按 `[start:end]` 切片(拼出的 13 维 action = joint 6 + eef 7,EEF 数值与 parquet 精确一致);
> `get_language` 通过 `original_key: task_index` 读 `task_index` 列并经 `tasks.jsonl` 解析出语言
> (实测返回 "Pick up the golf ball.")。注意:GR00T 用自己的 `meta/stats_gr00t.json`(从 parquet 现算并缓存),
> 不读本仓库的 `meta/stats.json`(后者供 HuggingFace LeRobot 等标准工具使用)。

`expert_traces` 保存每帧调试信息：

- stage
- tcp position
- cube position
- grasp state
- lift height
- env success
- effective success
- 是否使用 assisted grasp

`trials.jsonl` 保存每次尝试的 episode-level 信息：

- attempt index
- seed
- 物体初始 pose
- 机器人采样参数
- motion rules
- 是否成功
- 最终 lift height / grasp state / success

## macOS 可视化注意事项

如果 `--debug-live-episodes > 0`，macOS 上需要用 `mjpython` 启动 MuJoCo viewer：

```bash
uv run --package so101-nexus-mujoco mjpython data_collection/collect_picklift_dataset.py \
  --episodes 1 \
  --debug-live-episodes 1 \
  --output-dir datasets/debug_picklift \
  --overwrite
```

批量采集时建议：

```bash
--debug-live-episodes 0
```

## 完整参数手册

下面按功能域分组解释所有可配置参数，包括它们的物理含义、采样方式、当前默认值，以及调到什么范围会产生不同行为。

---

### 一、采集控制参数

这些参数决定"采集多少、怎么循环"，不涉及运动细节。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--episodes` | int | 100 | 需要保存的**成功** episode 数量。采集器会持续生成 attempt，直到成功数达到此值。 |
| `--max-attempts` | int | 500 | 最多尝试次数（含失败）。必须 ≥ episodes。如果一直失败，采集器在达到此值后报错退出，而不是无限重试。 |
| `--max-steps` | int | 300 | 每次 attempt 的最大环境控制步数。PickLift 每步推进 0.02 秒物理时间；`--fps` 只定义数据集时间戳和视频编码速率。各非 lift 阶段会先占用固定步数，**lift 阶段在剩余步数内最多使用基础 20 步**。减小此值可能挤压 lift 时间。 |
| `--fps` | int | 20 | 数据集时间戳和视频编码帧率；不改变环境每个控制步推进 0.02 秒的物理时钟。 |
| `--seed` | int | 1 | 随机种子起点。第 N 次 attempt 使用 `seed = --seed + N`。不同 `--seed` 值会产生不同的物体位置和参数采样序列。 |
| `--debug-live-episodes` | int | 3 | 前 N 个成功 episode 用 MuJoCo viewer 实时渲染。设为 0 关闭可视化（头显模式/批量采集）。设太大无意义，因为 viewer 是阻塞渲染的。 |
| `--overwrite` | flag | false | 如果 `--output-dir` 已存在，先删除再重建。不加此 flag 且目录非空时，writer 会直接报错退出。 |
| `--output-dir` | path | `datasets/picklift_cube_lerobot_v2` | 输出数据集根目录。最终产出见"输出内容"一节。 |
| `--no-preview-videos` | flag | false | 跳过合成 preview 视频（双画面合成帧），节省磁盘 IO。正式数据集一般不需要 preview。 |

---

### 二、物体放置参数

这些参数控制物体（红色 cube）在每次 reset 时出现在机械臂前方的什么位置。环境使用**极坐标**放置：在机器人前方半径和角度扇区内随机采样。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--spawn-min-radius` | float | 0.08 | 物体到机器人基座的**最小水平距离**（米）。太近（< 0.06）会导致机械臂关节角过大，IK 可能解不到。 |
| `--spawn-max-radius` | float | 0.18 | 物体到机器人基座的**最大水平距离**（米）。太远（> 0.25）物体超出工作空间，机械臂够不到。当前推荐保持在 0.12–0.20 之间。 |
| `--spawn-angle-half-range-deg` | float | 120.0 | 物体放置扇区的**半角**（度）。0° = 机器人正前方。设 120° 意味着物体出现在前方 ±120° 扇形内。设 0° 则所有物体都在正前方一条线上。 |

物体实际 (X, Y) 坐标计算逻辑：

1. 随机角度：在 `[-half_range_deg, +half_range_deg]` 中采样
2. 随机半径：在 `[min_radius, max_radius]` 中采样
3. `x = radius * cos(angle)`, `y = radius * sin(angle)`
4. Z（高度）由环境根据桌面高度和物体大小自动设定

结合这三个参数，你可以控制物体的空间分布范围。例如：

```bash
# 窄前方扇区，适合严格物理模式（物体更容易抓）
--spawn-min-radius 0.08 --spawn-max-radius 0.14 --spawn-angle-half-range-deg 45

# 宽扇区全覆盖，适合多样性采集
--spawn-min-radius 0.10 --spawn-max-radius 0.20 --spawn-angle-half-range-deg 120
```

---

### 三、相机随机化参数

控制 wrist camera（腕部相机）的视场角、俯仰角和位置噪声。**overhead camera 目前不做随机化**。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--no-camera-randomization` | flag | false | 加上后：FOV 固定 75°、pitch 固定 -20°、位置噪声全部归零。调试时推荐开启，确保视觉输出可复现。 |
| `--wrist-camera-fov-min-deg` | float | 65.0 | 腕部相机**视场角（FOV）**采样下限（度）。每次 reset 会在 [min, max] 中采样。FOV 越大看到的场景越广但物体越小。 |
| `--wrist-camera-fov-max-deg` | float | 85.0 | 腕部相机 FOV 采样上限（度）。 |
| `--wrist-camera-pitch-min-deg` | float | -30.0 | 腕部相机**俯仰角**采样下限（度）。负值 = 向下看。更负 = 更俯视物体顶部；更接近 0 = 更平视物体侧面。 |
| `--wrist-camera-pitch-max-deg` | float | -12.0 | 腕部相机俯仰角采样上限（度）。 |
| `--wrist-camera-pos-x-noise` | float | 0.006 | 腕部相机在 X 方向的位置噪声（米）。采样范围是 `[-noise, +noise]`，加到相机世界坐标上。模拟相机支架的安装误差。 |
| `--wrist-camera-pos-y-noise` | float | 0.010 | 腕部相机 Y 方向位置噪声（米）。 |
| `--wrist-camera-pos-z-noise` | float | 0.010 | 腕部相机 Z 方向位置噪声（米）。 |

相机参数影响的是**视觉观测的多样性**，与抓取策略无关。但是对后续训练行为克隆模型有重要意义——如果训练数据全部用固定 FOV/pitch 采集，模型在真实相机中可能泛化不良。

---

### 四、机械臂初始状态参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--robot-init-qpos-noise` | float | 0.0 | 环境 reset 后，每个关节在默认角度上叠加的**均匀噪声范围**（弧度）。采样范围是 `[-noise, +noise]`。设为 0 则机械臂始终从相同的默认姿态出发。增大此值（如 0.15 ≈ 8.6°）会让机械臂从不同的初始姿态开始，增加相机视角多样性。注意：噪声太大可能导致初始 IK 迭代次数增加或不收敛。 |


当随机初始化过强时，某些状态会因为夹爪卡在桌面而卡住不动，
检测恢复：初始化，夹爪中心位置过低（低于0.02m），重新恢复到默认的安全初始化状态。

---

### 五、腕部 roll 和夹爪参数

这些是抓取策略的**核心参数**，每次 attempt 都会在指定范围内随机采样。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--wrist-roll-rad-min` | float | 2.04 | wrist roll 关节（第 5 个关节）采样下限（弧度）。wrist roll 控制夹爪的**旋转方向**——对于立方体，不同 roll 值意味着从不同角度抓取。注意：纯位置 IK 解不出 roll 角度，代码用阻尼力（`expert.py:296`）把 roll 逐步拉向目标值。 |
| `--wrist-roll-rad-max` | float | 2.24 | wrist roll 采样上限（弧度）。默认范围 [2.04, 2.24] 约等 [117°, 128°]，这是一个较窄的范围，保证夹爪大致朝下。 |
| `--open-gripper-percent-min` | float | 35.0 | 夹爪**张开**时的位置百分比下限。百分比 = 夹爪当前位置在 action space 中的相对位置（0% = 完全关闭，100% = 完全张开）。这个值控制打开后手指间距；每次 attempt 会随机选择起步先开或 descend 前再开。如果 reset 后初始开度已经在 `[min, max]` 内，则采用当前开度并跳过 `open_gripper` stage。太小则手指可能碰到物体，太大则抓取不稳定。 |
| `--open-gripper-percent-max` | float | 45.0 | 夹爪张开百分比上限。 |
| `--closed-gripper-percent-min` | float | 5.0 | 夹爪**闭合**时的位置百分比下限。5% 表示几乎完全闭合。对立方体太小可能导致手指穿透物体，太大则物体从指间滑落。 |
| `--closed-gripper-percent-max` | float | 12.0 | 夹爪闭合百分比上限。 |

---

### 六、抓取偏移参数（Z 方向）

这些是影响成功率最直接的参数。每次 attempt 在 [min, max] 中均匀采样一个 Z 偏移，用于计算 IK 目标位置。
方块的边长为0.025m，中心往两侧是0.0125m

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--grasp-z-offset-min` | float | -0.006 | **抓取阶段**物体中心的 Z 偏移下限（米）。负值 = 目标略低于物体中心。正值 = 目标在物体中心上方。 |
| `--grasp-z-offset-max` | float | 0.006 | 抓取 Z 偏移上限（米）。默认 [-0.006, 0.006] 意味着抓取中心在物体中心的上下波动表面附近很小范围内抖动。 |
| `--approach-z-offset-min` | float | 0.055 | **接近阶段**（approach_above）物体上方的 Z 偏移下限（米）。5.5cm 是有一定安全距离的高度。设太小可能让手指在接近时就碰到物体。 |
| `--approach-z-offset-max` | float | 0.075 | 接近阶段 Z 偏移上限（米）。7.5cm 是一个安全的悬停高度。设太大浪费帧数、过度抬起。 |
| `--lift-z-offset-min` | float | 0.100 | **抬升阶段**物体上方的 Z 偏移下限（米）。10cm = 成功抬起的标志性高度。注意：环境内部有 `lift_threshold=0.04`（4cm），超过此高度即判定 success。 |
| `--lift-z-offset-max` | float | 0.130 | 抬升阶段 Z 偏移上限（米）。 |

**关键理解**：当前所有偏移都是 `(0, 0, z_offset)`——只在 Z 方向有偏移，X/Y 始终为 0。这意味着：
- 接近方向永远是**物体正上方**
- 抓取方向永远是**垂直向下的**
- 抬升方向永远是**垂直向上的**

这保证了策略简单可靠，但也意味着所有成功轨迹的视觉模式几乎一样。

---

### 七、严格物理模式

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--strict-physics` | flag | false | **关闭 assisted grasp**。默认不加此 flag 时，expert 在 lift/success_hold 阶段会把物体位置直接瞬移到夹爪中心（`expert.py:194-208`），绕过 MuJoCo 物理模拟的抓取不稳定问题。开启后，抓取完全依赖物理摩擦力。 |

assisted grasp 的效果（`expert.py:210-216`）：
- 不开启：依赖 `env.success` 判定（抬升 > 4cm + 物体不掉落）
- 开启：额外 checksum —— 只要抬升高度 > 4cm，即使环境没标 success 也判定成功

---

### 八、内部硬编码参数（不可通过 CLI 修改，需要改代码）

这些参数埋在 `expert.py` 和 `config.py` 中，没有暴露为 CLI 参数，但调优抓取策略时需要知道它们。

#### 8.1 Maketion Rule 内 Stage Duration

位置：`config.py:170-205`，`RobotTrialConfig.motion_rules()`

| 阶段 | Duration（帧） | 可配置？ | 说明 |
|---|---|---|---|
| open_gripper | 12 | ❌ 硬编码 | 夹爪从当前开度平滑插值到目标开度。 |
| approach_above | 35 | ❌ 硬编码 | 接近物体上方。 |
| descend | 30 | ❌ 硬编码 | 下降到抓取位姿。 |
| close_gripper | 12 | ❌ 硬编码 | 平滑闭合，并允许 contact-stop 提前锁定。 |
| lift | `min(20, max_steps - non_lift_duration)` | ⚠️ 受 `--max-steps` 间接影响 | 默认保留 20 个控制步，剩余步数不足时会被挤压。 |
| success_hold | 2 | ❌ 硬编码 | 只保留 2 个末尾保持步，减少 BC 数据中的 idle 帧。 |

如果要调整阶段时长，需要修改 `config.py:172-205` 中的 `duration` 值。

#### 8.2 IK 求解参数

位置：`expert.py:256-306`，`_solve_ik()` 方法

| 参数 | 值 | 说明 |
|---|---|---|
| 外层迭代次数 | 4 | `_solve_grasp_center_ik()` 的外层循环次数。每次循环：算 TCP→grasp_center 偏移 + 解 IK。4 轮通常足够收敛。 |
| 内层迭代次数 | 160 | `_solve_ik()` 的 Jacobian 迭代最大次数。160 次非常大，一般几十次就收敛了。减到 60-80 可以提速，但边缘位置可能需要更多迭代。 |
| 收敛阈值 | 0.002m (2mm) | TCP 位置到目标位置的 L2 距离阈值。小于此值认为 IK 已收敛，提前退出迭代。 |
| 阻尼系数 `λ` | 0.08 | 阻尼最小二乘法的正则化系数。`λ²` 加到 `J·Jᵀ` 对角线上。`λ` 越大关节变化越保守（离奇异位形越安全），但收敛越慢。`λ` 太小会导致在奇异位形附近关节速度爆炸。 |
| roll 拉回系数 | 0.15 | `expert.py:296`：每轮 IK 迭代中 wrist roll 被拉向目标值的比例。`q[4] += 0.15 * (target_roll - q[4])`。太小则 roll 收敛慢，太大则影响位置精度。 |
| 关节限位 | 取 `env.action_space.low/high` | IK 解出的关节角会 clamp 到动作空间的合法范围内。 |

#### 8.3 环境内部参数

位置：`env.py:52-64`，`PickConfig` 初始化

| 参数 | 值 | 说明 |
|---|---|---|
| camera 分辨率 | 640×480 | wrist 和 overhead 相机固定分辨率。改这里会影响 parquet 中的图像尺寸和视频大小。 |
| 环境 wrist FOV 范围 | 85°-110° | `make_env()` 默认把 `WristCamera` 视角范围设为 85° 到 110°。 |
| wrist 相机默认 FOV | 110° / 110° | 采集脚本默认 `--wrist-camera-fov-min-deg` 与 `--wrist-camera-fov-max-deg` 都为 110。 |
| `--no-camera-randomization` FOV | 95° | 禁用相机随机化时，wrist 相机固定使用 95°。 |
| wrist 相机安装偏置 | `pos_y_center=0.06`, `pos_z_center=-0.025` | 采集环境里覆盖 `WristCamera` 默认安装中心。 |
| XML wrist 相机 `fovy` | 115 | 见 `packages/so101-nexus-core/.../so101_new_calib.xml` 中 `wrist_cam` 定义。 |
| `reset_settle_frames` | 2 | 环境 reset 后等待物理稳定的帧数。增大可让初始状态更稳定但采集变慢。 |
| `lift_threshold` | 0.04m | 环境判定 success 的抬升高度阈值。4cm 是物体离开桌面的最小距离。 |
| `grasp_force_threshold` | 0.05 | MuJoCo 判定 "物体被抓取" 的接触力阈值。和 assisted grasp 无关，是物理引擎内部的。 |
| `control_mode` | `pd_joint_pos` | 关节空间 PD 位置控制。环境根据 expert 发来的目标关节角，用内置 PD 控制器驱动。 |

#### 8.4 关键安全高度

位置：`config.py:173-178`

| 参数 | 值 | 说明 |
|---|---|---|
| `min_target_z` | 0.08m | approach_above 阶段的 Z 下限。即使物体放置高度异常，目标 Z 也不会低于 8cm。这是防止机械臂向桌面以下运动的安全措施。 |

---

## 参数调优建议

### 提高成功率（牺牲多样性）

```bash
--spawn-min-radius 0.08 --spawn-max-radius 0.12      # 物体更近
--spawn-angle-half-range-deg 45                        # 物体只在正前方
--grasp-z-offset-min -0.001 --grasp-z-offset-max -0.001 # 固定抓取高度
--approach-z-offset-min 0.06 --approach-z-offset-max 0.06
--lift-z-offset-min 0.12 --lift-z-offset-max 0.12
--open-gripper-percent-min 40 --open-gripper-percent-max 40
--closed-gripper-percent-min 5 --closed-gripper-percent-max 5
--robot-init-qpos-noise 0.0
--no-camera-randomization
```

### 提高多样性（牺牲成功率）

```bash
--spawn-min-radius 0.10 --spawn-max-radius 0.20      # 物体更分散
--spawn-angle-half-range-deg 120                      # 全扇区
--wrist-roll-rad-min 1.9 --wrist-roll-rad-max 2.4    # 更大 roll 范围
--open-gripper-percent-min 30 --open-gripper-percent-max 50
--closed-gripper-percent-min 3 --closed-gripper-percent-max 15
--grasp-z-offset-min -0.005 --grasp-z-offset-max 0.010
--approach-z-offset-min 0.04 --approach-z-offset-max 0.08
--lift-z-offset-min 0.08 --lift-z-offset-max 0.15
--robot-init-qpos-noise 0.1
--max-steps 300                                         # 给 lift 更多时间
```

### 严格物理探索

```bash
--strict-physics
--spawn-min-radius 0.08 --spawn-max-radius 0.14      # 保守范围
--spawn-angle-half-range-deg 45
--grasp-z-offset-min -0.003 --grasp-z-offset-max -0.001 # 更低抓取，增加接触
--closed-gripper-percent-min 3 --closed-gripper-percent-max 8
--max-attempts 2000                                    # 放更多尝试配额
```

---

## 后续扩展方向

当前版本先保证基础夹取任务能成功采集。后续可以逐步加：

1. `ReachabilityChecker`

   reset 后先检查物体位置和 motion rules 是否可达，不可达直接跳过并在 `trials.jsonl` 中记录 `reject_reason`。

2. 更多 `MotionRule`

   例如侧向接近、不同 lift 方向、不同 close_gripper 时机、不同 stage duration。

3. 多样性筛选

   按物体位置、抓取 offset、抬升高度、轨迹长度分桶，避免成功数据全部集中在最容易的位置和参数上。

4. 严格物理采集

   逐步减少 assisted grasp，分析哪些参数组合能在 strict physics 下稳定成功。
