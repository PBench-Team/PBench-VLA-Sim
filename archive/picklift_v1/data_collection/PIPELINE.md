# SO101 PickLift —— 数据 → 训练 → 闭环测试 全流程

本文件记录这份数据集从采集、格式校验、starVLA 训练，到接入 MuJoCo 仿真闭环评测的完整流程。
任务：**单物体（红 cube）单任务抓取抬升**。

```
采集(脚本专家)  ──►  LeRobot v2.0 数据集  ──►  格式/可加载性校验  ──►  starVLA 训练  ──►  policy server  ──►  MuJoCo 闭环评测
 collect_picklift     (本文件夹)           (实测 starVLA loader)  (Qwen3-VL-4B VLA)    (websocket)      (eval_closed_loop)
```

涉及两个仓库：
- **so101-nexus**（本仓库）：环境、采集、数据、闭环 eval client。
- **starVLA**（`/work/pengkun/starVLA`）：VLA 训练框架与 policy server。

---

## 1. 数据集格式（本文件夹内容）

标准 **LeRobot v2.0**（`meta/info.json` 的 `codebase_version: v2.0`），外加自定义 EEF 扩展列与 GR00T 模态文件。

```
picklift_cube_lerobot_v2/
├── data/chunk-000/episode_*.parquet      # 每帧训练数据
├── videos/chunk-000/
│   ├── observation.images.wrist/*.mp4     # 腕部相机（训练用）
│   ├── observation.images.overhead/*.mp4  # 俯视相机（训练用）
│   └── preview/*.mp4                       # 拼接预览（仅供人看）
└── meta/
    ├── info.json          # v2.0 完整 schema（features / splits / data_path / video_path ...）
    ├── stats.json         # 全局统计量（供 HuggingFace LeRobot 等标准工具；GR00T 不读它）
    ├── modality.json      # GR00T/starVLA 专有：state/action/video/annotation 模态切分
    ├── tasks.jsonl        # task_index → 语言指令
    ├── episodes.jsonl     # {episode_index, tasks, length}
    ├── trials.jsonl       # 每次尝试日志（含失败，辅助）
    ├── expert_traces/*.json   # 每帧脚本专家内部状态（辅助调试）
    └── stats_gr00t.json / steps_data_index.pkl   # GR00T 加载时自动生成的缓存（可删，会重建）
```

### parquet 列（11 个 feature）

| 类别 | 列 | 维度 | 单位 |
|---|---|---|---|
| 关节（训练主用） | `observation.state` / `action` | 6 / 6 | LeRobot 归一化 `[-100,100]`，夹爪 `[0,100]` |
| 末端 EEF（扩展，非标准） | `observation.state.eef`（绝对位姿） | 7 | 米 + 四元数(wxyz)，世界系 |
| 末端 EEF（扩展，非标准） | `action.eef`（相邻帧增量） | 7 | 米 + 四元数(wxyz)，`qw≥0` 规范化，**首帧**单位 delta |
| 视觉 | `observation.images.wrist` / `.overhead` | 480×640×3 | mp4 |
| 索引 | `timestamp/frame_index/episode_index/index/task_index` | 各 1 | — |

> 关节与 EEF 是**同一段轨迹的两套表示**。位姿/状态严格逐帧对齐；动作时序也对齐——
> 因 obs/pose 在 `env.step` **之后**记录，`action[t]` 是「到达第 t 帧」的命令，故 `action.eef[t]`
> 取 `pose[t-1]→pose[t]`（到达当前帧的增量），首帧为单位 delta，与关节 `action` 同语义。
> `observation.state.eef`/`action.eef` **不是** LeRobot 标准列，是本仓库扩展。
> v1 训练只用**关节动作**，EEF 留作后续可切换。

### modality.json（GR00T/starVLA 用）

- `state` / `action`：`single_arm`(0:5)、`gripper`(5:6)（默认列 `observation.state`/`action`）；
  `eef_position`(0:3)、`eef_rotation`(3:7) 通过 `original_key` 指向 `observation.state.eef`/`action.eef`。
- `video`：`wrist`/`overhead`。
- `annotation.human.action.task_description`：通过 `original_key: task_index` 复用标准 `task_index` 列 → `tasks.jsonl` 取语言。

---

## 2. 采集命令

红 cube 单物体（env 已改为仅红 cube），strict-physics（无 assist），fps=30：

```bash
MUJOCO_GL=egl nohup uv run --package so101-nexus-mujoco python data_collection/collect_picklift_dataset.py \
    --episodes 500 --max-attempts 5000 \
    --debug-live-episodes 0 --overwrite \
    --spawn-min-radius 0.08 --spawn-max-radius 0.18 --spawn-angle-half-range-deg 120.0 \
    --robot-init-qpos-noise 0.1 \
    --wrist-roll-rad-min -1.67 --wrist-roll-rad-max -1.47 \
    --open-gripper-percent-min 40 --open-gripper-percent-max 55 \
    --save-failed-episodes \
    --strict-physics --fps 30 > temp.log 2>&1 &
```

- 输出目录默认 `datasets/picklift_cube_lerobot_v2`（`--overwrite` 会覆盖旧数据）。
- `--save-failed-episodes` 会将失败轨迹完整保存到独立数据集，默认目录为
  `datasets-failure/picklift_cube_lerobot_v2`；可用 `--failure-output-dir` 修改。失败数据不要直接混入 BC 成功示范训练集。
- writer 在**采集全部结束时**才写 `info.json`/`tasks.jsonl`/`stats.json`/`modality.json`（`write_metadata()`）。
  中途 kill 会导致这些 meta 缺失 —— 需重新跑完。
- 进度可看 `temp.log` 或 `meta/trials.jsonl`（逐次尝试日志，含 success 字段）。
- 当前 rule 下脚本物理抓取成功率约 **43%**（500/1153 trials）。

---

## 3. 格式与可加载性校验

### 3.1 v2.0 结构自检（so101-nexus .venv）
- `info.json` 字段完整、`stats.json` 11 个 feature 的 `count == total_frames`、parquet `index` 全局连续、
  EEF 四元数单位范数 / delta 规范化 / `pos[t-1]+dpos[t]==pos[t]` 重建一致（首帧为单位 delta）。

### 3.2 starVLA loader 实测（已通过）
在 `starVLA` conda env 用真实 `LeRobotSingleDataset` 加载本数据集，结论：
- ✅ 数据集成功加载（100 episodes / 25373 steps 版本时实测；500 版同理）。
- ✅ `get_state_or_action` 经 `original_key` 读到独立的 `observation.state.eef`/`action.eef` 列再切片
  （拼出的 13 维 action = joint 6 + eef 7，EEF 数值与 parquet 精确一致）。
- ✅ `get_language` 经 `original_key: task_index` → `tasks.jsonl` 解析出语言（实测返回任务指令）。
- 注意：GR00T 用自己的 `meta/stats_gr00t.json`（从 parquet 现算并缓存），**不读** `meta/stats.json`。

---

## 4. 训练（starVLA，Qwen3-VL-4B VLA，单任务关节动作）

文件位于 starVLA：`examples/SO101PickLift/`（对照 `examples/LIBERO/` 范式）。

```
examples/SO101PickLift/train_files/
  data_registry/data_config.py   # SO101 DataConfig（embodiment=NEW_EMBODIMENT，action_dim=6）+ 注册
  starvla_so101.yaml             # 训练配置（action_dim=6/state_dim=6/action_horizon=8）
  run_so101_train.sh             # accelerate 启动脚本
```

启动（starVLA conda env，仓库根目录）：
```bash
cd /work/pengkun/starVLA
bash examples/SO101PickLift/train_files/run_so101_train.sh
# checkpoint -> playground/Checkpoints/<run_id>/
```

关键配置：`data_root_dir` 指向 `so101-nexus/datasets`（本数据集的父目录），`data_mix=so101_picklift_red`，
`framework.name=QwenOFT`（sh 命令行覆盖 yaml 中的 `QwenGR00T`），`action_model_type=MLP` head。

---

## 5. 闭环接入仿真（部署 + 评测）

两进程，websocket 解耦：模型只在 starVLA 环境跑，MuJoCo 只在 so101-nexus 环境跑。

```
[starVLA env] policy server (GPU)  ←─websocket─→  [so101-nexus env] eval client (MuJoCo)
              返回已反归一化 action                  dataset单位 → leader_action_to_sim_qpos → 弧度 → env.step
```

### 5.1 起 policy server（starVLA env）
```bash
cd /work/pengkun/starVLA
CKPT=playground/Checkpoints/<run_id>/final_model/pytorch_model.pt \
GPU_ID=3 PORT=10093 \
bash examples/SO101PickLift/eval_files/run_policy_server.sh
```

### 5.2 闭环评测（so101-nexus .venv）

两种评测模式，建议都跑：

- **Held-out seeds**：策略在训练分布**外**的表现，衡量泛化。
- **Train-seen seeds**：从训练集 `meta/trials.jsonl` 顺序读取**实际写入数据集的成功 seed**，复测策略在训练分布**内**的表现。用于回答"模型是否至少能在已见环境上完成任务"——是诊断 BC 失败时排除"分布漂移"或"训练数据 bug"的关键工具。

```bash
# (a) Held-out 复测
MUJOCO_GL=egl uv run python data_collection/eval_closed_loop.py \
    --starvla-dir /work/pengkun/starVLA \
    --host 127.0.0.1 --port 10093 \
    --episodes 50 --instruction "Pick up the red cube." \
    --unnorm-key new_embodiment \
    --robot-init-qpos-noise 0.0 \
    --video-dir eval_videos/<run_id>_heldout_<TS>

# (b) Train-seen 复测（读训练成功 episode 的 seed）
MUJOCO_GL=egl uv run python data_collection/eval_closed_loop.py \
    --starvla-dir /work/pengkun/starVLA \
    --host 127.0.0.1 --port 10093 \
    --episodes 50 --instruction "Pick up the red cube." \
    --unnorm-key new_embodiment \
    --robot-init-qpos-noise 0.1 \
    --train-trials-jsonl datasets/picklift_cube_lerobot_v2/meta/trials.jsonl \
    --train-success-only \
    --video-dir eval_videos/<run_id>_train_seen_<TS>
```

参数要点：
- `--unnorm-key new_embodiment`：server 握手 metadata 暴露的唯一可用 key（DataConfig 未注册 `embodiment_tag` → fallback `EmbodimentTag.NEW_EMBODIMENT`）。**client 必须传这个值**，否则反归一化错位。
- `--robot-init-qpos-noise`：held-out 用 `0.0` 干净；train-seen 必须 `0.1` 与采集时一致，才能精确还原 spawn 分布。
- `--train-trials-jsonl` + `--train-success-only`：顺序取 `success=true` 且有 `episode_index` 的 trial，即真正写入数据集、参与训练的成功轨迹。该模式复现训练 episode 的 reset seed + 采集随机化分布——**不是直接回放 parquet 动作，也不是强行设置 trial 里记录的物体 pose**。

**正确性关键**：client 用 `leader_action_to_sim_qpos` 把策略输出（dataset 单位）还原成仿真弧度，
它正是采集时 `qpos_rad_to_dataset_units` 的精确逆（unnormalize → ticks → 弧度），单位干净往返。

---

## 6. Frozen baseline 闭环实测（2026-06-17，0/50 baseline）

`steps_18000_pytorch_model.pt`（freeze-VLM 训练 20000 步的中间 ckpt）50 集闭环：

```
=== CLOSED-LOOP SUCCESS RATE: 0/50 (0.0%) ===
```

- 全 50 集 `lift_height=0.000`（连"碰到"都没有）
- 视频观察：机械臂**大幅乱动但完全不接近 cube** — 工程链路（握手 / chunk 流转 / 反归一化）全 OK，但视觉-动作映射学不到位
- 训练 loss 末段 mean 0.107（19k–20k），仍在下降但已显著放缓
- **铁证**：训练日志 `Parameters (in millions): 4503.434 Total, 65.618 Trainable` → 仅 **1.46% 参数可训**（仅 action_model MLP head），整个 Qwen3-VL-4B（vision encoder + LLM + projector）全部冻结
- 视频路径：`so101-nexus/eval_videos/closed_loop_steps18000_20260617_161200/failure/`

**诊断结论**：Qwen3-VL-4B 在自然图像上预训练，SO101 sim 是 OOD；冻结的视觉特征对 cube 位置 / 机械臂位姿基本无感 → action_model 拿到的是"对场景近乎盲"的特征，自然只能输出乱动。改进路径见 §7。

---

## 7. LoRA 解冻 VLM 路径

为打破"冻结视觉"天花板，给 `qwen_vl_interface` 注入 LoRA。

### 7.1 为什么不能在单卡上全量微调（核心实验经验）

A800 单卡 80 GB、bf16 训练 + AdamW + DeepSpeed ZeRO-2，4.5B 参数 (Qwen3-VL-4B) 全量微调的显存账：

| 组件 | 精度 | 大小 |
|---|---|---|
| 模型权重（前向用） | bf16 | ~9 GB |
| 梯度 | bf16 | ~9 GB |
| Master weights（fp32 副本，优化器更新用） | fp32 | ~18 GB |
| AdamW `exp_avg` (m) | fp32 | ~18 GB |
| AdamW `exp_avg_sq` (v) | fp32 | ~18 GB |
| **小计** | | **~72 GB** |
| + activations / workspace | | 几 GB |

实测 batch=16 OOM（`exp_avg_sq` 还差 16.5 GiB），**降 batch 到 8 仍 OOM** —— activations 才几 GB，瓶颈在常数级 optimizer states (~54 GB)，与 batch 无关。

**为什么需要 fp32 master weights**：bf16 只有 ~3 位有效十进制位，小更新（`lr * grad ≈ 1e-7`）在 bf16 中被截断为 0，参数不动。前向用 bf16 省显存/加速，参数累加必须在 fp32 master 上做（更新完再 cast 回 bf16 覆盖模型权重）。

**ZeRO-2 单卡为何不起作用**：ZeRO-2 设计是把 `master weights + m + v` 按 DP world size 分片到多卡。单卡 `world_size=1` ⇒ 分片因子 1 ⇒ 54 GB optimizer states 全压一卡。

**解法（两选一）**：
1. 多卡（≥2× A800 80G）让 ZeRO-2 真正分片
2. **LoRA**：冻结 4.5B 主干、训练 ~200M adapter ⇒ optimizer states 从 54 GB 掉到 ~2.4 GB ⇒ 单卡可跑

本流程选 LoRA。

### 7.2 代码 / 配置改动清单

| 文件 | 改动 |
|---|---|
| `starVLA` conda env | `pip install peft`（实测 0.19.1）|
| `starVLA/training/train_starvla.py` | 在 `main()` 内 `build_framework(cfg)` 之后、`setup_optimizer_and_scheduler` 之前注入 `get_peft_model(vla.qwen_vl_interface, lora_cfg)`（必须在 optimizer 构造前，否则 adapter 不在 param_groups 里）|
| `starVLA/training/trainer_utils/trainer_tools.py` | `build_param_lr_groups` 加 `p.requires_grad` filter |
| `examples/SO101PickLift/train_files/starvla_so101.yaml` | 新增 `trainer.lora_enable / lora_r / lora_alpha / lora_dropout`；`freeze_modules: ''`；`max_train_steps: 60000`；`save_interval: 10000` |
| `examples/SO101PickLift/train_files/run_so101_train.sh` | 命令行覆盖 `--trainer.freeze_modules ''`、batch=16、`CUDA_VISIBLE_DEVICES`、`run_id` |

### 7.3 当前训练参数

```
LoRA:        r=64  alpha=128  dropout=0.05
target:      q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
batch:       16   max_train_steps: 60000   save_interval: 10000
DeepSpeed:   ZeRO-2 | bf16
Trainable:   197.7M / 4635M  (4.27%)
显存:        ~36.5 GB（A800）/ ~36 GB（A40）
```

### 7.4 设计选择依据

- 只点 attention (q/k/v/o) → adapter ~24M，轻量适配
- **加上 MLP (gate/up/down) → adapter ~130M**，更接近全参微调容量上限，对 OOD 视觉场景适配更强
- r=64 / alpha=128（α = 2r）是 PEFT 社区常用经验值

---

## 8. 旧数据训练 ckpt 闭环结果（2026-06-18，已失效）

**run_id**: `so101_picklift_red_unfrozen`（LoRA 解冻 VLM，60000 步跑完）

|   | Held-out 50 集 | Train-seen 50 集 |
|---|---|---|
| 成功率 | 0/50 | 0/50 |

视频观察：能朝 cube 移动、能张爪，但动作高频抖动、接近后无法完成下探+闭合+抬起。

**这个评测结果不反映模型能力或 LoRA 方法的好坏，而是数据形成 bug**：旧 collection 生成的 action 信号有大量 idle 帧 + step-function 命令，BC 学不到连续控制律。诊断与修复见 §9。

`so101_picklift_red_unfrozen` ckpt 仅保留作为问题样本，不进入后续比较。

---

## 9. 数据形成修复（2026-06-18 起，当前数据集 + run_id=so101_picklift_red_smooth）

§8 的失败根因不在模型或训练，而在脚本采集生成的 action 信号本身。三层 bug + 修复都在 `data_collection/picklift_collection/`。

### 9.1 三层根因

1. **大量 idle 帧**：每集 252 帧里 ~45% 是纯 idle（前缀 home 待命 + 后缀抬起后悬停），实际动作只占 ~8%。BC 均匀采样下，关键动作（下移+闭合）样本被 idle 帧稀释 20–40 倍 → 模型学到"输出近零动作"是最稳的选择。
2. **stage 内"到位即静止"**：`expert.py:_action_for_stage_step` 对每个 stage 整段输出常量 action（IK 终点）。物理上臂 5–15 帧到位，剩下 20–35 帧全是"command 不变 + 已到位 = idle"。
3. **step-function 控制信号**：由 (2) 派生——action(t) 是阶跃函数，stage 切换 1 帧瞬跳。模型学到的是"忽略当前 state、背诵 stage 终点"，BC 没有连续控制信号可学，闭环偏离脚本时间线后完全失参考。

### 9.2 修复

**a. 缩短 stage 时长**（`config.py:_build_top_down_rules`）：

| Stage | 原 | 新 |
|---|---|---|
| open_gripper | 20 | 12 |
| approach_above | 45 | 35 |
| descend | 45 | 30 |
| close_gripper | 15 | 12 |
| lift | 50 | 20 |
| success_hold | 60 | 2 |

主要砍 `success_hold`（idle 大头）和过长的 motion stage 余量。

**b. 关节空间线性插值（核心改动，`expert.py:_action_for_stage_step`）**：

把"整段输出常量"改成"逐帧线性 lerp"：

```python
alpha = float(stage_step + 1) / float(max(stage.duration, 1))
if stage.name in ("approach_above", "descend", "lift"):
    action[:5] = stage.start_action[:5] + alpha * (stage.action[:5] - stage.start_action[:5])
if stage.name == "open_gripper":
    action[5] = stage.start_action[5] + alpha * (stage.action[5] - stage.start_action[5])
# close_gripper 的 gripper 插值保留原有 contact_stop 逻辑
```

5 行代码改动，把阶跃信号变成平滑斜坡。每一帧都携带非零 Δaction，模型学到的是**连续控制律**（next_action ≈ current_state + 小 delta），而不是"背目标"。

### 9.3 验证

| 指标 | 修复前 | 修复后 | 变化 |
|---|---|---|---|
| 平均集长 | 252 帧 | 129 帧 | -49% |
| **有效动作帧率** | **8%** | **95%** | **×12** |
| Idle 总比例 | 45% | 4% | -91% |
| 后缀 idle 中位 | 114 | 2 | -98% |
| 单帧 \|Δaction\| 大跳变（≥20）| 多 | 0 | 消失 |

注：当前 rule 下脚本物理抓取成功率 43.4%（500/1153 trials）。这条改造的目的是修复 BC 训练信号，物理成功率不是核心指标。

### 9.4 后续训练

第一次用修复后数据的 LoRA 训练（`so101_picklift_red_smooth`，cistn02）已被作废——见 §10.1，训练时 `include_state=false` 缺省，模型没看到 proprio state，结果不能作为 baseline。

当前正在跑的两个 run（均含 state 输入）：

| 服务器 | run_id | 类型 |
|---|---|---|
| cistn02 (89) | `so101_picklift_red_smooth_state` | LoRA (r=64, attn+mlp), ZeRO-2 |
| cistn01 (87) | `so101_picklift_red_full_ft_state` | 全量微调，ZeRO-3, 4 GPU |

训完按 §5.2 同时跑 held-out + train-seen 两轮。两台机器训练设置差异详见 §10.2。

### 9.5 关键 takeaway

- **BC 的训练信号质量取决于数据形态，不只是数据内容**：同样的"成功 episode"，常量阶跃命令 vs 平滑插值命令训出来的策略完全是两个东西。
- **idle 帧不是"无用样本"而是"反向样本"**：会教模型"输出近零动作"，压制关键动作。
- **train-seen 复测是关键诊断工具**：当 held-out 失败时，train-seen 能区分"分布漂移"和"数据/训练 bug"两类问题——本案就是被 train-seen 0/50 锁定了根因不在模型而在数据。

---

## 10. 训练设置 bug 修复（2026-06-18 晚）

### 10.1 `include_state` 缺失 → 此前所有训练结果作废

starVLA 的 `datasets.vla_data.include_state` 默认 `false`，本工程的 yaml 没显式打开。直接后果：

- 训练时 sample 没有 `state` 键（`datasets.py:1400` 的 gate 不放行）
- `QwenOFT.py:165` 的分支 `if "state" in examples[0] else None` 走 None 路径
- discretized state token 不会前缀到 instruction
- 模型只用图像+语言预测**绝对关节目标**，靠图像隐式回归当前关节——BC 单任务里不可行

§8 的 0/50、§9.4 中"进行中"的旧 smooth 训练（`so101_picklift_red_smooth`）都受此影响——**它们的结果不可用作 baseline**。

修复：

```yaml
# starvla_so101.yaml / starvla_so101_full_finetune.yaml
datasets:
  vla_data:
    include_state: true
```

数据脚本验证：sample 现在出现 `state: shape=(1, 6), dtype=float16`，范围 `[-0.836, 0.973]`，与 min_max 归一化一致。

### 10.2 两台服务器 effective batch 都到 64，但 LR scheduler 不同步

通过在 `train_starvla.py:_train_step` 临时打 probe（读 `accelerator.deepspeed_engine_wrapped.engine.micro_steps` + `is_gradient_accumulation_boundary()`），实测两台都在 DS engine 层做了真实累积：

| 机器 | per-iteration micro-batch (`per_device × num_proc`) | DS json accum | 真实更新间隔 | effective batch (per optimizer update) |
|---|---|---|---|---|
| cistn02 (89) | 16 × 1 = **16** | 4  | 每 4 micro-step  | 16 × 4 = **64** |
| cistn01 (87) | 1 × 4 = **4**   | 16 | 每 16 micro-step | 4 × 16 = **64** |

`Total batch size = N` 日志显示的是 **per-iteration micro-batch**（per_device × num_proc × accelerator.gradient_accumulation_steps，最后一项 = 1，因为 Accelerator 对象构造时还没拿到 yaml）。这个量本身是正确的，只是它**不包含梯度累计**——effective batch 是它再 × DS accum。

但 LR scheduler **真的不同步**：

```python
# train_starvla.py:399
if self.accelerator.sync_gradients:  # accelerator 视角下每 step 都 True
    self.lr_scheduler.step()
```

`lr_scheduler.step()` 每个 micro-step 都进，但 DS 真正的 optimizer 更新只发生在 accumulation boundary。结果：

- **cistn02**：scheduler 比真实更新快 **4×**，warmup=1000 micro-step 实际只覆盖 ~250 次真实更新
- **cistn01**：scheduler 比真实更新快 **16×**，warmup 实际只覆盖 ~63 次真实更新——peak LR 几乎立刻到达，cosine 早早 bottom out 到 min_lr

不只是影响两机对比，**正常训练也被扭曲**：cistn02 上 ~75% 的真实更新会发生在 min_lr=1e-6（cosine 已 bottom out），相当于训练中后期没在优化。

### 10.3 Fix A（已应用）：让 scheduler 跟 DS boundary 同步

`train_starvla.py` 两处改动：

**a. schedule guard 换信号源**

```python
# 旧：accelerator.sync_gradients 永远 True（Accelerator 没拿到 yaml 里的 grad_accum）
if self.accelerator.sync_gradients:
    self.lr_scheduler.step()

# 新：直接读 DS engine 的真实 boundary
try:
    _is_bound = self.accelerator.deepspeed_engine_wrapped.engine.is_gradient_accumulation_boundary()
except Exception:
    _is_bound = self.accelerator.sync_gradients   # 非 DeepSpeed 路径 fallback
if _is_bound:
    self.lr_scheduler.step()
```

**b. scheduler 创建时把 warmup/total horizon 除以 grad_accum**

```python
_gas = max(int(getattr(cfg.trainer, "gradient_accumulation_steps", 1)), 1)
lr_scheduler = get_scheduler(
    name=cfg.trainer.lr_scheduler_type,
    optimizer=optimizer,
    num_warmup_steps=cfg.trainer.num_warmup_steps // _gas,
    num_training_steps=cfg.trainer.max_train_steps // _gas,
    scheduler_specific_kwargs=sched_kwargs,
)
```

不改这条的话 (a) 反而更糟——`lr_scheduler.step()` 调用变成原来的 1/4 或 1/16，但 scheduler 仍按 60000 步生命周期算，结果 cosine 几乎不衰减，LR 几乎一直停在 peak。两条必须配套。

**Probe 验证**（首 20 步 log）：

| 机器 | grad_accum | last_epoch 推进模式 |
|---|---|---|
| cistn02 (89) | 4  | step 2/6/10/14/18 时 ds_bound=True，last_epoch 0→1→2→3→4→5 |
| cistn01 (87) | 16 | step 14 时第一次 ds_bound=True，last_epoch 0→1 |

`acc_sync` 全程是 True（说明老路径肯定错），但 schedule guard 现在听 ds_bound 的，正确忽略掉非 boundary 的 micro-step。Fix 验证通过。

修改在两台机器 `starVLA/training/train_starvla.py` 都已应用，备份：`train_starvla.py.bak.fix_a`。

### 10.4 ⚠️ 易踩的坑：先搞清"哪个 DS config 在生效"，再确认 yaml 一致

#### 10.4.1 starVLA 仓库里其实有 **多份并存** 的 DS config

不同任务通过 `accelerate launch --config_file <accelerate.yaml>` 选用不同的 accelerate config，每个 accelerate config 里再用 `deepspeed_config_file` 指向一个具体的 DS config 文件。这意味着：

> **同一台机器上多个 DS config 同时存在，但只有一个是当前 run 真正在读的。**

两条链路：

```
cistn02 (89) LoRA / ZeRO-2:
  run_so101_train.sh
    → accelerate_zero2.yaml (隐式默认 `starVLA/config/deepseeds/deepspeed_zero2.yaml`)
       → deepspeed_config_file: "./starVLA/config/deepseeds/ds_config.yaml"
                                                ↑ 这个文件的 grad_accum 才有效

cistn01 (87) 全量微调 / ZeRO-3:
  run_so101_full_finetune.sh
    → accelerate_zero3_so101_full.yaml
       → deepspeed_config_file: "./examples/SO101PickLift/train_files/ds_zero3_so101_full.json"
                                                ↑ 这个文件的 grad_accum 才有效
```

特别注意：cistn01 上 `starVLA/config/deepseeds/ds_config.yaml`（ZeRO-2 默认那个）也存在，值是 `1`，但 **cistn01 当前没有 run 走 ZeRO-2，所以这个 1 是 dead value**——直接打开它会被误导。

#### 10.4.2 三层 grad_accum 都要对齐

Fix A 之后，梯度累积涉及**三处配置**：

| 层 | 文件 | 字段 | 控制什么 |
|---|---|---|---|
| DS engine | 该 run 实际在用的 DS config（见 10.4.1）| `gradient_accumulation_steps` | **真实累积行为**（DS engine 内部，每 N micro-step 才做一次 optimizer 更新）|
| 训练 yaml | `starvla_so101*.yaml` | `trainer.gradient_accumulation_steps` | **scheduler 缩放**（除掉它来算真实 warmup / cosine 跨度）|
| 命令行（次要）| `run_so101_*.sh` 里的 `--trainer.gradient_accumulation_steps N` | 同上 | 覆盖 yaml；目前只影响 scheduler 缩放（不影响 DS engine）|

**三处保持同一个值**。如果只改了 yaml / CLI 没改 DS config，DS engine 还是按 DS config 跑，但 scheduler 按 yaml/CLI 缩——schedule 跨度会错；反过来同理。

#### 10.4.3 当前对齐状态

| 机器 | yaml `trainer.gradient_accumulation_steps` | 该 run 实际用的 DS config | DS 值 | 一致 |
|---|---|---|---|---|
| cistn02 | 4 | `starVLA/config/deepseeds/ds_config.yaml` | 4 | ✓ |
| cistn01 | 16 | `examples/SO101PickLift/train_files/ds_zero3_so101_full.json` | 16 | ✓ |

#### 10.4.4 排查清单

下次怀疑 grad_accum 对不上时：

1. 从启动脚本（`run_so101_*.sh`）找到 `--config_file <X>`
2. 打开那个 accelerate yaml，看 `deepspeed_config_file:` 字段
3. 打开它指向的 DS config，看 `gradient_accumulation_steps`
4. 跟训练 yaml 的 `trainer.gradient_accumulation_steps` 比对
5. **不要**直接打开 `starVLA/config/deepseeds/ds_config.yaml` 就下结论——它只是 ZeRO-2 路径的默认值，对当前 run 可能完全无关

### 10.5 `Total batch size = N` display 修复（已改代码，下次重启生效）

`train_starvla.py:_calculate_total_batch_size` 原来用 `self.accelerator.gradient_accumulation_steps`（同样卡在 1）算 display，所以 log 里的"Total batch size"是 per-iteration micro-batch，不是真实 effective batch。改成读 yaml 的 `cfg.trainer.gradient_accumulation_steps`：

```python
def _calculate_total_batch_size(self):
    _gas = max(int(getattr(self.config.trainer, "gradient_accumulation_steps", 1)), 1)
    return (
        self.config.datasets.vla_data.per_device_batch_size
        * self.accelerator.num_processes
        * _gas
    )
```

纯 CPU 验证（OmegaConf 读 yaml，不进 CUDA）：

| 机器 | per_device | num_proc | trainer.gas | 新 Total batch size | 旧 display |
|---|---|---|---|---|---|
| cistn02 | 16 | 1 | 4 | **64** | 16 |
| cistn01 | 1 | 4 | 16 | **64** | 4 |

> ⚠️ **当前两台正在跑的训练不会看到这个修改**——它们的 `_calculate_total_batch_size` 在启动时已被加载到内存，下次重启训练才会显示新数字（64）。当前 log 里仍然显示 16/4 是预期行为，不要因此误判。

### 10.6 `completed_steps` 计数器修复：步数按 optimizer 更新计（2026-06-19）

#### 背景：Fix A（§10.3）只修了 LR scheduler，没修步数计数器

§10.3 把 `lr_scheduler.step()` 的触发改成听 DS engine 的真实 boundary，但训练主循环里的步数计数器**没动**，仍然是：

```python
if self.accelerator.sync_gradients:   # 老问题：Accelerator gas=1，永远 True
    self.completed_steps += 1          # → 数的是 micro-batch，不是 optimizer 更新
```

根因同 §10.3：`Accelerator(DeepSpeedPlugin())` 构造时没拿到 gas，自身 `gradient_accumulation_steps` 停在 1（探针实测 `accelerator.gradient_accumulation_steps == 1`），于是 `sync_gradients` 每个 micro-step 都是 True，`completed_steps` 数成了 micro-batch。

#### 后果：真实 optimizer 更新数 = max_train_steps / gas

循环 `while completed_steps < max_train_steps` 在 `max_train_steps` 个 **micro-batch** 时停 → 真实权重更新只有 `max_train_steps / gas`。`save_interval / eval_interval / num_warmup_steps`（经 §10.3-b 的 `//gas`）也都按 micro-batch 解释。

| 机器 | gas | 旧 `max_train_steps`=60000 的真实更新数 |
|---|---|---|
| cistn01 (87) 全量/ZeRO-3 | 16 | **3750**（= 1/16）|
| cistn02 (89) LoRA/ZeRO-2 | 4 | **15000**（= 1/4）|

> ⚠️ 这让两条对照路线在相同 `max_train_steps` 下真实训练量差 4×（89 是 87 的 4 倍）。梯度累积本身一直正常（DS engine 每 gas 步更新一次），坏的只是计数 / 显示。

#### 修复（2026-06-19，两台 `train_starvla.py` 均已应用）

1. **主循环按 boundary 计数**：`_train_step` 把 boundary flag 暴露为 `self._is_boundary`；循环里非 boundary 的 micro-step 直接 `continue`，只有 boundary 才 `completed_steps += 1` 并跑 eval / log / save。
2. **scheduler horizon 去掉 `//gas`（取代 §10.3-b）**：既然 `completed_steps` 现在就是 optimizer 更新数，horizon 直接用 `max_train_steps` / `num_warmup_steps`，不再除 gas。**§10.3-b 的 `//_gas` 写法已作废。**
3. **日志显示修复**：`Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}`（显示 1）改读 `cfg.trainer.gradient_accumulation_steps`（显示真实 16 / 4）；`Total optimization steps` 标签现在名副其实。

**探针 B 验证**（真实 DeepSpeed ZeRO-3 engine，gas=16，tiny model）：`is_gradient_accumulation_boundary()` 在 micro-step `[15, 31, 47]` 触发，周期严格 = 16 → `completed_steps` 现在每次真实更新 +1。

#### ⚠️ 语义变更：YAML 步数字段现在是 optimizer-update 单位

修复后 `max_train_steps / save_interval / eval_interval / num_warmup_steps` 全部按 **optimizer 更新数**解释（不再是 micro-batch）。重启任何 run 前必须把 YAML 值换算成 optimizer-update 单位。

#### 现有情况（2026-06-19）

**cistn01 (87) 全量微调**
- 此前的 run 在 step=10000（micro）首次存 checkpoint 时**死锁崩溃**：ZeRO-3 下 `_save_checkpoint` 把 `get_state_dict()`（集合 all_gather）关在 `if is_main_process` 里 → rank0 卡 all_gather、其它 rank 卡 barrier → NCCL 30 分钟超时（`Timeout(ms)=1800000`）杀进程。已修复：`get_state_dict()` 移到**所有 rank** 调用，只 rank0 写文件。**此 bug 只在 ZeRO-3 触发，ZeRO-2 不受影响。**
- 代码已应用步数 + 日志 + save 三处修复；YAML 已换算成 optimizer-update 单位：`max_train_steps 20000` / `num_warmup_steps 200` / `save_interval 5000` / `eval_interval 1000`。
- 已于 2026-06-19 ~09:29 重启，run 正常推进（进度条 `0/20000`、`Gradient accumulation steps = 16`、`Total batch size = 64`）。

**cistn02 (89) LoRA**
- 步数 + 日志修复已应用到 `train_starvla.py`，但**正在跑的 run（2026-06-18 22:02 启动）用的是旧代码**，不受影响——它仍会在 60000 micro = **15000 真实更新**结束（= 预想的 1/4）。已存 `steps_10000 / steps_20000`（micro 单位）checkpoint。
- `_save_checkpoint` 的 ZeRO-3 死锁修复**未应用到 89**（ZeRO-2 不需要，保持改动最小）。若 89 将来切 ZeRO-3 需补上。
- **YAML（`starvla_so101.yaml`）未改**，仍是 micro 单位的 60000。下次重启前必须换算成 optimizer-update 单位（参考 87：若要 15000 真实更新就设 15000；若要与 87 对齐则设 20000）。

> 对照实验提醒：两条路线 gas 不同（89=4 / 87=16），务必用**真实 optimizer 更新数**而非 `max_train_steps` 标称值来对齐训练量。

### 10.7 `attn_implementation` 配置失效：实际跑的是 SDPA 不是 FlashAttention-2（2026-06-20）

**代码问题**：所有训练 yaml 写 `attn_implementation: flash_attention_2`、env 也装了 `flash_attn 2.7.4`，但 `starVLA/starVLA/model/modules/vlm/QWen3.py:52-53` 紧接着一行无条件 `attn_implementation = "sdpa"` 把配置覆盖掉，下面 `if ... == "flash_attention_2"` 成了死代码 → **Qwen3-VL 主干实际以 SDPA 加载，FA2 从未生效**。

**实测**（89 GPU4，Qwen3-VL-4B bf16 前向+反向，sdpa vs flash_attention_2）：

| 分辨率 | seq_len | sdpa | fa2 | 加速比 |
|---|---|---|---|---|
| 224²（实际用） | 146 | 216.3 ms | 214.8 ms | 1.01× |
| 448² | 410 | 487.5 ms | 480.2 ms | 1.02× |
| 768² | 1170 | 1308.5 ms | 1293.5 ms | 1.01× |

**结论**：FA2 能正常跑（非兼容性问题），但本任务 seq 太短（224² 双图仅 146 token），注意力不是瓶颈 → FA2 ≈ 无收益；且 torch 2.6 的 SDPA 本身已派发到 flash 系 kernel，两者本就接近。**性能上 pin sdpa 零成本，无需改；但 yaml 的 `flash_attention_2` 与实际不符，是误导**。FA2 仅在长序列（大图 / 多图 / 视频 / 长 horizon，seq 上千）才值得开。

---

## 11. 全量微调线闭环 eval 结果 + loss 不收敛诊断（2026-06-23）

**结论**：全量微调线 `so101_picklift_red_full_ft_state`（87, ZeRO-3, 4×A100）闭环表现差，根因是**训练没收敛**，与 eval 管线、数据无关。已于本日停掉该训练（停在 step ~10000/20000，GPU 4-7 已释放）。

**判据（用 LoRA 线 `so101_picklift_red_smooth_state` 做对照）**：

- eval 管线干净：release 仓 `so101-nexus` 与旧 `/work/pengkun/so101-nexus` 的 eval 代码（`eval_closed_loop.py` + `so101-nexus-mujoco` 包源码）逐字节相同（diff 只有被删的 maniskill/docs、`PIPELINE.md`、`pyproject.toml`/`uv.lock`）；LoRA `final_model` 走同一 release 管线（release policy server + MuJoCo client）表现正常 → server / client 都没问题。
- 设置本身没问题：grad_accum 16（yaml ↔ `ds_zero3_so101_full.json` 一致）、effective batch 64（1×16×4，与 LoRA 16×4×1 对齐）、`include_state: true`、无 NaN；全参数真·解冻（startup log `Total==Trainable`、`qwen_vl_interface` LR 组 713 个张量）。⚠️ `# Parameters: 65.618M Total` 是 ZeRO-3 `zero3_init` 分片计数假象——对照 LoRA 那边显示真实的 `4635M Total / 197.7M Trainable`。

**决定性证据 —— `action_dit_loss` 曲线**：

| run | 起始 | step≈10k | 末尾 | 形态 |
|---|---|---|---|---|
| LoRA（好） | 0.58 | ~0.05 | ~0.009 | 平滑持续下降 |
| 全量微调（坏） | 1.22 | ~0.4 | ~0.4 | 头几百步掉到 ~0.4 后在 0.15–0.78 间高方差震荡，不再下降 |

同 step 10000，LoRA 已到 ~0.05 还在降，全量微调还卡在 ~0.4 → 不是"只训了一半"，是优化停滞 / 失稳。

**根因（训练设计）**：全量微调直接套用了 LoRA 的超参。整个 4B Qwen3-VL backbone 以 `qwen_vl_interface` 组 LR=**1e-5** + 仅 **200 步 warmup** 全量训，对预训练大 VLM 偏高 / 偏短 → 持续扰乱预训练特征、loss 失稳不降。LoRA 因冻结 backbone、只动低秩 adapter，故优化稳定能收敛。

**⚠️ 配置陷阱**：`build_param_lr_groups`（`starVLA/training/trainer_utils/trainer_tools.py`）里 `model.qwen_vl_interface` 匹配的是**整个 VLM**，所以全部 backbone 参数都落进 `qwen_vl_interface` 组（1e-5）；config 里的 `learning_rate.base: 2.5e-5` **从未生效**（base 组为空，log 里也确实没有 `learning_rate/base`）。要调 backbone LR 得改 `qwen_vl_interface` 这一项，不是 `base`。

**重训建议**：`qwen_vl_interface` LR 降到 ~1e-6…3e-6、warmup 拉到 ≥500–1000、`action_model` 维持 ~1e-4（或略降）；改完**先写探针确认 loss 真的往 ~0.01–0.05 走（对齐 LoRA）再闭环 eval**，别直接 eval。权重需手动 `rsync` 到 89 才能在 89 上 eval（playground 不参与 mutagen 同步）。

---

## 12. 上游 Menagerie 夹爪碰撞移植（2026-06-24）

### 12.1 上游基线与移植边界

夹爪碰撞以 `johnsutor/so101-nexus` 最新 `main` commit `81206841544ec4648d799b7c4143b4650406acd6` 为基线。只移植上游夹爪物理；继续保留本项目的相机、TCP、action space、桌面、视觉 mesh 和 PickLift `1 ms` timestep。

三个 split collision STL 与上游 SHA256 完全一致：

- `wrist_roll_follower_so101_gripper_part0_v1.stl`
- `moving_jaw_so101_gripper_part0_v1.stl`
- `moving_jaw_so101_gripper_part1_v1.stl`

### 12.2 实际碰撞集合

固定侧抓取集合共 11 个 `condim=6` geom：6 box + 3 sphere + 1 capsule + 1 split mesh。活动侧共 8 个：3 box + 3 sphere + 2 split mesh。名称、尺寸、局部位姿和类型与上游对应：

- fixed：`fixed_jaw_box1..7`、`fixed_jaw_sph_tip1..3`、`fixed_jaw_mesh0`
- moving：`moving_jaw_box1..3`、`moving_jaw_sph_tip1..3`、`moving_jaw_mesh0..1`

所有抓取 geom 使用上游参数：`condim=6`、friction `1 0.005 0.0005`、`solref="0.01 1"`、priority 1、mass 0。普通结构碰撞使用 `condim=3`，不会进入抓取判定。

`base_env.py` 按上游规则，从固定爪和活动爪 body 上收集所有已启用的 `condim=6` geom。只有目标物体同时接触两侧集合且法向力超过阈值时，`is_grasped=1`。

本地 expert 没有照搬已经失效的旧平垫 site，而是使用上游内侧 `fixed_jaw_box4` 与 `moving_jaw_box2` 的世界坐标中点作为 IK 参考。PickLift gripper forcerange 同步为上游 `+/-2.94 N m`。

### 12.3 测试与诊断

```bash
cd /work/pengkun/so101-vla-release/so101-nexus

uv run --package so101-nexus-mujoco pytest -q \
  packages/so101-nexus-mujoco/tests/test_gripper_contact_model.py

uv run --package so101-nexus-mujoco \
  python data_collection/diagnostics/probe_gripper_contacts.py \
  --seeds 100 --gripper-force-limit 2.94 --check

# 仅用于和已经放弃的单平垫亚毫米目标比较；当前上游模型会失败
uv run --package so101-nexus-mujoco \
  python data_collection/diagnostics/probe_gripper_contacts.py \
  --seeds 100 --acceptance-profile strict-planar --check
```

几何测试覆盖 11+8 集合、primitive 类型数量、friction/solref/priority、`condim=3` 排除规则、inner box 尺寸/位置、三个 split mesh 的编译后局部位姿，以及本地相机/TCP/action space/float32 observation 兼容性。

诊断脚本已改为统计完整 finger geom set，不再用 `next(iter(...))` 假设每侧只有一个 pad。

### 12.4 100-seed strict-physics 基线

| 指标 | 上游移植实测 |
|---|---:|
| strict-physics success | `74%` |
| contact-stop 触发率 | `66%` |
| 穿透中位数 | `3.215 mm` |
| 穿透 P95 | `5.774 mm` |
| 穿透最大值 | `7.299 mm` |
| 法向力中位数 | `7.80 N` |
| 法向力 P95 | `13.07 N` |
| 法向力最大值 | `19.14 N` |
| 非抓取结构接触 trial | `0` |
| 无效双侧抓取帧 | `0` |

默认 `--check` 使用 `upstream-regression` 回归护栏：success >=65%、contact-stop >=60%、穿透中位数/P95/最大值 <=4/7/8 mm、法向力 P95 <=15 N，并要求无无效双侧抓取帧和非抓取结构接触。阈值相对上述确定性 100-seed 基线留有小幅平台余量，用来发现上游移植被意外改坏，不代表理想物理标准。旧亚毫米指标保留在 `--acceptance-profile strict-planar`，只作为平垫方案对照。

结论：当前实现已忠实恢复上游多 primitive + split mesh 的抓取方式，成功率高于此前单平垫方案，且所有 `is_grasped` 均由两侧上游抓取集合产生。但它也复现了上游设计的代价：接触经常混入 sphere/capsule/mesh，穿透为数毫米，不满足此前单平垫方案的亚毫米物理验收标准。两套目标不能同时成立；当前代码以“忠于上游最新夹取设计”为准。

### 12.5 修复了什么 + 独立复现（2026-06-25）

相对此前**单平垫**方案（每指一块 2.5mm box，已废弃）的前后差异：

| 维度 | 旧单平垫 | 上游移植 | 性质 |
|---|---|---|---|
| 判别纳入的接触 | **仅 2 个 pad**（按名字硬编码，condim 4） | 整套 condim=6（11+8 geom） | 监控面=真实接触面 |
| 物理实有接触 | **多点**：每侧 4 个 pad 角 + 整指凸包 mesh（≈10 点），凸包嵌 cube ~9mm 但 condim 3 被判别排除 | 多点面接触（11+8 集合） | 旧非单点，详见下文实测 |
| 峰值/保持力 | ~97 N（硬质小 pad 集中受力，非整爪面压） | median 7.8 / P95 13 / max 19 N | 回到真实量级 |
| strict-physics 成功率 | ~41–50% | 74% | ↑ |
| 假阳性抓取 | 旧整指 collision mesh 嵌入方块 ~7mm 仍判「干净抓取」 | `invalid_grasp_frames=0`、`non_grasp_contact_trials=0` | 根除 wedge 假阳性 |
| 穿透 | ~0.5 mm | median 3.2 / max 7.3 mm | **回退**（软接触代价，见 §12.4） |

核心修复是后两行：`condim=6`（夹持面）/`condim=3`（结构件）把「夹持」与「蹭一下」从物理层分开，每个 `is_grasped` 都是双侧多点真接触，根除了旧设计「判别器只盯浅穿指垫、爪体 mesh 嵌 ~7mm 仍报成功」的 eval 假阳性。注意：该假阳性的成因是**判别按名字只取 2 个 pad、condim 3 的整指凸包被排除**，**并非旧版物理上只有单点接触**（实测见下）；旧版硬质小 pad 集中受力 ~97N → 新版多点面接触 ~8N，回到真实力量级。代价是穿透从 0.5mm 回退到数毫米（软接触 `solref="0.01 1"` 下的垫子压缩，非刚性穿模），属 §12.4 已记录的取舍——若介意可在 `solref` 上把软硬往回调，代价是力回升，两套 profile（`upstream-regression` / `strict-planar`）即为此旋钮。

这次移植不止碰撞几何，贯穿 7 个层面：① 碰撞几何（XML：整指 mesh → primitive 分解 + 3 个 split STL + 两个 default class）② 接触参数（`condim 4→6`、`solref 0.005+solimp → 0.01` 软接触）③ 抓取判别（base_env 按 body 收集 `condim=6`，`condim=3` 排除）④ 执行器力上限（pick_env `2.0 → 2.94`）⑤ 专家 IK 参考（expert `*_finger_pad` → `fixed_jaw_box4`/`moving_jaw_box2` 中点）⑥ observation `float64 → float32`⑦ 测试/诊断/出处（新 test、`probe_gripper_contacts.py` 两套 profile、`MENAGERIE_LICENSE`）。

独立复现（在空闲的 87 上，与采集机 89 同源代码）：

- `pytest test_gripper_contact_model.py` → 6/6 通过。
- 100-seed `--check --acceptance-profile upstream-regression` → 逐项复现 §12.4 基线（success 0.74、pen 3.215/5.774/7.299mm、force 7.80/13.07/19.14N、invalid/non-grasp 均 0），`acceptance_failures=[]`，确认基线确定性可复现。
- 89 实采（`datasets-test1/ --strict-physics`）进行中：157 成功 / 41 失败 ≈ 79%，与探针一致。

旧版「单点接触」更正（实测，`diagnostics/probe_old_contacts.py`，把 25mm cube 卡进两爪做 `mj_forward` 静态快照）：旧版 cube–爪接触实为 **10 个**——每侧 4 个 pad 角 + 1 个整指凸包 mesh，其中固定指凸包 `geom27`（condim 3）**嵌 cube 9.2mm**。即**整指凸包一直在参与碰撞、旧版并非单点**；eval 假阳性的真正成因是旧 `base_env`（`3359a8a`）按名字硬编码只取 `static/moving_finger_pad` 两个 pad、condim 3 的凸包被判别排除，于是凸包暗嵌 9mm 仍报「干净抓取」。力分布上 pad 硬（`solref 0.005`+`solimp 0.99 0.999`）吃高力、穿得浅，凸包软则嵌得深、力却小（5.6N）——判别恰好只盯了前者。新版改用 `_get_finger_geoms` 按 body 收 `condim==6` 整套（监控面=真实接触面）且整指凸包已凸分解，从物理层根除该假阳性。（探针为强制重叠，绝对力值不与 §12.4 动态值直接比，看的是接触结构。）


---

## 13. 文件索引

| 仓库 | 路径 | 作用 |
|---|---|---|
| so101-nexus | `data_collection/collect_picklift_dataset.py` | 采集脚本 |
| so101-nexus | `data_collection/picklift_collection/config.py` | rule 时长配置（§9.2-a） |
| so101-nexus | `data_collection/picklift_collection/expert.py` | 控制信号生成（§9.2-b 插值在这）|
| so101-nexus | `data_collection/diagnostics/probe_gripper_contacts.py` | 上游多 geom strict-physics 接触/穿透/力探针 |
| so101-nexus | `data_collection/diagnostics/probe_old_contacts.py` | 旧 vs 新 cube 接触结构对照（§12.6，证伪「旧版单点」）|
| so101-nexus | `data_collection/diagnostics/visualize_gripper_collisions.py` | 夹爪视觉/碰撞几何可视化（视图/凸包/区分/覆盖）|
| so101-nexus | `packages/so101-nexus-mujoco/tests/test_gripper_contact_model.py` | 上游 11+8 夹爪碰撞与兼容性回归测试 |
| so101-nexus | `data_collection/picklift_collection/writer.py` | v2.0 + EEF + modality.json writer |
| so101-nexus | `data_collection/eval_closed_loop.py` | MuJoCo 闭环 eval client（含 `--train-trials-jsonl` 模式） |
| so101-nexus | `packages/.../lerobot_adapter/normalization.py` | 归一化与逆（`leader_action_to_sim_qpos`） |
| starVLA | `starVLA/training/train_starvla.py` | 训练入口（LoRA 注入点）|
| starVLA | `examples/SO101PickLift/train_files/*` | DataConfig / yaml / 训练脚本 |
| starVLA | `examples/SO101PickLift/eval_files/run_policy_server.sh` | policy server 启动 |
| starVLA | `examples/SO101PickLift/README.md` | starVLA 侧说明 |
| starVLA | `playground/Checkpoints/so101_picklift_red_joints/` | frozen baseline（§6）|
| starVLA | `playground/Checkpoints/so101_picklift_red_unfrozen/` | 旧数据 LoRA run（已失效，§8）|
| starVLA | `playground/Checkpoints/so101_picklift_red_smooth/` | 修复数据 LoRA run（进行中，§9.4）|
| starVLA | `playground/Checkpoints/so101_picklift_red_full_ft_state/` | 全量微调 run（loss 不收敛，已停，§11）|
