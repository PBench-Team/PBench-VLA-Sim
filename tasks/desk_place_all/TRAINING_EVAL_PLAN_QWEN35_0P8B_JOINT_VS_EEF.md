# desk_place_all Qwen3.5-0.8B 双动作空间（joint vs EEF）全量微调与闭环评测计划

## 1. 文档状态

| 项目 | 内容 |
| --- | --- |
| 制定日期 | 2026-07-18 |
| 训练任务 | `desk_place_all` 三相机联合放置 |
| 数据版本 | `desk_place_all_lerobot_v21_tricam_white_20260718`（v2.1 格式，采集中） |
| 训练路线 | `Qwen/Qwen3.5-0.8B`，BF16 全量微调，QwenOFT；**两个模型**：关节动作 vs EEF 动作 |
| 计划 run_id | `so101_DESK01_sim_qwen35_0p8b_qwenoft_joint` / `so101_DESK01_sim_qwen35_0p8b_qwenoft_eef` |
| 目标服务器 | 开训前实测两台服务器空闲后决定（首选 89 空闲 A40） |
| 当前状态 | v2.1 正式集采集中（504 条目标）；等待发布门禁与 Qwen3.5-0.8B 契约探针 |

本文档是 v2.1 正式数据集从 S4 训练接入到 S5 闭环对比评测的**唯一执行依据**，内容自包含
（此前的 joint-only 计划 `TRAINING_EVAL_PLAN_0P5B_FULL_FT.md` 已于 2026-07-18 删除，其
门禁设计、显存红线、LR 基线与 manifest 约定已全部并入本文档并扩展到双路线）。任何正式训练
必须先满足第 4 节数据门禁与第 6、7 节接入 / 显存门禁。

## 2. 已确认事实与关键决策

### 2.1 数据集事实（v2.1 格式）

- 正在采集 `datasets/.desk_place_all_lerobot_v21_tricam_white_20260718.partial`：目标 504 条
  成功轨迹，`--stratified --seed 100000`，与 v2 正式集同配额（六个 `(N,盒型)` 各 84 条）。
- **同一份数据集同时携带两种动作空间的列**（`tasks/common/recorder.py` LeRobotV21Writer）：

| 列 | 维度 | 内容 | 单位 |
| --- | ---: | --- | --- |
| `observation.pos_state` | 6 | 观测六关节位置 | 弧度 |
| `pos_action` | 6 | 六关节绝对 ctrl 目标 | 弧度 |
| `observation.eef_state` | 7 | TCP 绝对位姿 `[x,y,z,roll,pitch,yaw,gripper]`，base 系，观测 qpos FK | m / 弧度 |
| `eef_action` | 7 | TCP 绝对目标位姿，`pos_action` FK，**非增量** | m / 弧度 |

- EEF 欧拉角为 RPY（extrinsic xyz，`R = Rz(yaw)·Ry(pitch)·Rx(roll)`，`mat_to_euler` 范围
  `[-π,π]`）；gripper 通道与关节第 6 维同值同单位。
- `meta/modality.json` 同时暴露 joint 切片（`state/action.single_arm(5) + gripper(1)`）与
  EEF 切片（`eef_position(3) + eef_rotation(3, euler_angles_rpy) + eef_gripper(1)`）。
- 相机视频键固定顺序 `wrist / left_rear / right_rear`（MuJoCo 相机 `wrist_cam /
  overhead_left_cam / overhead_right_cam`），25 FPS，640×480。
- 统计量为逐集 `meta/episodes_stats.jsonl`（v2.1），parquet 向量列为
  `fixed_size_list<float32>`；全链路弧度。

### 2.2 双路线定义（本计划核心对比）

两个模型**图像观测、语言指令、基座、框架、超参、训练量、eval manifest 全部一致**，唯一差异
是 state/action 的表示空间：

| 项 | joint 路线 | EEF 路线 |
| --- | --- | --- |
| run_id | `so101_DESK01_sim_qwen35_0p8b_qwenoft_joint` | `so101_DESK01_sim_qwen35_0p8b_qwenoft_eef` |
| state_keys | `state.single_arm + state.gripper`（6 维） | `state.eef_position + state.eef_rotation + state.eef_gripper`（7 维） |
| action_keys | `action.single_arm + action.gripper`（6 维） | `action.eef_position + action.eef_rotation + action.eef_gripper`（7 维） |
| `action_dim` | 6 | 7 |
| 归一化 | 全 `min_max` | 全 `min_max`（RPY 直接 min_max；若 S4-A 探针发现 ±π wrap 则改 `rotation_6d`，见 §14） |
| robot_type / mixture | `so101_desk_place_all`（现有，mixture 改指 v2.1 集） | `so101_desk_place_all_eef`（新增） |
| 闭环动作执行 | 弧度 action 直接 clip 后下发 | **IK 适配器**：绝对位姿 → `Arm.solve_ik` → 关节命令（§9.4） |
| 闭环 state 组装 | 观测 qpos 直接归一化 | client 现场 FK 得 `eef_state`（复用 recorder 同款 FK/欧拉约定） |

决策依据（已确认）：EEF 模型 state 与 action 同用 EEF 空间——对比的是"整套关节表示 vs
整套 EEF 表示"，贴近跨机型迁移的实际用法。

### 2.3 Qwen3.5-0.8B 基座决策与 wrapper 现状

基座选型依据 `docs/06-vlm-base-selection.md`：确定 `Qwen/Qwen3.5-0.8B`（Apache 2.0，
约 0.9B 参数），SmolVLM2-500M 只作 fallback。接入前必须知晓的仓内事实：

- 路由：`base_vlm` 含子串 `Qwen3.5` → `starVLA/starVLA/model/modules/vlm/QWen3_5.py`
  （`Qwen3_5ForConditionalGeneration`，需 transformers ≥ 5.2.0）；wrapper 默认模型名是
  4B 版，0.8B 兼容性必须 probe 实证。
- `QWen3_5.py` 硬编码 `attn_implementation="sdpa"`，会覆盖 yaml 的 `flash_attention_2`；
  probe 阶段先按 sdpa 验收，是否放开另行评估并记录。
- QwenOFT（`model/framework/VLM4A/QwenOFT.py`）：action 占位 token 走
  `ensure_action_token` 回退路径（QWen3_5 未定义该方法 → 回退字符 `"🔍"`），probe 必须
  确认其为单 token；`action_hidden_dim` 运行时对齐 VLM hidden_size；state 经归一化 +
  离散化后拼入 instruction 文本前缀（π0.5 风格），**yaml 的 `state_dim` 不被 QwenOFT
  消费，state 维度由 data config 的 state_keys 决定**——因此 EEF 路线 7 维 state 无需改
  框架代码。
- action head 为 `L1RegressionActionHead`（MLPResNet，L1 回归），输出
  `[B, action_horizon, action_dim]`；两路线仅 `action_dim` 不同（6 vs 7）。
- 下载权重走代理：

```bash
export http_proxy=http://proxy.812999.xyz:17890
export https_proxy=http://proxy.812999.xyz:17890
```

### 2.4 训练资源快照与调度决策

2026-07-18 制定计划时实测：

| 服务器 | GPU 状态 | 备注 |
| --- | --- | --- |
| 89 | GPU 0-3（A800）他人占用；GPU 4-7（A40 46-49GB）空闲 | 首选训练机 |
| 87 | 8×A100-40G 全部被他人任务部分占用（9-15GB / 26-54% util） | 本轮暂不考虑 |

**调度决策：开训前按约定重新实测后现场决定**，两种方案都允许：

- **方案 A（4 卡空闲时首选）**：两个 run 并行，各双卡 ZeRO-2（如 joint 用 GPU 4,5、
  EEF 用 GPU 6,7）。总时长减半，两 run 训练量天然对齐。
- **方案 B（仅 2 卡空闲）**：串行，**先 joint 后 EEF**（joint 基建成熟、风险先暴露；
  EEF 的 IK 适配器可在 joint 训练期间并行开发与离线验证）。

开训前必查：`ssh <server> "ps -ef | grep train_starvla | grep -v grep"`、`nvidia-smi`、
最新训练日志；不得占用他人在用卡。

## 3. 总体目标与非目标

### 3.1 目标

1. 用同一份 v2.1 数据集训练两个 Qwen3.5-0.8B QwenOFT 端到端策略：关节动作模型与 EEF
   动作模型，全量微调（VLM + 视觉塔 + action head 全训，无 LoRA）。
2. 两模型除 state/action 表示外全部对齐：effective batch 64、相同 LR / scheduler /
   训练 update 数 / checkpoint 节奏。
3. 用**同一套冻结 manifest（同 seed）**做 train-seen 与 held-out 闭环，产出可直接对比的
   `results.jsonl + summary.json` 与最终对比报告。
4. EEF 路线闭环的 IK 适配器必须先通过离线回灌门禁（§9.4）再进闭环。
5. 全链路弧度；每条闭环 episode 成败均落盘。

### 3.2 非目标

- 不比较 LoRA / 3B / 4B / 其他 action head；不做 co-training；不做量化。
- 不改变场景、相机、instruction、成功判据、action horizon（8）。
- 不做 delta-EEF / rotation_6d 主动作路线（仅作为 RPY wrap 时的回退，§14）。
- 首轮图像分辨率固定 224×224；分辨率 ablation 不在本轮。

## 4. 阶段 S4-A：数据发布门禁

### 4.1 通用门禁

- [ ] 504 条正式成功轨迹采集完成（trials.jsonl 全记录成败）；
- [ ] `meta/quality_report.json` 自动门禁 `pass=true`；
- [ ] starVLA 三相机 loader 全轨迹门禁通过（针对 v2.1 目录实跑，含 `episodes_stats.jsonl`
      统计路径，不复用 v2 集的结论）；
- [ ] 分层与边界样本 contact sheets 生成、用户人工视频验收；
- [ ] staging `.partial` 原子重命名发布为
      `datasets/desk_place_all_lerobot_v21_tricam_white_20260718`；
- [ ] 正式路径复跑 loader 复验。

正式训练只允许读取非隐藏正式目录，不得回退 `.partial`，不得覆盖已验收数据集。

### 4.2 EEF 列专项探针（本计划新增，EEF 路线的额外前置门禁）

新增探针脚本（建议 `tasks/desk_place_all/expert/validate_eef_columns.py`），对正式集全量检查：

1. **RPY 连续性**：逐 episode 检查 `eef_action` / `observation.eef_state` 的 roll/pitch/yaw
   相邻帧差值，统计是否存在跨 ±π 跳变（wrap）。判定：任一维出现 `|Δ| > π` 的帧即计为
   wrap。**若 wrap 帧数 > 0，EEF 归一化改用 `rotation_6d`（§14）并重新评估**；
2. **FK 一致性抽验**：随机抽 ≥20 条 episode，用与 recorder 相同的
   `mj_kinematics + mat_to_euler` 约定由 `pos_action` 重算 EEF 位姿，与 `eef_action` 列
   对比（位置误差应为数值噪声级 < 1e-6 m）；
3. **范围审计**：输出 eef 各列全集 min/max（供归一化 sanity check：xyz 应落在工作区、
   RPY 在 [-π,π]、gripper 与关节第 6 维一致）。

探针结论写入本任务 `feasibility/NOTES.md` 或探针报告文件，进 git。

## 5. 文件与产物边界

训练侧（`starVLA/examples/desk01_sim_qwenoft/train_files/`）：

```text
probe_qwen35_0p8b_contract.py                # 基座契约探针（6/7 两种 action_dim 都验）
data_registry/data_config.py                 # 修正 joint mixture 指向 + 新增 EEF DataConfig
probe_loader.py                              # 扩展：支持断言 joint(1,6)/(8,6) 与 eef(1,7)/(8,7)
starvla_DESK01_sim_qwen35_0p8b_qwenoft_joint.yaml
starvla_DESK01_sim_qwen35_0p8b_qwenoft_eef.yaml
accelerate_zero2_qwen35_0p8b.yaml       # 两 run 共用模板，GPU 由 CUDA_VISIBLE_DEVICES 定
ds_zero2_qwen35_0p8b.json
run_qwen35_0p8b_joint.sh / run_qwen35_0p8b_eef.sh
start_qwen35_0p8b_joint_nohup.sh / start_qwen35_0p8b_eef_nohup.sh
```

eval 侧（`tasks/desk_place_all/eval/`）：

```text
input_adapter.py            # 已有，三图观测组装复用
run_closed_loop.py          # 新增，两路线共用（--action-space joint|eef）
eef_ik_adapter.py           # 新增，EEF 位姿 → 关节命令 + 离线回灌验证入口
manifests/train_seen_60.json / held_out_60.json
results/<run_id>/<ckpt>/<mode>/results.jsonl + summary.json + videos/
```

server 侧：`starVLA/examples/desk01_sim_qwenoft/eval_files/run_policy_server.sh`（照搬
PickLift 模板；server 对动作空间无感知，按 ckpt 训练期 data config + 同 run
`dataset_statistics.json` 自动反归一化，无需为 EEF 改 server 代码）。

模型与 checkpoint 继续放 `playground/`，不进 git；两 run 的 probe / 正式 run_id 严格分离。

## 6. 阶段 S4-B：Qwen3.5-0.8B 接入门禁

### 6.1 轻量审计（下载完整权重前）

- 确认模型仓库 `Qwen/Qwen3.5-0.8B`，记录 revision、许可证、文件清单、参数口径；
- 确认 conda env `starVLA` 的 transformers 能加载 `Qwen3_5ForConditionalGeneration`
  （≥5.2.0），否则先记录升级方案；
- 确认 processor 三图输入策略与 224×224 下的实际 `pixel_values` 形状 / 图像 token 数、
  有无隐式 image splitting / 动态放大。

### 6.2 实模型契约（`probe_qwen35_0p8b_contract.py`）

权重经代理下载到 `starVLA/playground/Pretrained_models/Qwen3.5-0.8B`（playground 不参与
mutagen 同步，训练机各下一份或 rsync 搬运）。探针必须实测：

- `QWen3_5.py` wrapper 以 `base_vlm: ./playground/Pretrained_models/Qwen3.5-0.8B` 加载
  0.8B 成功，实加载参数量与模型卡口径一致；
- 三路视图单样本固定顺序 wrist / left_rear / right_rear，batch 1 和 2 均可前向；
- 回退 action token `"🔍"` 为单 token（否则注册专用 special token 并重建 tokenizer）；
- hidden states 带梯度；8 个 action token → `[B,8,H]`；
- **action head 双维度契约：`[B,8,6]` 与 `[B,8,7]` 都完成 forward + backward**，VLM /
  视觉塔 / 投影层 / action head 均有有限非零梯度，全参可训、LoRA 参数量 0；
- state 离散化前缀路径：6 维与 7 维 state 都能生成合法 prompt；
- 弧度归一化往返误差 ≤ `1e-6 rad`（EEF 位置通道同理 ≤ `1e-6 m`）；
- 临时 checkpoint + processor + tokenizer 可被 policy server 重载；
- 记录 `torch.cuda.max_memory_allocated` 峰值，作为 S4-C batch 估算依据。

### 6.3 数据接入（data_registry）

1. **joint 路线**：现有 `DESK01JointDataConfig` 保持 6 维不变；把 mixture
   `so101_desk_place_all_tricam` 的数据集从 `..._v2_tricam_white_20260717` **改指向
   `..._v21_tricam_white_20260718`**（v2 旧集与 DataConfig 存在视频键 / EEF schema 代差，
   v2.1 起完全对齐）。
2. **EEF 路线（新增）**：新 DataConfig，`robot_type = "so101_desk_place_all_eef"`，
   mixture `so101_desk_place_all_tricam_eef` 指向同一 v2.1 数据集：
   - `state_keys = [state.eef_position, state.eef_rotation, state.eef_gripper]`；
   - `action_keys = [action.eef_position, action.eef_rotation, action.eef_gripper]`；
   - `state_key_dims / action_key_dims = {eef_position: 3, eef_rotation: 3, eef_gripper: 1}`
     （policy server 反归一化切片依赖）；
   - 归一化全 `min_max`；`action_indices = range(8)`；`video_keys` 与 joint 版相同；
   - `embodiment_tag = NEW_EMBODIMENT`（`unnorm_key: new_embodiment`）。
3. `probe_loader.py` 对两条路线各跑一次：joint 断言 state `(1,6)` / action `(8,6)`，
   EEF 断言 state `(1,7)` / action `(8,7)`，图像 3×224×224、`robot_tag=new_embodiment`。

## 7. 阶段 S4-C：两卡显存与吞吐探针

要点：

- 双卡 BF16 全量微调 + DeepSpeed ZeRO-2 起步；按 40GB 级稳定运行验收：**每卡
  `max_memory_allocated` / `max_memory_reserved` / `nvidia-smi` 三指标峰值均 ≤38 GiB**；
- batch 搜索恒等式 `per_device_batch × 2 GPU × grad_accum = 64`，顺序
  4×2×8 → 2×2×16 → 1×2×32 →（ZeRO-3 从 batch 4 重搜）；
- **改梯度累积必须同步两处**：训练 yaml `trainer.gradient_accumulation_steps` 与本次
  accelerate 实际引用的 DeepSpeed JSON；用 `probe_deepspeed_accumulation.py` 实测
  GA 边界与 effective batch=64，不凭代码读下结论；
- 探针流程：5 updates（初始化/前后向/同步/保存）→ 50 updates（稳定显存、`seconds/update`、
  数据等待）→ probe ckpt 由 policy server 加载 → 2 条闭环连通 smoke（只验协议与单位）；
- **两路线探针策略**：显存探针以 joint 路线为主（action_dim 6→7 对显存影响可忽略，
  state 前缀多 1 维离散 token 影响同样可忽略）；EEF 路线在 joint 探针定下的 batch 配置上
  跑 5-update 连通 + 单卡 1-batch 峰值确认即可，不重复完整搜索；
- 预计训练时长 = `目标 updates × 稳定 seconds/update`（方案 B 串行则 ×2）。

## 8. 阶段 S4-D：正式全量微调（两个 run）

### 8.1 数据与命名

```text
共用: dataset desk_place_all_lerobot_v21_tricam_white_20260718, unnorm_key new_embodiment
joint: data_mix desk01_sim_joint_tricam,  robot_type desk01_joint,  run_id so101_DESK01_sim_qwen35_0p8b_qwenoft_joint
eef:   data_mix desk01_sim_eef_tricam,    robot_type desk01_eef,    run_id so101_DESK01_sim_qwen35_0p8b_qwenoft_eef
```

`dataset_statistics.json` 每个 run 各自重算并存 run 根目录（EEF 与 joint 的 stats 键完全
不同），不得互用、不得复用任何旧 run。

### 8.2 训练配置基线（两 run 仅三处不同：`data_mix`、`action_dim`、`run_id`）

```yaml
framework:
  name: QwenOFT
  qwenvl:
    base_vlm: ./playground/Pretrained_models/Qwen3.5-0.8B
    attn_implementation: flash_attention_2   # 实际会被 QWen3_5.py 覆盖为 sdpa，见 §2.3
  action_model:
    action_dim: 6        # eef run 为 7
    state_dim: 6         # eef run 写 7（QwenOFT 不消费，仅作文档一致性）
    action_horizon: 8

datasets:
  vla_data:
    data_root_dir: ${DATA_ROOT_DIR}
    data_mix: so101_desk_place_all_tricam    # eef run: so101_desk_place_all_tricam_eef
    include_state: true
    action_type: abs_qpos                    # 归一为 "abs"，两路线的 action 列都是绝对量
    CoT_prompt: "Your task is {instruction}."
    video_backend: torchvision_av
    load_all_data_for_training: true

trainer:
  max_train_steps: 20100        # 以发布后实际帧数重算，见 §8.4
  num_warmup_steps: 1000
  save_interval: 2500
  gradient_accumulation_steps: 8   # 最终值以 S4-C 为准，并同步 DS JSON
  gradient_checkpointing: true
  lora_enable: false
  freeze_modules: ''
```

### 8.3 学习率与优化器（两 run 完全一致）

| 参数组 | 学习率 |
| --- | ---: |
| VLM 主干（`learning_rate.qwen_vl_interface`，整个 VLM 都在此组，`base` 为死值） | `3.0e-6` |
| action head（`learning_rate.action_model`） | `1.0e-4` |

AdamW、BF16、gradient clipping `1.0`、`cosine_with_min_lr` min `1.0e-6`、warmup 1000。
不在首轮搜索多组 LR。若 50-update 探针梯度爆炸，主干 LR 降 `1.0e-6`，不冻结主干。
监控参照 v1 教训：loss 应向 ~0.01 量级收敛；若长期 stall 在 ~0.4 量级，优先排查主干 LR
是否实际生效（写探针实测参数组 LR，不凭配置断言）。

### 8.4 训练量（两 run 相同）

```text
每 epoch optimizer updates = ceil(正式集总帧数 / 64)
目标 ≈ 8 epochs
```

若 v2.1 集帧数与 v2 集持平（~160771），则 2513 updates/epoch → 20100 updates。发布后按
实际帧数重算并写回本节。主要 checkpoint：step-2500 / 5000 / 10000 / 15000 / 20000 /
final。checkpoint 选择以闭环成功率为准；15000 后 held-out 下降视为过拟合，选更早点。

### 8.5 日志与中断恢复

每个正式 run 必须保存：

- 启动脚本、训练 YAML、accelerate YAML、DeepSpeed JSON 的快照；
- 完整 stdout/stderr 日志和 PID；
- 每个 optimizer update 的真实计数；
- loss、LR、gradient norm、吞吐、显存和数据等待时间；
- dataset statistics、processor、tokenizer 和 action token ID；
- 可恢复的 latest training state；
- 用于 policy server 的 consolidated BF16 checkpoint。

两个 run 的日志与 ckpt 目录严格按 run_id 分离；中断只能同 run 同配置恢复，配置变更必须
新 run_id，不能静默续训。

## 9. 阶段 S5-A：闭环基础设施

### 9.1 policy server（两路线共用脚本，不同 ckpt）

`run_policy_server.sh` 照搬 PickLift 模板：加载选定 ckpt + 同 run processor/tokenizer +
同 run `dataset_statistics.json`，`unnorm_key=new_embodiment`。server 按 ckpt 内训练期
config 的 `data_mix → robot_type → DataConfig` 自动重建训练期 transform 并反归一化——
**joint ckpt 返回 `[1,8,6]` 弧度关节量，EEF ckpt 返回 `[1,8,7]` 绝对位姿，server 代码
零修改**。metadata 须含 run_id、checkpoint、action_chunk_size、stats 路径；client 启动
时逐项断言（尤其 action 末维 6/7 与 `--action-space` 参数一致）。

### 9.2 eval client（`run_closed_loop.py`，两路线共用）

- 必须 import 采集同款 `tasks/desk_place_all/scene.py::make_env()`，不复制场景；
- 观测组装复用 `eval/input_adapter.py`（三图顺序 wrist / overhead_left / overhead_right
  相机 → 对应数据集键 wrist / left_rear / right_rear）；
- 请求体：`{"image": [三图], "lang": scene_instruction, "state": <见下>}`；
- **state 组装按路线分支**：
  - joint：观测 `qpos_rad`（6 维）直接送 server（归一化在 server 侧 transform 内完成）；
  - EEF：client 用**与 recorder 完全相同**的 FK / 欧拉约定（`mj_kinematics` 到 TCP site +
    `mat_to_euler`）现场计算 7 维 `eef_state`。实现必须直接复用
    `tasks/common/recorder.py::mat_to_euler` 与 expert.py 的 `_eef_from_joints` 逻辑
    （抽公共函数，不复制粘贴），保证训练 / 推理 state 分布一致；
- chunk-level 闭环：每 8 个仿真 step 重新请求；action 非有限或 shape 错误 → 该 episode
  立即记失败；episode 上限 600 steps；成功判据始终来自 `scene.py`，成功提前结束；
- 全链路弧度，严禁 legacy `leader_action_to_sim_qpos` / dataset-units 转换。

### 9.3 joint 路线动作执行

server 返回弧度关节 action，仅 clip 到 MuJoCo action space 关节边界并计数，逐步下发。

### 9.4 EEF 路线动作执行（`eef_ik_adapter.py`，本计划关键新增）

模型输出 `[8,7]` 绝对位姿 chunk，逐步转关节命令：

1. RPY → 旋转矩阵 `R = Rz(yaw)·Ry(pitch)·Rx(roll)`；
2. 从 `R` 提取夹爪 approach 轴方向与绕轴 roll（与 `tasks/common/expert_lib.py::Arm` 的
   `approach_axis_local()` / `roll_for_axis()` 约定对齐）；
3. `Arm.solve_ik(target=xyz, start_q=当前 5 臂关节 warm start, roll, approach)` 求解
   5 臂关节（damped least-squares，位置阈值 1.5mm）；warm start 用上一步解保证连续性；
4. gripper 直通第 7 维；6 关节命令 clip 后下发；
5. **失败处理**：IK 位置残差 > 5mm 记一次 `ik_failure`，该步保持上一有效关节命令；
   连续 ik_failure ≥ 16 步（两个 chunk）则该 episode 记失败、`failure_reason=ik_divergence`；
6. 每步记录 `ik_resid`，进 `results.jsonl` 统计。

**离线回灌门禁（进闭环的前置条件）**：用正式集 `eef_action` 列逐帧回灌 IK 适配器，与同帧
`pos_action` 对比：

- TCP 位置误差 P99 ≤ 3mm（FK(IK 解) vs FK(pos_action)）；
- 5 臂关节角误差 P99 ≤ 0.05 rad（注意 5-DOF 冗余极少，误差大意味着 approach/roll 提取
  有误或落入另一 IK 分支）；
- gripper 通道零误差；
- 回灌覆盖 ≥ 50 条 episode 全帧，报告写入 eval 目录并进 git。

阈值若不达标，先修 approach/roll 提取与分支选择，不得放宽阈值进闭环。

## 10. 阶段 S5-B：固定评测 manifest（两模型共用同一套）

- `train_seen_60.json`：从正式 `collection_manifest.json` 抽 60 条训练 seed，六个
  `(N,盒型)` 各 10，评测前冻结；
- `held_out_60.json`：seed 段 `200000+` 生成 60 条，六个 `(N,盒型)` 各 10，不按 policy
  成败筛 seed；脚本专家同 manifest 可行成功率 ≥95% 后冻结；
- **两个模型必须用完全相同的冻结 manifest 评测**（同 seed 逐条可比）；manifest checksum
  记入两 run 的 summary.json。

## 11. 阶段 S5-C：checkpoint 筛选与双模型对比闭环

每个模型独立走完筛选漏斗：

1. **连通 smoke**：每待筛 ckpt 跑 2 条（joint 断言 `[1,8,6]`、EEF 断言 `[1,8,7]` + IK
   适配器链路 + results/视频落盘）；
2. **快筛**：step-5000/10000/15000/20000 × (train-seen 12 + held-out 12)，held-out 优先
   取前二；
3. **复筛**：前二 ckpt × (30+30)，定唯一最终 ckpt；
4. **最终**：最终 ckpt × (60+60=120)。

### 11.1 对比报告（本计划新增交付物）

两模型最终 eval 完成后，产出对比报告（写入本文档 §16 或独立
`eval/results/JOINT_VS_EEF_REPORT.md`）：

- 同 manifest 成功率对比 + 95% Wilson CI（总体 / train-seen / held-out / N=1/2/3 /
  盒型 / 形状 / 颜色分组）；
- 逐 seed 胜负矩阵（both-success / both-fail / joint-only / eef-only）；
- 失败模式分类对比（抓取失败 / 放置偏差 / IK 发散 / 越界裁剪 / 超时）；
- EEF 专项：`ik_resid` 分布、`ik_failure` 率（目标 <1%）；
- 延迟与 action 裁剪统计对比；
- 结论：两种动作表示在本任务的优劣与后续路线建议。

## 12. 指标与结果格式

每条 `results.jsonl` 至少记录：

```text
run_id / checkpoint / mode / episode_index / seed / SceneSpec / instruction
success / steps / num_blocks / num_correctly_placed / per_block_final_metrics
action_clip_count / non_finite_action / policy_requests / mean_policy_latency_ms
video_path / failure_reason
action_space                   # "joint" | "eef"（本计划新增）
ik_failure_count               # eef 路线；joint 恒 0（本计划新增）
ik_resid_mean / ik_resid_p99   # eef 路线（本计划新增）
```

`summary.json` 至少汇总：

- train-seen 与 held-out 总成功率及 95% Wilson 置信区间；
- N=1/2/3、中盒/大盒和六个 `(N,盒型)` 成功率；
- 盒子颜色、物块形状和物块颜色分组成功率；
- 平均/中位完成 steps；policy 延迟和 action 裁剪统计；
- 失败原因计数和失败视频索引；
- run_id、checkpoint、dataset、eval manifest checksum、action_space；
- （EEF）ik_resid 分布与 ik_failure 率。

能力目标（每个模型单独适用，不作为落盘有效性替代）：

| 指标 | 首轮目标 |
| --- | ---: |
| train-seen 总成功率 | ≥80% |
| held-out 总成功率 | ≥60% |
| held-out N=3 成功率 | ≥40% |
| 非有限 action | 0 |
| EEF ik_failure 率 | <1% |
| 结果落盘完整率 | 100% |

未达标必须保留完整结果，不得删失败 episode 或重选 seed。

## 13. Go / No-Go 清单

### 13.1 允许模型接入开发

- [ ] v2.1 正式集采集完成、自动门禁通过、人工验收、原子发布；
- [ ] EEF 列专项探针通过（RPY 无 wrap 或已决策改 rotation_6d；FK 一致性通过）；
- [ ] Qwen3.5-0.8B 轻量审计完成（参数口径 / 三图 / 许可证 / transformers 版本）；
- [ ] 开训前重新确认两台服务器资源与进程。

### 13.2 允许短训练探针

- [ ] 完整权重实加载参数量与 0.8B 口径一致；
- [ ] processor 224 三图契约通过（形状 / token 数 / 无隐式 split 记录在案）；
- [ ] 🔍 action token 单 token（或已注册专用 token）；8 个 action token 对齐；
- [ ] action 输出 `[B,8,6]` 与 `[B,8,7]` 双契约通过，梯度审计通过；
- [ ] joint 与 EEF 两条 loader 契约通过（(1,6)/(8,6) 与 (1,7)/(8,7)）；
- [ ] 弧度 / 米归一化往返通过；
- [ ] probe ckpt 被 policy server 重载通过。

### 13.3 允许正式训练（每个 run 独立勾选）

- [ ] 50-update 双卡探针无 OOM / NaN / 同步错误；
- [ ] yaml 与 DeepSpeed JSON 梯度累积一致、effective batch 实测 64；
- [ ] 双卡三种显存峰值指标均 ≤38 GiB；
- [ ] 训练时长与磁盘估算按实测更新；
- [ ] probe 与正式 run_id 分离；
- [ ] 开训时 GPU 分配（方案 A / B）已按当时实测确定并记录。

### 13.4 允许正式闭环（每个模型独立勾选）

- [ ] ckpt 由 policy server 加载、metadata / stats / tokenizer checksum 一致；
- [ ] manifest 已冻结且两模型共用（checksum 一致）；
- [ ] held-out 专家可行性 ≥95%；
- [ ] （EEF）离线 IK 回灌门禁通过（§9.4 阈值）；
- [ ] 2 条连通 smoke 落盘正确。

### 13.5 允许归档

- [ ] 两模型各 120 条最终闭环完成，results/summary 一致；
- [ ] 对比报告完成（§11.1）；
- [ ] 训练配置、日志、stats、ckpt、manifest checksum 齐全；
- [ ] `tasks/desk_place_all/README.md` 与 `tasks/README.md` 状态看板更新。

## 14. 失败回退路线

### 14.1 通用条目（两路线均适用）

| 失败点 | 首选处理 | 禁止处理 |
| --- | --- | --- |
| Qwen3.5-0.8B processor 尺寸策略不清晰 | 固定 224 起步并记录实际 token / pixel shape | 训练和 eval 使用不同 resize 或隐式动态放大 |
| Qwen3.5-0.8B 不能表达三个独立视图 | 最小适配 wrapper，确保三图都进入 processor 并影响 hidden states | 只喂一张图、丢弃视图或把三图拼成一张 |
| action token 被拆分 | 注册专用 special token 并重建 tokenizer | 靠字符串长度猜 token 数 |
| 两卡显存超过 38 GiB | 依次回退 batch 2、1 并同步增加梯度累积；仍失败则重测 ZeRO-3 | 只因未触发 A40 OOM 就宣称 40GB 稳定 |
| ZeRO-2 在 batch 1 仍不通过 | 切换 ZeRO-3 并从 batch 4 重新探针 | 直接沿用旧 4B 配置而不实测 |
| loss NaN | 检查数据、梯度、LR；主干 LR 降至 `1e-6` | 冻结主干后继续称为全量微调 |
| train-seen 高、held-out 低 | 选择更早 checkpoint，记录过拟合 | 重选 held-out seed |
| N=3 明显失败 | 按逐物块指标定位遮挡、记忆或误差累积 | 只报告总体成功率 |
| policy action 越界 | 记录裁剪和原始 action，检查 stats/单位 | 在 eval 中加入未记录的动作平滑美化结果 |

### 14.2 EEF 专项条目

| 失败点 | 首选处理 | 禁止处理 |
| --- | --- | --- |
| EEF 列存在 RPY ±π wrap | EEF 归一化改 `rotation_6d`（参考 `gr00t_lerobot/data_config.py` 的 eef_rotation 配置），重跑 loader 契约 | 对 wrap 帧做手工"修复"或删帧 |
| 离线 IK 回灌不达标 | 修 approach/roll 提取与 IK 分支选择（参考 fridge S2 的换分支经验）；确认 TCP site 与 recorder 一致 | 放宽阈值直接进闭环 |
| 闭环 ik_failure 集中出现 | 检查模型输出位姿是否出工作区 / 训练归一化范围，对照 `ik_resid` 与 action 裁剪记录定位 | 在 client 加未记录的位姿平滑 / 投影美化结果 |
| EEF 模型 loss 正常但闭环远差于 joint | 先离线回放对比（数据集 eef_action 回灌 vs 模型预测回灌），区分"表示学不好"与"IK 执行损耗" | 直接归因于动作表示并下结论 |
| 仅一条路线达标 | 对比报告如实记录，不达标路线按 §14 各条目逐项排查后决定是否二轮 | 只报告达标路线 |

## 15. 执行顺序

```text
v2.1 采集完成 → 自动门禁 → 人工视频验收 → 原子发布
  -> EEF 列专项探针（RPY wrap / FK 一致性 / 范围审计）
  -> Qwen3.5-0.8B 轻量审计 → 代理下载权重 → contract probe（6/7 双契约）
  -> data_registry：joint mixture 改指 v2.1 + 新增 EEF DataConfig → 双 loader 契约
  -> 双卡 5-update / 50-update 显存吞吐探针（joint 为主，EEF 连通确认）
  -> 实测 GPU 空闲 → 定方案 A（并行）或 B（串行 joint 先行）→ 两个 run 正式训练
  ->（与训练并行）冻结 manifest；开发 run_closed_loop.py + eef_ik_adapter.py
  -> EEF 离线 IK 回灌门禁
  -> 每模型：连通 smoke → 12+12 快筛 → 30+30 复筛 → 60+60 最终闭环
  -> 双模型对比报告 → 归档、更新任务卡与看板
```

每个门禁独立启动与验收，不合并成不可审计的长命令。
