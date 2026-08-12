# SO101 形态变体可行性验证

实验日期：2026-08-12

状态：正式可行性实验完成；产物已迁移并复验

建模模式：`kinematic_proxy_v1`

## 结论

在不修改 DESK01 场景、scripted expert、Recorder 和 6 维 absolute-joint 控制合同的前提下，
同一套流程能够生成、驱动并采集同拓扑 SO101 形态代理。9 个变体均通过 build、场景、驱动、
IK、5-seed plan-only 和三视角人工检查；8 个变体通过正式 D2 动态门禁并各完成 3 条数据集
proof。最低可行性条件成立，`summary.json` 记录为 `feasibility_demonstrated=true`。

唯一未通过全链路的变体是 `link_short`：它在 24 个 prepared execution 中达到 19 次
Success@2，即 79.17%，比 80% 门槛少 1 次成功。artifact 将其固定归因为
`controller_or_contact`。该结果是可靠性门槛失败，而不是模型不可编译、机械臂不可驱动或数据
损坏；按预先约定停止其 dataset proof，因此不存在 `link_short` pilot 数据集。

本实验只证明参数化形态代理的工程可行性。它没有使用冻结 VLA checkpoint，也没有证明对真实
异构机械臂的跨本体泛化。

## 权威产物

87 服务器上的唯一权威根目录为：

```text
/work/pengkun/so101-vla-migration/artifacts/morphology/202608120111_so101_morphology_feasibility
```

这是项目 owner 在 2026-08-12 为 morphology 研究明确指定的隔离路径，属于对工作区常规
`artifacts/tasks/` 与 `artifacts/datasets/` 布局的本研究例外；目的是避免与既有 DESK01 生产
产物混放。

该目录包含实验合同、源码状态、9 个模型、9 组三视角证据、全部结果和 8 个内置数据集：

```text
202608120111_so101_morphology_feasibility/
├── experiment.json
├── source_state.json
├── RUN_RECORD.md
├── relocation.json
├── visual_review.json
├── summary.json
├── models/
├── renders/
├── results/
├── failures.jsonl
├── datasets/
└── logs/
```

迁移后旧 task run 目录已删除，旧 `artifacts/datasets/sim/desk01/` 下也不存在本实验的 morphology
pilot。原实验 JSON/JSONL 中的绝对路径均已改为新根目录；排除两份不可改写的历史 console log
和迁移后新增的历史映射 `relocation.json`，56 个唯一绝对路径引用全部存在。8 个数据集已在新位置
重新执行后验审计并全部通过；迁移检查摘要记录在 `relocation.json`，原 full run 的各数据集
`meta/validation_report.json` 保留原文，没有伪装成迁移时新生成的报告。

根目录占用约 167 MiB，其中数据集约 164 MiB。`console_smoke.log` 和 `console_full.log` 仍保留
实际执行时的旧路径，作为历史运行证据，不应据此继续使用旧目录。

## 变体和建模合同

| variant | L | 腕部父坐标系 x 偏置 | R | 角色 |
| --- | ---: | ---: | ---: | --- |
| `so101_ref` | 1.00 | 0 mm | 1.000 | reference |
| `link_short` | 0.90 | 0 mm | 1.000 | 单因素 |
| `link_long` | 1.10 | 0 mm | 1.000 | 单因素 |
| `wrist_left` | 1.00 | -10 mm | 1.000 | 单因素 |
| `wrist_right` | 1.00 | +10 mm | 1.000 | 单因素 |
| `range_narrow` | 1.00 | 0 mm | 0.850 | 单因素 |
| `range_wide` | 1.00 | 0 mm | 1.150 | 单因素 |
| `combo_interp` | 1.03 | +3 mm | 0.955 | 形态参数凸包内组合点 |
| `combo_extra` | 1.15 | +15 mm | 0.800 | 非门禁外推压力点 |

- `L` 同时缩放 shoulder-to-elbow 和 elbow-to-wrist 的 child-body anchor vector，并移动完整
  distal subtree。
- 腕偏置移动完整 `gripper` body，因而 wrist-roll、夹爪、TCP 与腕部相机共同移动。
- 非零形态位移使用命名的 massless visual/collision capsule 连接；夹爪、显式质量、惯量、控制
  增益和 force limit 沿用源 SO101。
- `R` 只作用于前五个 arm joints，以共享 home 为中心缩放 joint/actuator 有效交集；夹爪范围
  不变。
- 所有变体保持 `nq=nv=nu=6`、`5R + 1 gripper` 拓扑、关节名称与顺序。
- `observation.eef_state` 和 `eef_action` 仍为 base-frame TCP FK。尤其 `eef_action` 是 6 维
  absolute joint target 的 FK 投影，不是独立执行的 Cartesian action。

源模型 SHA-256 为
`21fafe9caca99b851e1baf2c9211a4aa6d3d46175d6c51a672724fd4a8d84059`，资产树
SHA-256 为 `48bc8ba86422241f8b7937f27a7662dfb1a725af66b0a66bc07040108ce67b23`；
正式运行使用 MuJoCo 3.5.0。

## 验证协议

执行顺序为 `init → smoke → 人工检查 contact sheet → approve-visuals → full`。任何阻断阶段失败
只停止该变体的下游；`combo_extra` 始终为非门禁压力点。

1. build：编译、名称与维度、home/range、质量/惯量、TCP/相机 subtree、模型哈希。
2. scene/render：reset 与 settle、初始接触/穿透/物体漂移、三相机可视性和人工检查。
3. drive：arm 2.0 秒平滑驱动；夹爪完整 stroke 使用 5.5 秒，以同时满足完整开合和低于 80%
   force limit 的门禁；回 home 误差不超过 0.02 rad。
4. kinematics：固定目标 FK→IK，residual 不超过 1.5 mm，并记录 joint margin 与 Jacobian
   condition。
5. smoke planning：D2 `fixed_boxes`，seeds 300000–300004，门槛 80%。
6. 正式 D2：`initial_clearance_guided`，seeds 300000–300029，至少 20 个 prepared execution，
   Success@2 不低于 80%。
7. D1 stress：只对 `so101_ref`、`combo_interp`、`combo_extra` 运行，非门禁。
8. dataset proof：通过 D2 的每个变体收集 3 个成功 episode，并复验 Parquet、trace、三路主视频、
   preview、checksum、finite/range 和 EEF-FK 一致性。

## 结果

### 前置门禁

- build 9/9；scene 9/9；smoke 9/9；人工视觉 9/9 approved。
- plan-only 共 44/45 prepared；只有 `combo_interp` 为 4/5，其余均为 5/5。
- drive 99/99 tests：最大 target error 0.000368 rad，最大 force fraction 0.565，最大最终 home
  error 0.000405 rad；无非预期 robot-environment contact 和 MuJoCo warning。
- IK 288/288：最大 TCP residual 1.4977 mm；跨变体最大 p95 Jacobian condition 18.57。
- scene 最大 penetration 19.03 μm，最大 block drift 0.624 μm，robot-environment contacts 为 0。
- 三视角人工检查未发现严重断裂、穿插或出画；`link_short` 的轻微 proxy mesh overlap 已显式
  记录，因此不能把这些模型描述为 system-ID 级真实动力学。

### D2 正式动态门禁

| variant | prepared / attempts | planning | Top-1 | Success@2 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| `so101_ref` | 27/30 | 90.00% | 20/27 | 24/27（88.89%） | pass |
| `link_short` | 24/30 | 80.00% | 14/24 | 19/24（79.17%） | fail |
| `link_long` | 28/30 | 93.33% | 19/28 | 23/28（82.14%） | pass |
| `wrist_left` | 26/30 | 86.67% | 21/26 | 24/26（92.31%） | pass |
| `wrist_right` | 26/30 | 86.67% | 17/26 | 23/26（88.46%） | pass |
| `range_narrow` | 24/30 | 80.00% | 15/24 | 21/24（87.50%） | pass |
| `range_wide` | 27/30 | 90.00% | 19/27 | 23/27（85.19%） | pass |
| `combo_interp` | 27/30 | 90.00% | 17/27 | 23/27（85.19%） | pass |
| `combo_extra` | 27/30 | 90.00% | 16/27 | 22/27（81.48%） | pass |

9 个变体合计 270 attempts、236 prepared、202 Success@2。合并比例只用于运行描述，不作为跨
本体主指标；正式 benchmark 应使用逐本体结果、paired comparison 与置信区间。

D1 非门禁压力测试结果：reference 24/30（80.00%），`combo_interp` 25/30（83.33%），
`combo_extra` 23/27（85.19%）。

### 数据集 proof

| variant | episodes | frames | collection attempts / prepared | 后验审核 |
| --- | ---: | ---: | ---: | --- |
| `so101_ref` | 3 | 1,803 | 4/3 | pass |
| `link_long` | 3 | 1,812 | 4/3 | pass |
| `wrist_left` | 3 | 1,817 | 4/3 | pass |
| `wrist_right` | 3 | 1,806 | 5/4 | pass |
| `range_narrow` | 3 | 1,769 | 8/4 | pass |
| `range_wide` | 3 | 1,930 | 5/4 | pass |
| `combo_interp` | 3 | 1,745 | 6/5 | pass |
| `combo_extra` | 3 | 1,764 | 4/3 | pass |

总计 24 episodes、14,446 帧、40 attempts。24 个 Parquet、24 个 expert trace、72 个主相机
视频和 24 个 preview 均通过完整性检查；最大 EEF-FK 重算误差为
`2.34450205e-7 m`。pilot 日志中的 “prepared 少于 20” 只是 3-episode 数据 proof 的小样本提示，
不能与上表独立执行的正式 D2 可靠性门禁混为一谈。

## 运行与复现说明

smoke 用时约 11 分钟，full 用时约 3 小时 9 分钟。full 日志没有 traceback、runtime error、
MuJoCo warning 或 NaN；有 24 次 preview 编码将 961 px 宽度补齐为 962 px 的 FFmpeg 提示，
不影响主视频与帧对齐。

下列命令是后续运行的推荐模板，不是 artifact 中保存的原始 argv。必须为新实验生成一个尚不
存在的 run ID，不能把 `init` 再指向上面的正式产物目录；同时在 87 上选择当时空闲的 EGL
device，并让 dataset root 位于 run root 内：

```bash
cd /work/pengkun/so101-vla-migration/so101-vla-project

MORPH_RUN_ID="$(date +%Y%m%d%H%M)_so101_morphology_feasibility"
MORPH_RUN_ROOT="/work/pengkun/so101-vla-migration/artifacts/morphology/$MORPH_RUN_ID"
MORPH_DATA_ROOT="$MORPH_RUN_ROOT/datasets"
NEXUS_PYTHON=/work/pengkun/so101-vla-migration/so101-nexus-mujoco/.venv/bin/python
MORPH_EGL_DEVICE=7  # 运行前按实时资源替换为可用 device

"$NEXUS_PYTHON" -m tasks.desk01.morphology_feasibility init \
  --output-dir "$MORPH_RUN_ROOT"

env MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$MORPH_EGL_DEVICE" \
  "$NEXUS_PYTHON" -m tasks.desk01.morphology_feasibility smoke \
  --output-dir "$MORPH_RUN_ROOT"

"$NEXUS_PYTHON" -m tasks.desk01.morphology_feasibility approve-visuals \
  --output-dir "$MORPH_RUN_ROOT" \
  --reviewer "<reviewer>" \
  --review-notes "<review notes>"

env MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$MORPH_EGL_DEVICE" \
  "$NEXUS_PYTHON" -m tasks.desk01.morphology_feasibility full \
  --output-dir "$MORPH_RUN_ROOT" \
  --dataset-root "$MORPH_DATA_ROOT"
```

如果人工检查拒绝某个技术 smoke 已通过的变体，在 `approve-visuals` 命令中重复添加
`--reject-variant <variant_id>`。工具拒绝覆盖非空 run/stage/dataset 目录；中断后不要手工拼接
不完整数据集。

服务器同步目录不包含 `.git`，所以 `source_state.json` 的 Git 状态字段为 error；它只可证明
10 个关键源码文件、源 MJCF 和资产树的 SHA-256，不能证明当时的 commit 或 clean worktree。
正式运行使用的 morphology module SHA-256 为
`9f4ff13419d33f6f2d097857b51d029cd14be3564c6965ae94796ac390a410b1`。运行后新增的完整性硬化
已经通过单测和旧 artifact 兼容性检查，但不能倒推为本次物理运行时的源码哈希。

## 论文表述边界

- 可表述：同拓扑、参数化 SO101 morphology proxy 能复用统一场景、adaptive expert、数据合同和
  质量门禁；link、wrist、range 与组合 OOD 点可被独立控制和诊断。
- 不可表述：这些 proxy 具有真实机械臂 system-ID 动力学，或本实验已经验证 frozen VLA 的
  zero-shot cross-embodiment generalization。
- `combo_interp` 是形态参数空间的凸包内点。只有策略训练包含 reference 与六个 OFAT anchors
  时，策略结果才可称为 multi-morphology interpolation；ref-only 训练时应称 compositional OOD。
- 本实验只提供 3-episode pipeline proof，不是 VLA 训练集规模结论。
