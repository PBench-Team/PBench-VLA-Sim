# Toaster

SO101 面包机任务只维护四个编号布局和 `task0`～`task9`。专家是**回放 `toaster_v21` 真机
轨迹**，不再有规划器。两只容器使用 CAD 开孔拼接为一个组件；槽内面包倾斜 20°，顶部朝
机械臂——注意真机槽的倾角约 49°，这个差异是当前唯一的物理阻碍，见
[`ACTION_SPEC.md`](ACTION_SPEC.md) 1.2。

本文件维护稳定的场景、任务和执行合同。当前通过率、失败格子和 S3 门禁见
[`S2_STATUS.md`](S2_STATUS.md)；真机数据事实与迁移合同见
[`ACTION_SPEC.md`](ACTION_SPEC.md)。自动成功只表示任务终态成立，不能替代人工审片。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `layout.py` | 四个场景坐标的唯一来源 |
| `catalog.py` | 指令、初态和原子步骤序列的唯一来源 |
| `instance.py` | 把 catalog 的语义初态落成具体物体位姿，含面包片摆放抖动 |
| `environment.py` | 编译模型、reset、相机 |
| `replay/clips.py` | 读 `tasks/assets/toaster/real_clips/` 的 baked 真机 clip |
| `replay/retarget.py` | 物体位移补偿 + 5 自由度 IK，产出控制率关节目标 |
| `replay/correction.py` | 在仿真里量出每个失败步骤自己的局部修正量 |
| `replay/runner.py` | 执行、按需修正，并用 `success.evaluate_task` 判定 |
| `expert/probe.py` | 单案例探针，负责三视角录像 |
| `success.py` | 成功判据与保持/回位检查 |
| `validation.py` | 静态初态验证 |
| `s2.py` / `cli.py` | S2 批量门禁与命令行入口 |

## 布局

编号严格对应四张参考图，`+X` 向桌面右侧，`+Y` 远离机械臂。坐标按 `toaster_v21` 真机
数据集配准，不是照片目测值。

| ID | 面包机中心 XY（m） | 容器组件中心 XYZ（m） | 对应真机 episode |
| --- | --- | --- | --- |
| `0` | `(0.124, 0.331)` | `(-0.116, 0.270, 0.005)` | `000000`–`000121` |
| `1` | `(0.070, 0.342)` | `(-0.128, 0.165, 0.005)` | `000122`–`000148`、`000288`–`000429` |
| `2` | `(0.075, 0.330)` | `(0.166, 0.144, 0.005)` | `000149`–`000220` |
| `3` | `(-0.045, 0.327)` | `(0.140, 0.243, 0.005)` | `000221`–`000287` |

`layout.py` 是场景坐标的唯一来源。**面包机和容器是固定的**——真机就这四个摆法,布局坐标
不参与随机化。会变的是**面包片**：人每次放进座位的位置都差几毫米,由
`instance.sample_slice_jitter` 按座位类型采样（容器 `along ±12 mm`、烤槽 `±4 mm`,两者
`across ±1 mm`),回放的抓取锚点会跟着面包走。窗口的标定见
[`DIVERSITY_PLAN.md`](DIVERSITY_PLAN.md) 4。

真机只有这四个场景；`000181`–`000220` 仍属 layout2，
只是面包机在采集过程中被逐渐推向左侧，因此布局坐标对单条 episode 只是近似值——回放时按
每条 episode 自己反解的物体位置补偿。配准方法见 [`ACTION_SPEC.md`](ACTION_SPEC.md) 1.1。

## 任务

| ID | 原子序列 | 适用布局 |
| --- | --- | --- |
| `task0` | 前盒面包→左槽；后盒面包→右槽 | 0 1 2 3 |
| `task1` | 左槽面包→后盒；右槽面包→前盒 | 0 1 2 3 |
| `task2` | 按黑色按钮 | 0 1 2 3 |
| `task3` | 按白色按钮 | 0 1 2 3 |
| `task4` | 灰色滑杆向下 | 0 1 |
| `task5` | 灰色滑杆向上 | 1 2 |
| `task6` | 前盒面包→右槽；滑杆向下；按黑色按钮 | 0 1 2 |
| `task7` | 按白色按钮；滑杆向上；左槽面包→后盒 | 0 1 2 |
| `task8` | 前盒面包→左槽 | 0* 1 2* 3 |
| `task9` | 右槽面包→后盒 | 1 3 |

**任务不是四布局全覆盖。** `toaster_v21` 没采过、也无法从本布局其他 episode 派生的 8 个
`(布局, 任务)` 组合本项目**不实现**：没有 clip、没有 S2 案例、也不做设计。逐格的真机 episode
数见 [`ACTION_SPEC.md`](ACTION_SPEC.md) 1.1.1。

范围由 `catalog.py` 的两张表声明，`layouts_for_task` 返回并集，`s2.py` 按它枚举案例，
`probe` 遇到范围外组合直接拒绝：

- `REAL_DATASET_LAYOUTS`：真机采过的格，是**数据事实**，不因实现范围变化而改动。
- `DERIVED_LAYOUTS`：上表标 `*` 的格。没有自己的 episode，但**是本布局某条 episode 的前缀**
  ——layout0 / layout2 的 `task0` 与 `task8` 初态 profile 相同，第一步就是 `task8` 的全部内容，
  在第一次放置后停下即可。clip 用 `replay.clips.DerivedFrom` 声明源任务与截断帧，截断帧由
  扫描选出（见 [`DIVERSITY_PLAN.md`](DIVERSITY_PLAN.md) 2）。这**不是跨布局借用**：动作是本
  布局自己的真机证据。

`catalog.py` 是指令、初态、原子顺序和适用布局的唯一来源。资产中的历史左右命名只允许
出现在 `instance.py` 的语义适配表中。

## 机械臂动力学

前五轴使用 Menagerie 模型解析出的 actuator `kv` 和 joint damping（`2.731` 和 `0.60`），
在 `tasks/assets/toaster/model.py` 里以 `ARM_ACTUATOR_KV` / `ARM_JOINT_DAMPING` 显式写出。
`kp=998`、`armature=0.028` 意味着阻尼比只有 `ζ≈0.24`，回放时能看到振铃；但把它们提到
`4.0 / 2.0` 会让 S2 从 34/40 掉到 18/40——每段 clip 的毫米级标定量是按这套动力学扫出来的，
换 plant 就失配。要动这两个数，必须同时重扫 `select_clips.py`。

S2 的 `config_snapshot.json` 从编译后模型逐关节读取实际值，不复制任务层常量。

## 专家：复现真机轨迹

专家不再规划动作，而是**回放真机轨迹**。`tasks/assets/toaster/real_clips/` 为每个
`(布局, 任务)` 保存一段 `toaster_v21` 的 episode：follower 实测的 30 Hz 六维关节序列，
外加若干**锚点**——手臂真正接触到物体的那些帧，以及那一帧物体在仿真世界系里的位置。

`tasks/toaster/replay/` 做这几件事：

1. `retarget.py` 按锚点算出每帧的平移量：抓取/释放帧上等于该物体的仿真位置减去真机位置，
   两端衰减到零，因此起止仍是真机自己的休息姿态。
2. 同一模块用 5 自由度阻尼最小二乘把平移后的位姿解回关节角。参考姿态先按方位角旋转
   （`Rz`），使 6 维目标落在 5 自由度手臂的可达子空间内；只约束位置的修正会拧坏腕部朝向，
   实测 8/75 对 37/75。
3. `runner.py` 在 home 与轨迹之间加一段限速插值，按 50 Hz 下发，最后用
   `success.evaluate_task` 判定。
4. 有步骤没做成时，`correction.py` 从这一趟的仿真状态里量出该步骤自己的偏差，写成一个
   独立的修正结点，只在这一步的行程上生效；`runner.py` 用新轨迹重跑（见
   [`ACTION_SPEC.md`](ACTION_SPEC.md) 3.7）。
5. 同一模块还量三件终态说不出来的事，逐案例写进 S2 报告：`mechanism_drive`（手推机构的力有
   多少沿着行程走，3.7.2）、`seat_impact`（面包在松手前撞座位多重、撞在多高，3.7.3）和
   `grasp_disturbance`（夹上之前面包被推了多远，3.7.4）。它们是选片判据和人工审片的对照量，
   不是成功判据。

单条 episode 只能测到物体的深度（面包中平面必须夹在两个指垫之间）和大致横向位置，
因此每段 clip 还带几个标定量：`toaster_bias_mm`、`container_bias_mm`、`grip_bias_rad`，以及
逐机构步骤的 `mechanism_bias_mm`——按键和滑杆没有锚点，是唯一没有自己标定的动作，见
[`ACTION_SPEC.md`](ACTION_SPEC.md) 3.4.1。
它们由离线扫描选出（选片 `202608261620_real_retarget/select_clips.py`，重扫标定
`202608271600_contact_realism/rescan.py`），量级在 10 mm 和 0.12 rad 以内。
扫描搜 `x/y/z` 三个分量——配准误差是三维的——并且在都通过的候选里挑**沿行程推**得最干净的
那个（`diagnostics.mechanism_drive`，见 [`ACTION_SPEC.md`](ACTION_SPEC.md) 3.7.2）。`grip_bias_rad` 补的是刚性面包的挤压：位置控制的夹爪按真机
指令闭到面包厚度时几乎不产生法向力，面包会在指垫间打转。

每格用的是**本布局自己的**真机 episode，或本布局某条 episode 的前缀；两者都没有的组合
直接不实现（见上文「任务」）。实际使用的 episode 号和标定量在 S2 报告的
`layouts.<id>.real_clips` 里。唯一的例外是 layout3 `task2`/`task3`——它们现在用的是
layout2 的 `ep000186`/`ep000187`，本布局自己的 7 条全都回放不干净，见
[`DIVERSITY_PLAN.md`](DIVERSITY_PLAN.md) 7。

`real_clips/` 根目录是**每个覆盖格子恰好一条**参考 clip，S2 用的就是它；
子目录 `real_clips/variants/` 是同一格子**其他也能干净回放的真机 episode**，
共 229 条覆盖 25 个格子，文件名 `layout{N}_{task}_ep{NNNNNN}.json`，
每条自带被验收时的那组标定。用 `clip_variants(layout_id, task_id)` 取，
没有变体的格子返回空元组。`clip_for` 和 `available_clips()` 的语义不受影响
（那个 glob 不递归）。这是行为多样性的主要来源，见
[`DIVERSITY_PLAN.md`](DIVERSITY_PLAN.md) 3。

批量导出新 clip 用 `tools/toaster_export_clips.py`（只在 Mac 上跑，真机数据集在那里）。

## 失败与视频合同

- 范围外的 `(布局, 任务)` 由 `probe` 直接拒绝，不建环境、不下发动作；S2 也不会枚举它们，
  而是记进报告的 `skipped_cases`。
- 执行期失败保留从初态到失败点的完整视频；失败轨迹不进入数据集。
- S2 视频按任务归档。每个案例输出
  `videos/<task>/layout<id>_three_view.mp4`，画面从左到右固定为
  `wrist`、`left_rear`、`right_rear`。
- 每个任务额外输出
  `videos/<task>/layouts_<ids>_three_view_vertical.mp4`，从上到下按命令中
  选定的布局顺序排列；未指定布局时固定为 layout0、1、2、3。
- 完整 S2 共输出 32 个案例视频和 10 个任务纵向总览，不再重复保存
  三个独立相机文件。

## 入口

```bash
python -m tasks.toaster catalog
python -m tasks.toaster probe --layout 0 --task task2 --output /tmp/task2.mp4
python -m tasks.toaster s2 \
  --output-dir artifacts/tasks/toaster/<timestamp>_four_layout_ten_tasks_s2

# 只验证 task2、task3 在 layout1、layout3 下的四个组合
python -m tasks.toaster s2 \
  --task task2 --task task3 \
  --layout 1 --layout 3 \
  --max-workers 4 \
  --output-dir artifacts/tasks/toaster/<timestamp>_task2_task3_layout1_layout3
```

S2 默认按所选组合并行执行，`--max-workers` 默认为 40、有效范围为 1–40，实际进程数
不会超过案例数。完整 S2 是**32 个案例**（4×10 减去 8 个既没采过也无法派生的组合）。
无显示的服务器上要设 `MUJOCO_GL=egl`，否则每个案例都会在录像阶段失败。
自动检查通过后仍需人工审核多视角视频，才允许进入 S3 专家采集。
