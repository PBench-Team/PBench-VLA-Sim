# DESK01 v2

DESK01 v2 是当前唯一有效的桌面连续夹取与分拣任务。任务包含 D1–D5 五个场景、9 个 task；
盒子使用冻结的命名布局，物块在标定可达域内连续随机。

## 场景与布局

| 场景 | task | 资产与目标 | 盒位 |
| --- | ---: | --- | --- |
| D1 | 0 | 蓝 L→蓝小盒；红方块→红小盒 | 蓝左、红右 |
| D1 | 1 | 红方块→蓝小盒；蓝 L→红小盒 | 蓝右、红左 |
| D2 | 0 | 黄长方体、蓝 L→红中盒 | 中后偏左 50 mm |
| D3 | 0 | 黄/蓝方块→蓝中盒；红 L 留桌 | 中后偏右 50 mm |
| D4 | 0–2 | 每个 task 四个专属物块分入红中盒与黄小盒 | 红左/黄右 20 条，再红右/黄左 30 条 |
| D5 | 0–1 | 两块入黄中盒、另外两块留桌 | 中右 20 条，再中左 30 条 |

权威定义：

- [`data/scenes.json`](data/scenes.json)：D1–D5 资产、task 级物块与 targets。
- [`layouts.py`](layouts.py)：命名盒位和 D4 受限物块域。
- [`data/collection_plan.json`](data/collection_plan.json)：逐 segment 的布局、采样模式、物体顺序、
  seed、attempt 上限和成功 episode 配额。

默认模式为 `task_layout`。D4 使用 `task_layout_restricted`，物块中心满足 `y <= 0.180 m`。
D1–D5 均只对目标物块按初始中心 x 升序夹取，x 相同时按 `block_id` 排序；非目标物块留在桌面。
盒位、质量门禁和成功判据不变。

## 执行与数据合同

- 从 `tasks/common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始；上一物体 retreat 是下一物体起点。
- DESK01 执行时只把前 5 个机械臂关节局部设为 `kv=4.0`、关节阻尼 `2.0`，抑制
  Menagerie 默认动力学被 25 Hz 阶梯目标激励后的逐帧振铃；轨迹插值、公共机器人资产、
  执行器力矩上限与夹爪参数保持不变。
- 全部物体完成后，不重置物体，碰撞检查回共享初始姿态。
- acquisition 双侧初始接触各 0.5 N、收缩后各 3 N；最大夹爪压入 5 mm。
- release 前连续 3 个 50 Hz 帧与机器人完全失联才判掉落；放置误差不超过 10 mm。
- 只有完整成功且通过接触、Parquet、trace、三路训练视频及可选 preview 的哈希审核的 episode
  才进入 LeRobot v2.1；分段合并时沿用同一审核合同。
- 每个 attempt 均写入 `meta/trials.jsonl`；manifest 逐 episode 保存 `layout_id`，并绑定
  `scene_catalog_sha256`。

抖动审核使用实际关节相对动作目标的双固定相机运动学投影，不以动作曲线或全画面光流代替实际
跟踪。连续至少 3 帧的 P90 反向修正达到 0.5 px 即拒绝；可同时输出带阶段和数值标注的视频：

```bash
python -m tasks.desk01_v2.jitter DATASET_ROOT --episode 0 \
  --output jitter.json --annotated-preview jitter_annotated.mp4
```

## 目录

```text
desk01_v2/
  data/scenes.json             D1–D5 权威场景目录
  data/collection_plan.json    权威分段采集计划
  catalog.py                   资产目录、指令与结构校验
  collection_plan.py           计划加载与合同校验
  layouts.py                   命名盒位与 D4 受限域
  layout.py                    物块随机化与几何门禁
  environment.py               MuJoCo 构建与成功判定
  validation.py                初态物理门禁
  pipeline.py                  layout → physics → continuous plan
  planning/                    连续抓取、排布、顺序与碰撞规划
  expert/                      执行、fallback、录制、采集、计划执行与合并
  preview.py                   D1–D5 多视角布局确认图
  cli.py / probe.py            统一入口与固定 seed 诊断
```

## 命令

```bash
# 纯 Python 校验目录和指令
python -m tasks.desk01_v2 catalog

# 按权威计划采集完整 D1-D5；输出根目录必须不存在
MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01_v2 collect-all \
  --output-root "$DATA_ROOT_DIR" --workers 3

# 按权威计划顺序采集一个 task；D4/D5 会自动按 20→30 分段并合并
MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01_v2 collect-plan \
  --scene D4 --task 0 \
  --output-dir "$DATA_ROOT_DIR/D4/task0_lerobot_v21"

# 固定 seed 诊断单一布局
MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01_v2 probe \
  --scene D5 --task 0 --seed 770000 --attempts 1 \
  --layout-id box_middle_right --plan-only

# 渲染全部命名布局确认图
MUJOCO_GL=egl "$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01_v2 preview-layouts \
  --output-dir "$ARTIFACT_DIR"
```

当前执行状态只维护在 [`STATUS.md`](STATUS.md)。
