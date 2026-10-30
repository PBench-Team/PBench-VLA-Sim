# DESK01 v2

DESK01 v2 是当前唯一有效的桌面连续夹取与分拣任务。生产范围固定为 D1–D5、9 个 task，
逐 task 配额对齐真机数据集 `desk01_v21`（`collection_plan.REAL_DATASET_QUOTA`），总计 422 条。

## 权威配置

- `data/scenes.json`：D1–D5 资产、targets 与指令语义；该文件的 SHA-256 同时绑定采集数据和
  闭环评测。
- `layout.py`：命名盒位、连续随机物块、碰撞间距与 D4 的 `y <= 0.180 m` 受限采样域。
- 长方体每次布局独立按 40% 概率立放；立放时按 30×30×50 mm 高方块处理，使用正方体式
  顶部双轴夹取并保持立放入盒，其余 60% 延续原平放策略。
- `data/collection_plan.json`：每个 segment 的 layout、采样模式、seed、attempt 上限和成功配额。

D1–D5 均只夹取有目标盒的物块，并按初始中心 `(x, block_id)` 从左到右执行。D4 的两个盒位
按 20→30 条采集，D5 的中右/中左盒位也按 20→30 条采集；两个配额与真机不同的 task 按同一
左右比例缩放：D4 task2 为 8→13（21 条），D5 task1 为 20→31（51 条）。失败 attempt 不推进
segment 配额。

## 执行与数据合同

- 从 `tasks/common/scene_base.py::ROBOT_INITIAL_QPOS_RAD` 开始，上一物体 retreat 直接作为下一
  物体起点；全部完成后不重置物体，碰撞检查回共享初始姿态。
- 只在 DESK01 环境内将前 5 个机械臂关节设为 `kv=4.0`、关节阻尼设为 `2.0`；公共机器人
  资产、线性插值、速度、夹爪与执行器力矩上限不变。
- acquisition 要求双侧各 3 N 接触，最大夹爪压入 5 mm；release 前连续 2 个 30 Hz 控制拍（约 60 ms）失联
  判定为掉落。
- 仅完整成功且通过语义、回位、Parquet、trace、三路训练视频及可选 preview 哈希审核的
  episode 进入 LeRobot v2.1。每个 attempt 都写入 `meta/trials.jsonl`。
- manifest 保持 `task=desk01_v2`、`scene_catalog_sha256`、`object_order=left_to_right` 和逐
  episode `layout_id` / `block_orientations`，并声明 `cuboid_upright_probability=0.40`；D4/D5
  分段会自动合并并重新校验全部文件。

## 采集

```bash
# 正式全量采集；最终输出为 <root>/desk01 单个合并数据集
MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root ../artifacts/datasets/sim/<run>_desk_only \
  --work-root ../artifacts/tasks/collection/<run>_desk_only \
  --task desk01 --max-workers 3

# 单个 task 仅用于专家调试；输出到 <root>/D4/task0_lerobot_v21
MUJOCO_GL=egl uv run --locked python -m tasks.desk01_v2 collect \
  --output-root ../artifacts/tasks/desk01_v2/<run>_single_task \
  --scene D4 --task 0
```

单任务采集允许输出根目录已经存在，但目标 task 目录必须不存在。`--scene` 与 `--task` 必须
同时给出；单任务目录不得作为正式训练数据发布。

抖动验收是离线工具，不属于生产任务包：

```bash
python tools/sim_robot/analyze_desk01_jitter.py DATASET_ROOT --episode 0 \
  --output jitter.json --annotated-preview jitter_annotated.mp4
```

判据使用实际关节相对动作目标的双固定相机运动学投影；连续至少 3 帧的 P90 反向修正达到
0.5 px 即报告持续抖动。

## 代码结构

依赖方向固定为 `collection → expert → environment/layout`。`expert` 不导入采集编排、录制器或
数据集 writer；`collection` 只调用专家接口，不实现抓取和运动策略。

```text
desk01_v2/
  data/             scenes 与 collection plan
  expert/           固定左到右的抓取、规划、执行、质量门禁和失败回退
  collection/       场景准备、采集编排、录制、统计和分段合并
  catalog.py        场景加载和英文指令
  layout.py         命名盒位、随机采样和几何门禁
  environment.py    MuJoCo 环境与任务判定
  validation.py     初态物理门禁
  success.py        放置度量
  cli.py            唯一生产采集入口
```
