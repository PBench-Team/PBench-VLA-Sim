# DESK01 v2

DESK01 v2 是当前唯一有效的桌面连续夹取与分拣任务。生产范围固定为 D1–D5、9 个 task，
逐 task 配额对齐真机数据集 `desk01_v21`（`collection_plan.REAL_DATASET_QUOTA`），总计 422 条。

## 权威配置

- `data/scenes.json`：D1–D5 资产、targets 与指令语义；该文件的 SHA-256 同时绑定采集数据和
  闭环评测。
- `layout.py`：命名盒位、连续随机物块、碰撞间距与 D4 的 `y <= 0.180 m` 受限采样域。
  盒子固定在命名盒位（与真机一致，不抖动）；初始机器人排除区只保留 home 闭爪占位，物块可以
  出现在机械臂正前方（`layout_version=desk01_v2_layout_v3_front_band`）。
  正方体的带孔面朝下（视觉网格绕 x 轴转 −90°，碰撞盒不变；长方体与 L 形本来就孔朝下）。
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
- 使用公共 STS3215 软舵机与 v8 连杆柔度参数，不在任务内改增益。专家开启
  `Arm(gravity_feedforward=True)`：指令按目标位形（含夹持物重量）的静态重力矩同时预偏舵机下垂与
  `*_flex` 连杆柔度，运动中再预偏阻尼与摩擦，连杆实际位形跟住规划位形（TCP 误差 <1 mm）；
  离 home 10° 内预偏渐隐。规划与碰撞检查一律用刚性位形（柔度角置 0）。录制的
  `observation.pos_state` 是舵机（编码器）角，`pos_action` 是实际下发值，与真机 leader/follower
  同义。夹持在接触后再挤压 10 %，对齐真机夹持时 leader 低于 follower 约 10 % 的中位值。
- 运动风格：每条 episode 用 `desk_motion_style(layout_seed)` 采样一套参数（分布
  `DESK_MOTION_STYLE_SPEC` 在 `expert/style.py`，采样与执行在 `tasks/common/motion_style.py`，
  `human_timing_geometry_v5`，与布局 RNG 独立，规划、回退重跑与录制共用）：录制起止静止、各段
  时长与速度上限、沿夹爪张合平面以完整采样倾角斜向下探、抬起倾角、搬运高度、斜向入盒与释放高度、
  张开开口；释放开口从持握指令角加采样增量，且至少比实际夹爪角大 8°。随机停顿逐物体采样
  （`object_pauses(spec, style, index)`）：物块上方 3.5 cm 悬停、合爪前、抬起前、放置前悬停、retreat 前。
  分段按真机口径：descend / lower 在目标上方 3.5 cm 处切开，上面一段并入移向物块 / 搬运的一次
  移动，下面是慢速对准；交界拐角太急（关节空间转角余弦 < 0.7，如退回 box 路径时从搬运高度竖直
  进盒）时整段不切，悬停停顿放在整段之前。下探最后 20 % 路程夹爪预收（张开 → 刚好避开物块的 1/4），
  按 settle 律在手臂停下时仍在合，合爪紧接着开始，不出现手臂和夹爪同时静止。松爪作为带 5 mm 上抬的
  子运动接在下放末段，retreat 接在松爪之后（采样的 retreat 停顿会把链断开）。
  从 home 出发等直连被自碰撞否掉时，先试肩肘领先/滞后于腕部的近直线节点，最后才用 15.5 cm 高的
  安全节点。抬起与搬运走弧线：合爪后先朝放置点按采样倾角斜抬 1.5 cm（不行再竖直 1.5/3.5/6 cm），
  高度沿二次 Bezier 升到搬运高度再降到入盒路径末端 5/8 cm 处（整段下放不足 5 cm 时接其起点），
  接原有竖直或斜向入盒。抬起和弧线按抓取时的物块—夹爪关系带夹持物检查（物块可保持抓取时
  嵌入桌面的深度但不能更深，规划的刚性抓取会让物块嵌入桌面几 mm）；入盒段按放置姿态检查，
  夹持物允许 0.5 mm 穿深；不可行时退回"竖直抬起—平移—下降"，速度为巡航剖面。
  approach→descend 拐角在关节空间圆滑，最后 4 cm 下探保持直线。相邻移动作为重叠子运动执行
  （下一段在上一段 70 % 时长处开始，`Arm.move_chain`），交界不停顿。其余航点按 ≤0.1 rad 的切线
  圆弧通过，但圆弧离开了规划检查过的折线：执行时按该段的规划口径（移向物块不许接触、下探只许
  夹爪面与指尖球碰目标、抬起与下放带实测夹持关系的物块、松爪后物块留在释放位）在现场检查每段
  圆弧，不通过的航点保留折线拐角。持握负载补偿在松爪段内线性退到 0（`hold_payload(None, fade_frames)`），指令无跳变。最后一个物体的 retreat 不在盒子上方停住，直接接回 home（物块是否放稳在回到
  home 后评估），夹爪在回 home 路程 50–60 % 处快速
  闭合（真机中位约 55–62 %）。关节路径折返（转角超过约 100°）的航点参考速度先降到 0，不在高速下反向。
  抬起+搬运的时长由采样的搬运峰速和路径定（沿路径算末端峰速，不再与独立采样的时长取大）。
  几何不可行时逐级退回：竖直下探但保留采样入盒倾角、半倾角、竖直、原默认几何；同一抓取优先级内
  的抓取先都试完一档再降档（先抓取后降档时 73 个回退物体中 43 个换抓取就能用采样倾角）。manifest 记录 `layout_version`、
  `motion_style_version`，`selected_episodes` 逐条记录 `motion_style`。
- 规划分两档：先要求夹持轴水平度 ≥0.96、夹爪离盒壁 ≥2 mm，下探只许夹爪面与指尖球碰目标物
  （指尖球只许擦侧面，接触法向偏离水平超过 45° 算落在顶面）；
  整个物体无解时才放宽到 0.90 / 0.5 mm（`planning_tier=relaxed` 记入 plan geometry），避免远端
  和小盒布局被成批丢弃。
- acquisition 要求每侧沿夹持轴对齐的夹爪面与指尖球接触合力各 ≥3 N，最大夹爪压入 5 mm；
  release 前连续 2 个 30 Hz 控制拍（约 60 ms）失联判定为掉落。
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
