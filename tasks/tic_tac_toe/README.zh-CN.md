# 井字棋指定位置放置任务

[English](README.md) | [中文](README.zh-CN.md)

SO101 抓取棋盘外唯一一枚黑色或白色活动方块，并按提示词放入棋盘的指定空格。棋盘整体可
位于桌面左后方或右后方；棋盘内按目录状态预置原有棋子，提示词仍直接给出九个具体格位。

## 任务合同

| 项 | 内容 |
| --- | --- |
| 一句话目标 | SO101 将指定颜色方块放入提示词明确给出的棋盘格 |
| 棋盘 | 固定在命名位置左后方 `(-0.100, 0.300 m)` / 右后方 `(0.100, 0.300 m)`，yaw 0，与真机一致（`layout_version=tic_tac_toe_layout_v3_open_zone`） |
| 棋盘内棋子 | 按 `state_id` 恢复原棋局；每枚棋子相对所属格中心各均匀抖动 `±10 mm`，yaw 0 |
| 棋盘外棋子 | 每个 episode 只有一枚活动方块 |
| 活动物块 | 黑色默认在机械臂左侧区域随机采样、白色默认在右侧；每条 episode 有 10% 概率落到对侧区域 |
| 采样区域 | x 方向离桌面左右边缘 20 mm，y 方向离桌面近边 60 mm，中线两侧各留 25 mm；与棋盘同侧时远边离棋盘实际近边 10 mm，对侧远边到 y=0.235 m 且与棋盘侧边留 10 mm |
| 活动物块 yaw | 每个 episode 都在 `[-π/4, π/4)` 均匀采样；相同 seed 可复现 |
| 棋盘摆位配额 | 150 条：桌面左后方 100 条、桌面右后方 50 条 |
| 提示词 | `Place the <color> cube in the <concrete position> cell.` |
| 成功语义 | 原有棋子保持原格；活动棋子完整 footprint 以 0.5 mm 余量位于提示词指定空格内 |
| 所用资产 | 灰色棋盘复用 `tasks/assets/tic_tac_toe`，棋子复用 `desk/raw/cube.stl`，带孔面朝下 |
| 场景模式 | `stateful_board_color_sided` |

## 状态目录与采集清单

`catalog.py` 为每条目录状态生成“颜色 + 具体格位”的提示词，覆盖 2 种颜色 × 9 个格位。
历史棋局字段继续作为稳定 state/split 元数据并生成棋盘内预置棋子，但不会进入提示词。

唯一权威数据规划是 `data/v1_split_seed42.json`，正式采集固定取其 `production_300` 前 150 条。
棋盘位置由 `layout_seed` 推导，不在数据规划中复制场景字段。

## 命令

```bash
# 校验棋局状态目录并输出统计
uv run --no-sync python -m tasks.tic_tac_toe catalog

# 完整 150 条四分片并行采集（输出至 <output-dir>/tic_tac_toe）
MUJOCO_GL=egl uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --task tic_tac_toe \
  --workers 4 \
  --egl-device 0

# 从冻结清单取前 15 条做单分片小规模抽样
MUJOCO_GL=egl uv run --no-sync python -m tasks.tic_tac_toe collect \
  --limit 15 \
  --split-manifest tasks/tic_tac_toe/data/v1_split_seed42.json \
  --output-dir ./tmp/tic_sample15
```

统一入口自动启动四个分片并行采集、等待全部分片通过完整性校验后合并到 `<output-dir>/tic_tac_toe/` 并清理 `.work/`；任一分片失败时不发布结果并保留 `.work/tic_tac_toe/`。专家规划最多生成 6 个覆盖不同抓取与放置方向的静态候选，并在正式执行前通过无渲染物理资格验证。靠近底座的抓取采用较低接近点，抓稳后向外侧抬升，再在安全高度旋转；规划、资格验证和录制执行使用相同路径。

专家每条 episode 按 `(state_id, layout_seed)` 采样一套运动风格（分布 `TTT_MOTION_STYLE_SPEC` 在
`expert/style.py`，采样与执行在 `tasks/common/motion_style.py`，
`human_timing_geometry_v5`，与布局 RNG 独立）：起止静止、各段时长和速度上限、随机停顿（棋子上方
3.5 cm 悬停、合爪前、抬起前、放置前悬停、retreat 前，`object_pauses`）、沿夹爪张合平面以完整采样
倾角斜向下探、斜向放置入口、抬起倾角、搬运与释放高度、张开开口（释放从持握指令角加增量，至少比
实际夹爪角大 8°）。搬运与释放高度按记录关节角（编码器）FK 的高度对齐真机统计（连杆在编码器
之后下垂，按物理高度定时棋子从约 5 cm 高处落下）。抬起+搬运时长由采样峰速和路径定；松爪在放下
用掉 70 % 时长时开张，放置对准段时长按 1/0.7 拉长。分段按真机口径：下探与放下在目标上方 3.5 / 2.5 cm 处切开，上面一段并入移向棋子 /
搬运的一次移动，下面是慢速对准（拐角太急不切时悬停放在整段之前）；下探最后 20 % 路程夹爪按
settle 律预收，手臂停下时夹爪仍在合；松爪作为带 5 mm 上抬的子运动接在放下末段。
抬起、旋转和搬运走一条弧线：合爪后先朝落点按采样倾角斜抬 1.5 cm（不行再竖直 1.5/3.5/6 cm），
高度沿二次 Bezier 升到搬运高度再降到落点上方 5/8 cm，接竖直或斜向放下，夹持轴随弧线逐步转到
放置角；路径带夹持棋子做碰撞检查，不可行（及靠近底座的抓取）时退回"抬到搬运高度—旋转—平移—
下降"。approach→descend 拐角在关节空间圆滑，最后 4 cm 下探保持直线；搬运、放下、松爪、retreat
与回 home 连成一次运动（采样的 retreat 停顿把链断开；回 home 直连不通时 retreat 后单独回），夹爪在
回 home 路程 50–60 % 处快速闭合。重叠子运动交界不停顿，其余航点按切线圆弧通过，圆弧按该段的
规划口径在现场做碰撞检查（抬起与放下带实测夹持关系的棋子，松爪后棋子留在释放位），不通过时
保留折线拐角；持握负载补偿在松爪段内线性退到 0；抓取时测得的棋子—固定夹爪偏移按夹持轴坐标
转到放置角后补偿落点（不转时抓放角差 150° 落点偏 3 cm，格内余量约 1.1 cm）；
关节路径折返（转角超过约 100°）的航点参考速度先降到 0。采集与资格验证使用同一风格起始静止。
几何不可行时按 `sampled → half_tilt → vertical → timing_only` 逐级退回；放置方向按棋盘 yaw 取相对角。
manifest 记录 `motion_style_version`，每条 episode 记录 `motion_style`。

## 数据与评测

- 数据合同为 LeRobot v2.1、`robot_type=sim_so101`、30 Hz、关节弧度、三相机。
- collection manifest 记录完整 `scene_config`、`scene_config_sha256`、split hash、活动区域和 yaw。
- `placement_success` 表示棋子稳定落入任一格；`task_success` 表示落入提示词指定格。
- `sampling_mode` 固定为 `stateful_board_color_sided`。
