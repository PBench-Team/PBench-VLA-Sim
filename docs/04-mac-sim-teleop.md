# Mac 仿真遥操采集台

`sim_collect_studio` 是一个跑在浏览器里的 MuJoCo 遥操采集台：手选任务、四路视角对照、
人工决定开始 / 结束 / 保存。它在 Mac 本机读取物理 SO101 leader，以 25 Hz 驱动 `tasks/` 里的
仿真任务，录制先落原始 episode 库，再由独立的 export 步骤生成 LeRobot v2.1 三相机数据集。

## 与旧遥操框架的区别

旧的 `tasks/teleop.py` 已删除。它有三个走不通的地方，采集台逐条解决：

| 旧框架 | 采集台 |
| --- | --- |
| 成功判据、回位（0.15 rad）、非预期接触、5 mm 穿透都是**硬门禁**，任一不过就不给保存 —— 人手遥操做不到，`artifacts/datasets/sim/microwave/` 下 13 个目录全是 0 条 episode | **完全不做自动判据**。不 import 任务的 `success.py`，不做接触审计。成不成立由人按 <kbd>Enter</kbd> 决定 |
| 只有一个 passive viewer；macOS 必须 `mjpython`，GUI 主循环吞掉终端输入，所有确认只能在 viewer 打开前用 `input()` 做完，viewer 一开就只能"关窗口 = 停止" | 四路离屏渲染推到浏览器，**普通 `python` 即可，不需要 `mjpython`**；浏览器里有真正的键盘快捷键 |
| 直接写数据集，录坏了不能回看重挑，跨会话不能续采 | `staging → library → trash` 三段式，导出是独立的只读步骤，可反复执行 |

**这条路线不产生"自动判定成功"的数据。** 数据集里每条 episode 的成功位都来自人工确认，
`meta/collection_manifest.json` 与 `meta/trials.jsonl` 里的 `quality_gate` 恒为 `human_only`。
需要自动门禁的场景（S2 验收、闭环 eval）仍走各任务自己的 `s2.py` / Runner，两条路线不要混。

## 数据合同

- 25 Hz；每个样本是**执行前**的 `observation.pos_state` 与即将下发的 `pos_action`
  （`pre_step_observation_with_pending_control`），与脚本专家采集完全同构；
- MuJoCo timestep 1 ms，每个 25 Hz action 推进 40 个 physics step；
- 每条 attempt 录制前把仿真机器人同步到 leader 当前姿态，映射值只 clip 到执行器
  `ctrlrange`（物理必需），实际初态以弧度写进 episode 的 `robot_initial_qpos_rad`；
- leader 前五关节 degree → radian，夹爪 0–100 映射到 actuator 弧度范围；
  **`wrist_roll` 偏置默认 0** —— 仿真与真机的腕部零位和转轴是同一个（MuJoCo `so101.xml`
  的 `gripper` body 系与真机 `so101_new_calib.urdf` 的 `wrist_roll` 关节系完全重合，
  同一组弧度角下 TCP 姿态差 < 0.001°），真机 leader → follower 也不加任何偏置。
  上游 `so101_nexus_core` 的 -90° 默认值没有物理依据，套用会让仿真比真机多转 90°，
  腕部角度系统性错位。该参数仍可配，但只用于 leader 本身装配/标定异常的特例。
  回归测试见 `tests/test_sim_studio_wrist_alignment.py`；
- 录制期间**只存低维 MuJoCo 状态快照**（`qpos/qvel/ctrl/time/pos_state/pos_action`），
  三路 640×480 图像与 EEF 位姿都在导出时离线重放渲染 / 计算，整条 episode 的 RGB 帧不驻留内存；
- 导出产物：`observation.pos_state` / `pos_action`、`observation.eef_state` / `eef_action`、
  `wrist` / `left_rear` / `right_rear` 三路 h264、`modality.json`、`info.json`（含 `units`）、
  `trials.jsonl`、`collection_manifest.json`，写盘全部复用 `tasks/common/recorder.py`。

## 环境与 leader 标定

```bash
cd /Users/pengkun/code/so101-vla-migration/so101-nexus-mujoco
uv sync --all-packages --extra studio --extra teleop --group dev
```

`studio` extra 只加 `fastapi` / `uvicorn` / `opencv-python-headless`；leader 驱动来自
`so101-nexus-mujoco` 已有的 `lerobot[feetech]` 硬依赖。

首次使用或更换 leader 后，先查端口并完成 LeRobot 标定：

```bash
.venv/bin/lerobot-find-port

.venv/bin/lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=/dev/tty.usbmodemXXXX \
  --teleop.id=so101_leader
```

页面里的 leader id 必须与标定时的 `--teleop.id` 相同。

## 启动

```bash
cd /Users/pengkun/code/so101-vla-migration/so101-vla-project
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio
```

浏览器打开 <http://127.0.0.1:8601>。用 `--host` / `--port` 或环境变量
`SO101_STUDIO_HOST` / `SO101_STUDIO_PORT` 改监听。

> 监听 `0.0.0.0` 会把全部控制接口暴露给整个局域网，**采集台没有任何认证**，只在可信网络下开启。

## 采集流程

1. 顶栏填 leader 串口与 id（没有硬件时勾「假 leader」跑通全链路），点「开始遥操」。
   仿真机器人会同步到 leader 当前姿态，而不是要求 leader 迁就固定初态。
2. 左栏点任务。**同族切任务是瞬时的**（microwave 三个任务、toaster 六个任务各共用一个
   编译模型）；跨族切换要重新编译，约 0.7 s。
3. 四宫格确认画面：`wrist` / `left_rear` / `right_rear` 就是最终落盘的三路，
   第四路 `free` 可拖动旋转、滚轮缩放、双击复位，只做遥操时的深度感知辅助，不进数据集。
   预览按**数据集原生分辨率 640×480**渲染（JPEG q92），界面里看到的就是会被录进去的画面；
   640×480 也是场景 XML 的 offscreen framebuffer 上限，请求更大会被自动钳到这个尺寸。
   机器弱或走局域网想省带宽时，可用环境变量调低：

   ```bash
   SO101_STUDIO_PREVIEW_HEIGHT=360 SO101_STUDIO_PREVIEW_QUALITY=85 \
     ../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio
   ```

   （宽度按 4:3 自动推出。实测从 320×240 提到 640×480 只多花约 7% 渲染时间，
   预览仍有约 20 Hz，所以默认直接给足清晰度。）
4. 用快捷键录制：

   | 键 | 功能 |
   | --- | --- |
   | <kbd>Space</kbd> | 开始 / 暂停 / 恢复录制 |
   | <kbd>Enter</kbd> | 保存当前 episode |
   | <kbd>Backspace</kbd> | 丢弃当前录制 |
   | <kbd>R</kbd> | 重置场景到任务初态（并把机器人重新同步到 leader，不会甩臂） |
   | <kbd>T</kbd> | 轮换任务 |
   | <kbd>E</kbd> | 急停：停控制环，仿真状态原地冻结 |
   | <kbd>?</kbd> | 快捷键帮助 |

5. 保存是**立刻返回**的：同步只写 `states.npz` + `meta.json`，四路审核视频渲染和晋升
   library 在后台线程做，可以马上录下一条。少于 5 帧的录制拒绝保存。
6. 底部胶片条列出本族全部 episode，点一格在「已保存 / 标废」之间切换。标废的 episode
   进回收站可恢复，不进导出。

状态栏的 `loop_hz` 应稳定在 25.0，`overruns` 长期为 0；`渲染 Hz` 约 20（预览线程独立于
控制环，渲染慢不会拖累 25 Hz 采样）。

## 导出

页面右上「导出本族全部」，或用命令行按任务 / episode 挑选：

```bash
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio export \
  --family microwave --name teleop_studio_v1

# 只导某几个任务
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio export \
  --family toaster --name press_only --task press_black --task press_white

# 看库存
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio list --family toaster
```

导出是纯只读操作，原始 episode 不会被改动，可以用不同组合反复执行。每写完一条就刷新一次
`meta/`，中途中断也会留下一个可用的数据集。

## 目录

```text
artifacts/tasks/<family>/teleop_studio/
├── staging/<session>/<episode_id>/              录制暂存，启动时自动清理
├── library/<task_id>/<session>/<episode_id>/    已保存的原始 episode
│   ├── states.npz    qpos/qvel/ctrl/sim_time/pos_state/pos_action
│   ├── meta.json     索引（无数据库，靠 glob 扫描）
│   └── preview.mp4   三路拼接的审核视频
└── trash/<task_id>/<session>/<episode_id>/      可恢复的标废 episode

artifacts/datasets/sim/<family>/YYYYMMDDHHmm_<name>/   导出的 LeRobot v2.1 数据集
```

episode 库是跨会话持久的原始素材，不是单次迭代产物，所以目录不带时间戳；导出的数据集
仍严格遵守 `YYYYMMDDHHmm_<description>` 约定。

## 排查

- **页面四宫格没画面**：还没点「开始遥操」时后端返回 204，属正常；点了之后仍无画面，
  看状态栏的错误条（预览线程异常会写进去）。
- **连不上 leader**：错误条会带上 `lerobot-find-port` 和端口权限的恢复建议原文。
- **`loop_hz` 明显低于 25 / `overruns` 持续增长**：多半是同时在跑导出。导出与预览共用一把
  离屏渲染互斥锁（`sim_collect_studio/gl.py`），采集时尽量不要同时导出。
- **保存后胶片条不出现**：后台还在渲染审核视频，状态里的 `encode_queue` 会显示 `encoding`；
  失败会转成 `failed` 并把原因写进错误条。
