# PBench 布局推进提示词

一次只推进 **一个 `task_id` 的三轮**。复制「填写区」填完后整份发给 agent。
Agent 按「固定流程」改布局、校验、渲仿真图；未勾选的项不要做。

布局文件：`so101-vla-project/configs/so101-sim-robot/pbench_layouts.template.json`  
冻结规则：`src/so101_sim_robot/pbench/rules.py`（prompt / 计分 / 物体 id，默认不改）  
校验：`src/so101_sim_robot/pbench/layouts.py`

---

## 填写区

```text
任务 ID：
轮次：1 / 2 / 3（默认三轮都做）
参考：
  - PDF / 照片 / 孔位标注：（路径或附件）
  - 数采名义位姿：（例如 1-1 棋盘用 right_rear）
静态件（只允许 yaw）：
  - 名称 / 位置 / yaw：
活动件（可用完整四元数）：
  - 逻辑 id / 颜色或种类 / 位置 / 姿态 / 预置格或机构：
本轮相对参考图必须对上的点：
  1.
  2.
  3.
不要改：
  - 冻结物体 id、计分去向、toaster 机构枚举、microwave 门禁语义
验收关注：
  - [ ] 俯视与参考图一致
  - [ ] 活动件在桌面可达区、未嵌入
  - [ ] 预置件在正确格/盒/槽
  - [ ] 目标格/目标容器是空的
上轮反馈（可选）：
```

---

## 固定流程

1. **读合同，不要猜字段。** 打开 `layouts.py` 里该 `task_id` 的校验，以及 `rules.py` 该任务三轮的 prompt、计分节点、冻结 id。填写区与冻结项冲突时，停下来说明，不要改规则。
2. **换成世界坐标。** 桌面 450×450 mm，原点在近边中心，+x 右，+y 远离机械臂，桌面 z=0。孔距 10 mm，孔心约 `(-0.220 + i·0.010, 0.005 + j·0.010)`，桌面中心孔 `(0, 0.225)`。照片上方 = +y。静态 CAD 只写 yaw 四元数 `[cos(θ/2), 0, 0, sin(θ/2)]`；棋子/物块/面包/提拉米苏可用完整 `quaternion_wxyz`。禁止任何含 `seed` 的字段。
3. **只改进当前任务的 JSON。** 写入 `trials.<task_id>."1"|"2"|"3"`，其它任务的空对象原样保留。身份字段必须与冻结表逐字相同，只能改 pose / 允许的机构数值。
4. **校验。** 在 `so101-vla-project` 下：

```bash
uv run python -c "
from pathlib import Path
import json
from so101_sim_robot.pbench.layouts import selected_trials, validate_layouts
raw = json.loads(Path('configs/so101-sim-robot/pbench_layouts.template.json').read_text())
validate_layouts(raw, selected_trials(('TASK',), (1, 2, 3)))
print('ok')
"
```

5. **仿真渲染，用图验收。** 本机 unset `MUJOCO_GL`；87 再用 EGL。产物落到工作区 `artifacts/tasks/<源任务>/YYYYMMDDHHmm_pbench_<task_id>_layout/`：

```bash
cd so101-vla-project
unset MUJOCO_GL MUJOCO_EGL_DEVICE_ID
PYTHONPATH=. uv run python tools/sim_robot/render_pbench_layouts.py \
  --layout-file configs/so101-sim-robot/pbench_layouts.template.json \
  --task-id TASK
```

每轮至少交：俯视 `topdown`、评测左后 `left_rear`、评测右后 `right_rear`。回复里直接贴图，并对照填写区「必须对上的点」逐条说是否满足。
6. **停在验收。** 不要跑 benchmark、不要改 `rules.py`、不要开始下一个 task_id。不通过就按反馈只改布局再渲。

源任务目录：`1-1` → `tic_tac_toe`；`1-2`/`1-3` → `desk01_v2`；`2-*` → `toaster`；`3-*` → `microwave`。

---

## 各任务可改 / 不可改

通用姿态：

```json
{ "position_m": [x, y, z], "quaternion_wxyz": [w, x, y, z] }
```

### `1-1` tic_tac_toe

可写：`board`（平面）、`pieces[]`（`id/color/initial_cell/pose`）。  
冻结活动子：轮 1 `black_piece` 落格 1 far center；轮 2 `white_piece` 落格 8 near right；轮 3 `black_piece` 落格 3 middle left。活动子 `initial_cell=null`，颜色与 id 一致。预置格不重复、不占目标格。数采棋盘：`right_rear (0.100, 0.300)` 或 `left_rear (-0.100, 0.300)`。棋盘上 z=0.020，桌面 z=0.015。

### `1-2` desk

可写：盒子/物块 `pose`。冻结盒子 `medium_red`、`small_yellow`；物块 `red_cuboid`、`red_l_block` → 中红盒，`blue_cuboid`、`green_cuboid` → 小黄盒。盒子只 yaw，物块可完整四元数。

### `1-3` desk

可写：pose。冻结盒子 `small_red`、`small_blue`；`red_cube` → 小红盒，`yellow_cube` → 小蓝盒，`blue_cube` 留桌面。

### `2-1` / `2-2` / `2-3` toaster

可写：`toaster`、`front_box`、`rear_box`（平面）、两片 `breads`（完整姿态）、`mechanisms`。  
`mechanisms` 必须 `switch=white`、`slider=up`。面包逻辑 id：`2-1` = `bread_front` + `bread_left_slot`；`2-2` = `bread_left_slot` + `bread_right_slot`；`2-3` = `bread_front` + `bread_rear`。`model_id` 必须 `left`/`right` 各一。训练布局见 `tasks/toaster_v2/layout.py`；`2-1`/`2-2`/`2-3` 分别跟随训练 layout 1/3/4，训练布局重定时按同样差值平移面包机、面包盒与所载面包（2026-11-05 已同步，脚本见 `artifacts/tasks/toaster_v2/202611052200_compliance_merge/pbench_shift.py`）。

### `3-1` / `3-2` / `3-3` microwave

可写：`microwave`（平面）、`tiramisu`（完整）、`mechanisms`。  
抽屉 `≤0.010` 关，旋钮 `≤ -80°` 左。`3-1`/`3-2` 门 `<70°` 关；`3-3` 门 `≥70°` 开。训练微波炉根 `(0.05643, 0.436, 0.07752)`（`MICROWAVE_ROOT_POSITION_M`；`3-1` 与其相同，`3-2`/`3-3` 为固定偏移），提拉米苏 `(-0.120, 0.220, 0.01185)`。

---

## 填写示例（1-1 已完成，勿再改除非验收失败）

```text
任务 ID：1-1
轮次：1 / 2 / 3
参考：PBench 测评任务.pdf 的 b-2 / w-9 / b-4；棋盘用数采 right_rear
静态件：board (0.100, 0.300, 0) yaw=0
活动件：
  轮1 黑 (-0.140, 0.095) 框1；预置 黑 2+4、白 5+6
  轮2 白 (-0.060, 0.135) 框2；预置 黑 0+4、白 3
  轮3 黑 (0.140, 0.095) 框3；预置 白 0+6、黑 2+4
必须对上：棋盘右后；三框对应三轮活动子；PDF 灰格=白棋；目标格空
```
