# Toaster v2

对齐 `toaster_v21` 真机数据集（430 条）的仿真任务。仿真数据由真机 episode 逐条回放得到
（real2sim）：统一映射原样通过为 A 级，只改任务开始时的面包片初始位置为 B1，单步局部动作
修复为 B2。不使用脚本专家，也不做子轨迹拼接。流程、判据和进度在
`artifacts/tasks/toaster_v2/real2sim/`（`PLAN.md`、`STATUS.md`），当前状态见 [`STATUS.md`](STATUS.md)。

## 合同

- **任务 ID = 数据集 `task_index`**（`task0`–`task9`），步骤见 `catalog.TASKS`。
- **五个布局，面包机和容器按布局整体固定**，禁止按 episode 改场景。episode 所属布局由
  `ids.layout_id_for_episode` 给出。
- **初始摆放按格，不按任务。** 两片面包的起始座位来自真机逐格实测（`catalog.INITIAL_PROFILE_BY_CELL`）；
  四个分裂格的逐条差异在 `catalog.EPISODE_INITIAL_PROFILE`，`initial_profile_for(layout, task, episode=)`
  按 episode 选摆法。
- **面包片在座位内的偏移**用 `instance_from_profile(..., slice_jitter={片: (along, across)})` 注入，
  这是 real2sim B1 的变量。
- **配额 430 条**，与真机逐格对应，见 `ids.REAL_DATASET_QUOTA`。

布局与真机 episode（2026-11-03 按 v1 开环回放逐布局重定，±5 mm 复核，见 real2sim `01_baseline/`；
2026-11-05 加入串联柔度后面包机再重定，见 `artifacts/tasks/toaster_v2/202611051400_series_compliance/`）：

| ID | 真机 episode | 面包机 XY (m) | 容器 XY (m) |
| --- | --- | --- | --- |
| 0 | 000000–000121 | `(0.129, 0.341)` | `(-0.116, 0.280)` |
| 1 | 000122–000148、000288–000429 | `(0.085, 0.347)` | `(-0.148, 0.185)` |
| 2 | 000149–000171 | `(0.085, 0.350)` | `(0.166, 0.164)` |
| 3 | 000221–000287 | `(-0.055, 0.337)` | `(0.150, 0.263)` |
| 4 | 000172–000220 | `(0.028, 0.350)` | `(0.166, 0.144)` |

## 初始摆放

四个座位：`front_container` / `rear_container` / `toaster_left_slot` / `toaster_right_slot`。
profile 给出 `(left 片, right 片)` 两个座位加按键与滑杆端点。

| 摆法 | 格子 |
| --- | --- |
| 前盒 + 后盒 | L0 task0/1/2/3、L1 task2/3/7/9、L3 task3/9、L4 task3/7 |
| 左槽 + 右槽 | L0 task4、L1 task0/1/4/6、L2 task6、L3 task0/1/4/8、L4 task0/1/4 |
| 前盒 + 左槽 | task5（L0/L1/L2/L4 全部） |
| 左槽 + 前盒 | L0 task6 |
| 前盒 + 右槽 | L1 task8 整格；L3 task8 与 L1/L3 task9 的少数 episode |

对半分的四个格子：L1 task8 六条在前盒、四条在左槽；L3 task8 三条在盒、七条在左槽；
L1/L3 task9 各六条在后盒、四条在右槽。依据是 430 条首帧的容器掩膜计数
（`artifacts/tasks/toaster_v2/202609191500_placement_fix/`）。

## 代码

| 文件 | 内容 |
| --- | --- |
| `ids.py` | episode→布局、任务 ID、配额 |
| `catalog.py` | 任务步骤、初始 profile |
| `layout.py` | 五个布局；`shifted_scene` 供网格搜索 |
| `instance.py` | 座位位姿、面包片偏移、机构端点 |
| `environment.py` | `make_env(scene, instance=)` |
| `success.py` | `evaluate_task`：各步终态、非目标保持、回 home |
| `validation.py` | 初始状态静置检查 |
| `replay/trace.py` | 回放逐拍记录 `ReplayTrace` 与手臂碰撞报告 `arm_collisions` |

局部修复用的夹爪指垫 IK 在 `tasks/common/tool_ik.py`。无显示的服务器上设 `MUJOCO_GL=egl`。
