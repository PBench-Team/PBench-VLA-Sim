# Toaster v2

[English](README.md) | [中文](README.zh-CN.md)

包含 10 个子任务（430 条轨迹）的面包机桌面装配与交互仿真任务。本任务不使用脚本专家，仿真数据集由仓库内置的冻结 real2sim 驱动轨迹（`data/real2sim_drives/`）逐位回放并离线渲染三视角生成。导出命令：

```bash
uv run --no-sync python -m tasks.collection collect \
  --output-dir ./datasets/so101_sim \
  --task toaster_v2 --workers 8 --egl-device 0

# 单条抽样导出
uv run --no-sync python -m tasks.toaster_v2.real2sim \
  --output-dir ./tmp/toaster_smoke --clips ep000000 --workers 1 --egl-device 0 --no-preview
```

## 合同

- **任务 ID = 数据集 `task_index`**（`task0`–`task9`），步骤见 `catalog.TASKS`。
- **五个布局，面包机和容器按布局整体固定**，禁止按 episode 改场景。episode 所属布局由
  `ids.layout_id_for_episode` 给出。
- **初始摆放按格，不按任务。** 两片面包的起始座位来自真机逐格实测（`catalog.INITIAL_PROFILE_BY_CELL`）；
  四个分裂格的逐条差异在 `catalog.EPISODE_INITIAL_PROFILE`，`initial_profile_for(layout, task, episode=)`
  按 episode 选摆法。
- **面包片在座位内的偏移**用 `instance_from_profile(..., slice_jitter={片: (along, across)})` 注入。
- **配额 430 条**，各布局与任务配额见 `ids.REAL_DATASET_QUOTA`。

五个固定布局与 episode 对应关系：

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
L1/L3 task9 各六条在后盒、四条在右槽。

## 代码

| 文件 | 内容 |
| --- | --- |
| `ids.py` | episode→布局、任务 ID、配额 |
| `catalog.py` | 任务步骤、初始 profile |
| `layout.py` | 五个布局；`shifted_scene` 供网格搜索 |
| `instance.py` | 座位位姿、面包片偏移、机构端点 |
| `environment.py` | `make_env(scene, instance=)` |
| `real2sim.py` | 冻结驱动轨迹（`data/real2sim_drives/`）的 MuJoCo 逐位回放与导出入口 |
| `success.py` | `evaluate_task`：各步终态、非目标保持、回 home |
| `validation.py` | 初始状态静置检查 |

无显示服务器上需设置 `MUJOCO_GL=egl`。
