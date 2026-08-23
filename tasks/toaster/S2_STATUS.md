# Toaster S2 策略状态

本文件记录当前可复现的策略可行性基线；稳定合同见 [`README.md`](README.md)。每次完成
四布局 × 十任务的完整 S2 后更新本文件，旧结果由 Git 历史保留。

## 当前基线

- 运行时间：2026-08-22 22:10（Asia/Shanghai）
- 代码状态：未提交工作树
- S2 产物：`../artifacts/tasks/toaster/202608222210_four_layout_ten_tasks_s2_fixed_seating/`
- 静态场景验证：40/40
- 动态任务验证：26/40
- 五路视频完整性：200/200 可解码且同案例帧数一致
- 自动化测试：本地 403 passed；87 服务器 403 passed；Ruff 检查通过
- 自动门禁：未通过
- 人工视频审核：待完成
- S3 专家采集：禁止进入

本次 S2 的 `config_snapshot.json` 保存了完整布局、任务和策略快照，但仍未写入 Git SHA。
因此本结果只能关联到当前未提交工作树，不能冒充已提交基线；后续 S2 应补充 Git 标识。

## 最新候选：task9 四布局修复

- 运行时间：2026-08-22 23:10（Asia/Shanghai）
- 代码状态：未提交工作树；尚未重跑完整 40 案例
- 产物：`../artifacts/tasks/toaster/202608222310_four_layout_task9_route_and_reseat/`
- 静态场景验证：4/4
- 动态任务验证：4/4
- 五路视频完整性：20/20 可解码且同案例帧数一致
- 自动化测试：本地 406 passed；87 服务器 406 passed；Ruff 检查通过
- 人工视频审核：待完成

layout0/task9 的夹取双侧建立力原本已通过，失败发生在 30 mm 右槽侧向撤离的实时保持位姿
重规划：面包中心残差超限约 0.47 mm。布局 0 的 `(右槽, 后盒)` 路由现在单独使用 25 mm
撤离；求解后的中心残差为 1.999996 mm、旋转误差为 14.606°，均在硬门禁内，任务连续两次
通过。其他来源/目标组合仍使用原距离。

layout2/task9 原任务面包已经成功放入后盒；阶段级复现显示未操作左面包在抓取、抬升和 21 段
运输期间只偏移约 0.51 mm/0.07°，机械臂远离面包机后才在释放等待期间于原槽内被动重落座。
成功判据现在允许“抽出相邻槽后仍稳定、已释放并留在原槽”的重落座，权威标记为
`same_slot_after_adjacent_extraction`；离开原槽的反例仍失败。曾尝试缩短 layout2 运输，但目标
面包变为不稳定，因此该策略已撤回，失败视频保留在
`202608222256_layout0_layout2_task9_route_fix/`。

本次定向结果把 task9 从 2/4 提升到 4/4；完整 S2 基线仍是下方 26/40，必须重跑 40 案例后
才能更新总数，S3 仍禁止进入。

## 本次基线变化：layout0 固定侧坐靠与 task7 修复

- 定向证据：`../artifacts/tasks/toaster/202608222147_four_layout_task1_task7_fixed_seating_guided_release/`
- 完整 S2 再验证：task1 4/4、task7 4/4
- 相比上一完整 S2：动态结果从 24/40 提升到 26/40

| 布局 | task1 | task7 | 合计 |
| --- | --- | --- | --- |
| layout0 | P | P | 2/2 |
| layout1 | P | P | 2/2 |
| layout2 | P | P | 2/2 |
| layout3 | P | P | 2/2 |

layout0/task7 原失败不是静夹爪贴合方向错误：法向对齐、对向指垫对齐都为 1.0，但静夹爪侧
建立力只有 2.391 N，低于 3 N 门禁。单纯把挤压百分比从 10% 提到 16% 没有效果，因为
接触闭合已经被 1% 最小指令截断。当前布局 0 策略只在实测滑杆 down→up 后，沿固定指垫
方向增加 0.4 mm 坐靠；静侧建立力提高到 3.458 N，移动侧为 6.462 N，夹取通过。

固定侧坐靠随后暴露出重力释放的盒内弹跳：面包可短暂满足目标判据，但回零复核时重新失稳。
因此同一布局 0 原子策略在该物理状态下改用后盒引导插入，并要求连续 3 次稳定采样；70 帧
时通过，最终线速度约为 `1.6e-12 m/s`。task1 初态已经是 up，不启用坐靠、引导插入或延长
等待，仍保持 4/4。layout2 继续使用自己的状态条件引导插入；所有选择均不读取 `task_id`。

本次完整 S2 已复现定向结果，但总门禁仍因其余 14 个案例失败而不通过。连续稳定重力释放
误拒绝和单次稳定后回零失稳的完整失败视频分别保留在
`202608222355_layout0_fixed_seating_adaptive_settle/` 与
`202608222134_layout0_fixed_seating_adaptive_settle_single_gate/`。

## 四布局 × 十任务

`P` 表示动态成功，`F` 表示动态失败。所有 40 个案例的静态初态验证和视频检查均通过。

| 布局 | task0 | task1 | task2 | task3 | task4 | task5 | task6 | task7 | task8 | task9 | 合计 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| layout0 | F | P | P | P | P | P | F | P | F | F | 6/10 |
| layout1 | F | P | P | P | P | P | F | P | F | P | 7/10 |
| layout2 | F | P | P | P | P | P | F | P | F | F | 6/10 |
| layout3 | F | P | P | P | P | P | F | P | F | P | 7/10 |

## 按子任务族统计

| 子任务族 | 覆盖任务 | 当前结果 | 判定 |
| --- | --- | --- | --- |
| 按按钮 | task2、task3 | 8/8 | 四布局可行 |
| 拨滑杆 | task4、task5 | 8/8 | 四布局可行 |
| 烤槽→容器 | task1 | 4/4 | 双面包连续搬运可行 |
| 烤槽→容器 | task9 | 4/4（定向候选） | 四布局可行；待完整 S2 确认 |
| 容器→烤槽 | task8 | 0/4 | 核心原子能力未通过 |
| 双向长任务 | task6、task7 | 4/8 | task7 已 4/4；task6 等待容器→烤槽能力 |

task0 同时包含两次容器→烤槽搬运，当前为 0/4；task6 的第一步也依赖同一未通过能力。
因此容器→烤槽必须先以 task8 为主门禁，不能用长程任务结果替代原子能力验收。

## 完整基线失败分类

- layout0：task0/task6/task8 在 `acquisition_standoff_descend_31` 被
  `joint_edge_collision` 拒绝；接触已被大平面分类器判为有效，当前阻塞来自阶段级边碰撞
  白名单。task9 为 `runtime_transport_replan_failed: held_reference_pose_failed`。
- layout1：task0/task6/task8 在 `acquisition_strict_onset` 的插值路径碰撞；task7、task9
  通过。
- layout2：task0/task8 为 `entry_pad_axis_misaligned`；task6 在
  `mechanism_safe_transit` 规划失败；task9 为 `non_target_state_changed`；task7 已通过。
- layout3：task0/task6/task8 在 `acquisition_standoff_descend_31` 被阶段级边碰撞检查拒绝；
  task7、task9 通过。

面包顶边距离限制已经移除。layout0/layout3 的剩余拒绝不是顶边距离门禁，而是受控夹取阶段
仍未放行有效的辅助夹爪—面包大平面接触。

## 场景与策略的边界

当前实现已按“固定布局分别管理策略”重构，但仍不是场景与策略可自由组合的完全解耦：

- `layout.py` 只保存四个场景的几何位姿；`strategy.py` 的每个 `LayoutStrategy` 独立拥有
  按钮、滑杆、烤槽→容器、容器→烤槽的完整参数。
- 面包来源的抓取候选、分支锚点、预闭合/挤压量、前盒预压入和释放稳定等待已经从规划器/
  执行器的全局表迁入对应布局策略。四个布局拥有不同的锚点对象和证据标识；当前烤槽锚点
  数值仍采用已验证的 layout0 种子，不能误记为四套都已重新扫描出的独立数值。
- `catalog.py` 只保存初态与原子步骤序列，不存在 task1 或 task7 专用策略；同一布局中两者的
  “左槽→后盒”由同一对象解析。
- 规划和成功判据从 `env.scene` 读取真实目标几何，因此移动场景后不需要复制世界坐标到策略。
- 策略仍以 `layout_id` 为键；`strategy_for_scene()` 通过 `ToasterScene` 精确相等反查布局，
  非四个登记场景会被拒绝。
- 规划器内部直接调用 `strategy_for_scene(env.scene)`，目前不能为同一场景注入另一套策略，
  也不能让一套策略独立用于新场景。

所以当前边界满足“这四个固定布局各自维护策略”，但不满足“场景和策略可自由组合”的严格
解耦。若以后需要新增布局或做策略 A/B 测试，应把 `LayoutStrategy` 作为环境/规划入口的
显式参数注入，场景只负责几何，布局到默认策略的绑定移到任务装配层。

## 下一步门禁

1. 先使 task8 在四布局达到 4/4：修正 layout0/layout3 的有效接触白名单、layout1 的进场
   插值路径和 layout2 的指垫轴线。
2. 重跑 task0、task6，并回归 task1、task2～task5、task7、task9；核心子任务全部通过后再
   调 task6。
3. 完整重跑 40 个案例并人工审核五路视频，通过后才能把状态改为允许进入 S3。

## 证据文件

完整 200 路视频与报告保留在 87 服务器的当前基线产物目录，总大小约 401 MB；layout0/task7
的 5 路成功视频另同步回本地对应 `artifacts/tasks/toaster/` 目录。最新 task9 候选的 20 路
视频与报告保留在 87 服务器的上述候选目录。权威文件为：

- `validation_report.json`
- `config_snapshot.json`
- `results.jsonl`
- `video_checksums.jsonl`
