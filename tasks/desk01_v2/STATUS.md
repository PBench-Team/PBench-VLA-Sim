# DESK01 v2 当前状态

更新日期：2026-08-22

## 结论

DESK01 v2 已进入 S3 专家数据生产。D1–D5、9 个 task、命名盒位和 450 条成功 episode 配额
已经冻结在 `data/scenes.json`、`layouts.py` 与 `data/collection_plan.json`。活动代码、数据合同
和闭环评测统一使用任务 ID `desk01_v2`。

87 服务器上的 450 条计划已完成采集。审计确认旧数据不仅在 `carry_detour` 中间点存在速度
不连续，Menagerie 默认执行器还会被 25 Hz 阶梯目标激励，实际关节产生逐帧反向修正。仅修改
插值的 smoothstep 与 PCHIP 两版均未通过视频人工验收，不能视为修复版。

当前最小修正只把 DESK01 前 5 个机械臂关节局部设为 `kv=4.0`、关节阻尼 `2.0`，原有线性
插值、速度、时长和 `±2.94` 力矩上限保持不变。27 个覆盖全部 9 个 task 的动态实例达到
Top-1 19/27、Success@2 22/27（81.5%）；D4 Success@2 为 5/9（55.6%），没有降低修改前的
总体 Success@2。`tasks.desk01_v2.jitter` 在原 D1 示例中检出 18 段持续抖动，在仅 `kv=4.0`
时仍有 8 段，在相同 seed 的最终局部修正中为 0；D4/task2 四物体代表实例也为 0。完整 450 条
重采尚未启动。

## 采集合同

| 场景 | task 数 | 每 task 配额 | 当前布局策略 |
| --- | ---: | ---: | --- |
| D1 | 2 | 50 | 每 task 一个专属盒位 |
| D2 | 1 | 50 | 中后偏左 |
| D3 | 1 | 50 | 中后偏右 |
| D4 | 3 | 50 | 受限物块域；红左黄右 20，再红右黄左 30 |
| D5 | 2 | 50 | 中右 20，再中左 30 |

总计 450 条。失败 attempt 不消耗配额，也不会推进到下一 segment。`collect-plan` 直接读取权威
计划并按顺序采集、合并，分段 seed、attempt 上限、`sampling_mode`、`layout_id` 和
`object_order` 不再由仓库外脚本维护。所有 D1–D5 segment 均只对目标物块按初始中心 x 从左到右
夹取；x 相同时按 `block_id` 排序。

## 已验证事实

- D1–D5 的 14 个 task/layout 组合均通过初态物理检查。
- D1 task0、D2 task0、D3 task0，以及 D5 两个中左布局通过首轮 Success@2 自动门禁。
- D1 task1 与 D5 中右布局低于 80% 参考线；当前授权允许记录 WARNING 后继续保存通过全部硬门禁
  的成功 episode。
- D4 使用 `task_layout_restricted` 将物块中心限制为 `y <= 0.180 m`；夹取顺序与其他场景一样
  固定为 `left_to_right`。

## 当前门禁

- 3 N acquisition、5 mm 最大压入、release 前连续失联、最终语义、回位和文件完整性仍为硬门禁。
- manifest 必须记录 `task=desk01_v2`、`scene_catalog_sha256` 和逐 episode `layout_id`。
- D4/D5 的分段合并必须复制、校验并在 `video_checksums.jsonl` 中保留可选 preview 哈希；已有
  数据未在本轮原地改写。
- 自动 train-seen/heldout 评测必须保持每条 episode 的 `layout_id`；catalog 哈希不匹配时拒绝运行。
- 固定 benchmark 尚未重新冻结。生成器为 `tools/sim_robot/generate_benchmarks.py`，正式 suite
  只能在 87 上完成 250-step 初态物理验证后写入 `src/so101_sim_robot/benchmarks/`。
