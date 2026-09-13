# 任务卡：<task_name>

> 复制 `_template/` 为 `tasks/<task_name>/` 后，按阶段推进并随手更新本卡。
> 生命周期与门禁定义见 [tasks/README.md](../README.md)。
> 生成产物保存到 `artifacts/tasks/<task_name>/YYYYMMDDHHmm_<description>/`。
> 数据集产物保存到
> artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | 例：SO101 从关闭状态拉开冰箱上门 ≥ 95° |
| 语言指令 | 链接任务 catalog 中的权威定义 |
| 成功判据 | 例：门铰链角 ≥ 95°，且撤臂后不回弹低于 90° |
| 所用资产 | `assets/<object>/`（列出并链接） |
| 当前阶段 | S0 / S1 / S2 / S3 / S4 / S5 / S6 |

## 阶段记录

### S0 资产引入
- [ ] STL 预检（二进制 / 单位 / 包围盒）
- [ ] 凸分解方案（CoACD / 手工，件数、依据）
- [ ] manifest.json + 静置验证

### S1 场景设计
- [ ] 唯一场景源、任务 catalog 和成功判据
- [ ] 无头渲染冒烟、spawn 无穿模

### S2 可行性验证
- [ ] 探针脚本：<列出 probe_*.py 及验证的动作>
- [ ] 多视角验收视频与结构化日志保存到本次迭代产物目录
- [ ] 记录有效参数边界与验收结论

### S3 专家采集
- [ ] expert.py（随机化参数表 / 路径变体列表）
- [ ] 小批量试采 → LeRobot v2.1 完整性校验 + 模型框架 loader 实测
- [ ] 正式数据集保存到 `artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/`
- [ ] 记录成功 episode 数与 attempt 数，失败轨迹不进入训练

### S4 训练
- run_id：`so101_<task>_<route>`；服务器 / 路线：
- loss 曲线结论：

### S5 闭环 eval
- 记录评测规则、显式布局、模型 checkpoint 与执行参数
- 保存 `results.jsonl`、`summary.json` 和三视角视频，链接本次评测产物目录

## 结果索引

| 日期 | 事件 | 指向 |
| --- | --- | --- |
| | 可行性验收 | 本次迭代的产物目录 |
| | 闭环评测 | 本次评测的 `summary.json` |
