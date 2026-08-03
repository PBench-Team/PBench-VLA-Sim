# 任务卡：<task_name>

> 复制 `_template/` 为 `tasks/<task_name>/` 后，按阶段推进并随手更新本卡。
> 生命周期与门禁定义见 [tasks/README.md](../README.md) §2。
> 生成产物保存到 `artifacts/tasks/<task_name>/YYYYMMDDHHmm_<description>/`。
> 数据集产物保存到
> artifacts/datasets/sim/<task_name>/YYYYMMDDHHmm_<description>/

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | 例：SO101 从关闭状态拉开冰箱上门 ≥ 95° |
| 语言指令 | `scene.py` TASK 元信息为准，此处抄录，例：`Open the fridge door.` |
| 成功判据 | 例：门铰链角 ≥ 95°，且撤臂后不回弹低于 90° |
| 所用资产 | `assets/<object>/`（列出并链接） |
| 当前阶段 | S0 / S1 / S2 / S3 / S4 / S5 / S6 |

## 阶段记录

### S0 资产引入
- [ ] STL 预检（二进制 / 单位 / 包围盒）
- [ ] 凸分解方案（CoACD / 手工，件数、依据）
- [ ] manifest.json + 静置验证

### S1 场景设计
- [ ] `scene.py`：make_env + TASK 元信息 + 成功判据
- [ ] 无头渲染冒烟、spawn 无穿模

### S2 可行性验证
- [ ] 探针脚本：<列出 probe_*.py 及验证的动作>
- [ ] 多视角验收视频：`feasibility/videos/<final_xxx>.mp4`
- [ ] `feasibility/NOTES.md`：参数边界 + 失败原因（专家设计输入）

### S3 专家采集
- [ ] expert.py（随机化参数表 / 路径变体列表）
- [ ] smoke 小批量 → v2.0 自检 + starVLA loader 实测
- [ ] 正式数据集：`datasets/<task>_lerobot_v2`（成功 N 条 / attempt M 次）

### S4 训练
- run_id：`so101_<task>_<route>`；服务器 / 路线：
- loss 曲线结论：

### S5 闭环 eval
- held-out：`eval/results/<run_id>_<date>/summary.json` → 成功率 x/N
- train-seen：同上 → 成功率 x/N

## 结果索引

| 日期 | 事件 | 指向 |
| --- | --- | --- |
| | 例：可行性验收 | `feasibility/videos/final_full.mp4` |
| | 例：首次闭环 eval | `eval/results/..._20260715/summary.json` |

## 复盘与经验

（踩坑、参数边界、为什么这样设计——沿用 `仿真stl/automation/fridge/README.md` 的写法。）
