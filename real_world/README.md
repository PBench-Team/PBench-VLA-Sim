# 真机工作区

本目录承载真实 SO101 环境产生或使用的资源；不包含 MuJoCo 场景、仿真专家或仿真闭环实现。

## 目录约定

```text
real_world/
  datasets/                         # 真机 LeRobot 数据集，不进 Git
  evaluation/
    offline_policy/                 # 真机数据上的 teacher-forced 开环评测
    on_robot/                       # 真机闭环评测结果约定
```

`evaluation/offline_policy/` 只衡量模型对已采集数据的动作重建质量，不能作为真机任务成功率。
真正向 SO101 下发动作的闭环结果应写入 `evaluation/on_robot/`，并保存逐条
`results.jsonl`、`summary.json` 和视频索引。

真机训练权重在 MuJoCo 中的闭环评测不属于本目录，位于
`tasks/<task>/eval/real_policy_in_sim/`。

真机部署工作台（硬件、算力监视、policy server 启动命令、闭环控制）不在本仓，位于
`$STARVLA_ROOT/deployment/real_robot/`，与服务端 `deployment/model_server/` 成对维护。
