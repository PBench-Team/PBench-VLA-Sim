# DESK01 生产任务

DESK01 使用 SO101 在随机桌面布局中，根据显式英文指令把物块放入指定盒子。当前活动目录只
包含已经进行正式连续轨迹采集的 D1、D2；A/B/C、无干扰 sweep 和历次标定工具保存在
[`archive/desk01_v1`](../../archive/desk01_v1/) 中。

## 当前场景

| 场景 | 资产与目标 | 当前用途 |
| --- | --- | --- |
| D1 | 蓝色 L 块→蓝色小盒；红色长方体→红色小盒 | 小盒抓取、释放和 fallback 优化 |
| D2 | 黄色长方体、黄色 L 块→红色大盒 | 当前稳定生产基线 |

盒子和物块从同一完整桌面域连续采样；盒子 yaw 为 ±20°，物块 yaw 覆盖一周。生产固定使用
`initial_clearance_guided`，只排除初始机械臂占用等可预判无效布局。`full_table` 仅供 Web
或 `probe` 显式诊断。每个 seed 唯一对应一个布局，失败不会在内部换 seed。

用于低随机度数据对照的 `fixed_boxes` 模式把盒子以 yaw=0 固定在桌面远端：后沿留 80 mm，
盒组按目录顺序以 80 mm 间隔横向居中；物块只在盒子前方、满足现有可达与碰撞门禁的区域
连续随机。该模式必须通过 CLI 显式选择，不改变上述默认生产路径。

## 执行合同

- 规划器直接搜索盒内排布、物体顺序、抓取候选和连续路径。上一物体安全 retreat 是下一物体
  的起点；全部物体完成后才碰撞检查回共享初始姿态。
- 动态失败会重建相同 `SceneInstance`，保留成功前缀、排布和顺序，排除失败候选后重算连续
  后缀。默认最多两个动态候选，分别报告 Top-1 与 Success@2。
- acquisition 要求指定双侧夹持面初始各 0.5 N、收缩后各 3 N、法向对齐至少 0.8；最大夹爪
  压入 5 mm。release 前连续 3 个 50 Hz 帧与机器人完全失联才判掉落。
- 放置误差不超过 10 mm；最终回位误差不超过 0.02 rad。小盒中的 cuboid/L-block 使用
  70 mm 物体中心释放高度。
- 只有完整 episode 成功、运输接触审核和 Parquet/trace/三视频完整性审核全部通过的数据才写入
  LeRobot v2.1；所有失败 attempt 仍写入 `meta/trials.jsonl`。

## 目录

```text
desk01/
  data/scenes.json        活动 D1/D2 场景与 targets
  data/candidate_scenes.json  未进入 Runner/生产的 D3/D4 候选场景
  catalog.py              纯 Python 目录、指令、分类、枚举和保存
  layout.py               可复现随机布局与几何门禁
  environment.py          MuJoCo 构建和最终成功判定
  validation.py           初态接触、穿透和静置检查
  pipeline.py             sample → physics → continuous plan
  planning/               抓取可靠性、排布、碰撞与连续规划
  expert/                 质量判定、执行、fallback、录制、采集和合并
  web/                    场景编辑、导出、3D 布局和规划诊断
  cli.py / probe.py       统一命令与小规模诊断
```

## 命令

```bash
# 纯 Python：校验并列出活动目录
python -m tasks.desk01 catalog

# 固定 seed 做规划或动态诊断
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 probe \
  --scene D1 --task 0 --seed 200000 --attempts 1 --plan-only

# 单进程正式采集
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 collect \
  --scene D1 --task 0 --seed 200000 \
  --episodes 20 --max-attempts 200 \
  --output-dir "$DATA_ROOT_DIR/desk01_D1_lerobot_v21"

# 多进程分片并自动合并
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 collect \
  --scene D2 --task 0 --seed 300000 \
  --episodes 50 --max-attempts 200 --workers 4 --egl-devices 0,1,2,3 \
  --output-dir "$DATA_ROOT_DIR/desk01_D2_lerobot_v21"

# 固定远端盒子、仅随机前方物块
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 collect \
  --scene D1 --task 0 --seed 400000 --sampling-mode fixed_boxes \
  --episodes 50 --max-attempts 200 --workers 4 --egl-devices 0,1,2,3 \
  --output-dir "$DATA_ROOT_DIR/desk01_D1_fixed_boxes_continuous_50_lerobot_v21"

# 场景编辑和规划诊断
"$SO101_NEXUS_ROOT/.venv/bin/python" -m tasks.desk01 web --port 8000
```

当前数据结果、已知问题与下一步只维护在 [`STATUS.md`](STATUS.md)。历史参数演变不再复制到
活动文档。
