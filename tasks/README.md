# 任务工作区（tasks/）

本目录是 SO101 VLA 的 v2 任务工作区。新任务只在这里开发；v1 数据管线已经迁入
`archive/picklift_v1/`，只作为 legacy 参考，不再新增实现。

## 当前目录

```text
tasks/
  _template/                 # 新任务模板
  assets/                    # 可复用任务资产
  common/                    # 场景、专家、采集与 eval 公共层
  desk_place_all/            # S3：三相机数据集发布前人工验收
  desk_place_all_v2/         # S1：重新验证固定初态与场景
  desk_sort_same_color/      # S1：同色匹配任务与 50 条场景设计
```

任务在 S1 至少包含 `README.md` 和 `scene.py`；进入 S2 后新增 `feasibility/`，进入采集后
增加 `expert/`，进入闭环评测后增加 `eval/`。

## 必须遵守的规则

- `scene.py` 是采集与闭环 eval 共用的唯一场景源，包含环境构建、英文 instruction 与成功判据。
- 生命周期为 S0 资产引入、S1 场景设计、S2 可行性验证、S3 专家采集、S4 训练、S5 闭环 eval、S6 归档。
  **S2 的多视角视频人工验收是 S3 的前置门禁。**
- 新任务全链路使用弧度。数据集使用 LeRobot v2.1；关节列为
  `observation.pos_state` / `pos_action`，EEF 列为
  `observation.eef_state` / `eef_action`，并由 `modality.json` 声明。
- 每个采集 attempt 都写入 `meta/trials.jsonl`；闭环 eval 必须落盘
  `results.jsonl` 和 `summary.json`，无论成功或失败。
- 数据集、权重、MP4 与其他生成产物不进 Git；任务 README、NOTES、结论性 JSON 与代码进 Git。
- 任务文档正文使用中文；文件与目录使用 ASCII 命名。

## 状态看板

| 任务 | 阶段 | 当前状态 |
| --- | --- | --- |
| `desk_place_all` | S3 | 白色三相机正式集已完成自动门禁，待人工抽查与原子发布。 |
| `desk_place_all_v2` | S1 | 固定初态与前移基座方案待无头冒烟和人工验收。 |
| `desk_sort_same_color` | S1 | 已保留场景与 50 条任务设计；待将设计接入场景后进入 S2 可行性验证。 |
