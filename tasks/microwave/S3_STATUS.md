# Microwave S3 v1 历史结果与 v2 正式数据状态

本文件记录 Microwave 正式专家数据采集的当前状态。S2 策略结论见
[`S2_STATUS.md`](S2_STATUS.md)，权威配额见
[`data/collection_plan.json`](data/collection_plan.json)。

## 当前结论

- v1 状态：`complete`，保留为历史数据和证据，不原地修改或与 v2 episode 混合。
- v2 状态：`automatic_collection_complete_manual_review_pending`；324 条正式数据已独立重采、合并，
  最终 7-worker 自动验证通过。完成计划中的三视角人工抽检后才能标记 S3 v2 `complete`。
- v2 并行：1131 项策略验证、11 项全写盘预检、正式 shard 调度和最终数据验证均固定为 7/7
  worker，不允许逐任务串行运行。
- v2 正式数据：`artifacts/datasets/sim/microwave/202608261740_real_quota_v2/`；采集与策略证据位于
  `artifacts/tasks/microwave/202608261740_diversity_s3_v2/`，恢复证据位于
  `artifacts/tasks/microwave/202608261943_collection_recovery_safety_retry/`。
- 本阶段不划分 heldout 数据，不开始训练。

## v2 合同

- 门初态和开门目标统一为 `95–125°`，基准仍为 110°；开门完成后无抬升，沿实时门外法向
  退出 50 mm，task0 再笛卡尔直缩并短程 settle。
- 仅 task4、task10 编译提拉米苏，其他九项任务模型中不包含该物体。
- task7–10 每任务 24 条精确旋钮初态、16 条带内变化初态；变化四层各 4 条，最终目标固定为
  `0°/-90°`。原子 task7 沿用右端 `[-10,0]°` 成功区间；task8–10 的三个稳定样本最大端点误差
  不超过 2°。
- task10 关门和最后旋钮阶段在机器人未直接接触抽屉时，抽屉被动漂移只记录、不拒收；直接接触
  仍失败，且最终抽屉仍须不超过 10 mm。
- 旋钮铰链阻尼冻结为 `0.064`，摩擦损失保持 `0.02`；右转左命中左端后在同一腕滚段增加 `2°`
  预载。task8 预载扫描的 exact/varied 分别为 `36/36`、`24/24`，最大稳定端点误差为
  `1.30°/1.16°`，安全检查 `60/60`。
- 钩点维持 S2 已验证范围：开门 `[-10,+5] mm`、抽屉 `[-5,0] mm`。

## v2 策略验证与正式数据

87 上的 7/7 worker 全矩阵结果保存在
`artifacts/tasks/microwave/202608261740_diversity_s3_v2/`：1131 次 attempt 中 1109 次通过，
所有任务总体、路径模板、旋钮 exact/varied、提拉米苏左右区域和联合随机成功率均超过 80%，
40 份自动选取的三视角视频均可解码。旋钮相关结果为：task7 `61/61`、task8 `60/61`，task9
联合随机 exact/varied `36/36`、`24/24`，task10 联合随机 exact/varied `35/36`、`23/24`。

该策略报告为 `automatic_checks_passed=false`、`safety_checks_passed=false`。经明确授权，本轮采集
保留 accepted episode 的全部门禁，但将不合格 attempt 丢弃并按原槽位补位；仅渲染、parquet、
trace、视频和 metadata 等数据完整性错误停止队列。策略报告未被修改或伪造为通过。

正式采集结果：

- 11/11 项 collection-profile 全写盘预检通过，11 个 task shard 最终均达到冻结配额。
- 328 次 attempt 产出 324 条 accepted episode；丢弃 2 次旋钮端点失败、1 次安全失败和 1 次语义
  失败。所有失败仅保留在 `meta/trials.jsonl`，没有对应训练 episode。
- 最终数据包含 324 个 parquet、324 个 expert trace 和 972 个三视角视频；任务配额、路径/节奏
  各 108 条、旋钮 exact/varied、提拉米苏侧别和候选覆盖全部匹配。
- 最终验证固定使用 7/7 worker，`metadata_errors=[]`、`distribution_errors=[]`、
  `failed_episode_count=0`，manifest 为 `automatic_checks_passed=true`。
- task5、task8、task10 的 attempt 成功率分别为 `24/25`、`40/41`、`40/42`，其余任务为 100%；
  所有任务、路径、节奏、旋钮模式和提拉米苏侧别均高于 80%。
- 源码快照 SHA-256 为
  `a76ffb9a8cbe21a65d3b87336c237eee4d4b4b4bacb9ab87448b6b111e7852f8`。第一次合并因 validator
  错误要求 rejected safety trial 也必须通过安全门禁而保留为失败证据；修正规则后从原始 11 shard
  重新合并通过，没有重采或改写 accepted episode。

## v1 正式结果

- 11/11 项 collection-profile 全写盘预检通过；11 个正式 task shard 全部通过，没有跳过任务或硬停止。
- 325 次 attempt 产出 324 条 accepted episode：324 个 parquet、324 个 expert trace、972 个三路训练视频；
  仅 task10 `slot19/seed1100019` 出现一次普通语义失败，同槽位 `retry1/seed1100059` 补采成功。
- 硬失败、禁止接触、桌面压入、非目标机构扰动与接触前旋钮变化均为零；324 条 episode 的语义、
  动作规范、回位、帧同步、视频解码与 checksum 全部通过。
- task10 attempt 成功率为 `40/41 = 97.56%`，其余任务为 100%；`high_clearance` 和 P90
  分别为 `108/109 = 99.08%`，其他路径和节奏为 100%。task10 左侧为 `20/21 = 95.24%`，
  其他提拉米苏侧别为 100%。
- task4 覆盖 10 个候选 ID，X/Y 轴 `15/15`、固定爪负/正侧 `16/14`；task10 覆盖 15 个
  候选 ID，X/Y 轴 `19/21`、固定爪负/正侧 `19/21`。
- 人工复核从每个任务的 `reference/high_clearance/wide_standoff` 各选一条，共 33 条三视角视频；
  task4 和 task10 的三条样本均同时覆盖左右区域、X/Y 夹取轴和正/负固定爪侧。结果见
  `artifacts/tasks/microwave/202608252356_s3_collection/manual_review/manual_review_manifest.json`。
- 最终 manifest 的 plan、episode configs 和源码快照 SHA-256 分别为
  `ae8b3de1d7f65c71086022dc51fc99eaacaea6a70bb39b16f6e6860e174b0694`、
  `e53506f65559fd4c00d1a6ef0e87a29406ef3fcdf075da57f0049ef1d01c4605`、
  `b80332df652d238527341d448d1f10576ffa5e8ddb2d85b8bf54bc8aeb04ea91`。

v1 正式采集前的定向修复复验保存在
`artifacts/tasks/microwave/202608252351_s3_tiramisu_clearance_validation/`：70 个 task4/task10
正式 slot 使用 7 worker 并行执行，安全 `70/70`，task4 成功 `30/30`，task10 成功 `39/40`，
全部 task/path/side 成功率门禁通过。首轮安全硬停止证据保留在
`artifacts/tasks/microwave/202608252257_s3_collection/`，该轮未发布数据集。

## v2 冻结配额

| task | 成功配额 | 最大 attempt |
| ---: | ---: | ---: |
| 0 | 20 | 40 |
| 1 | 25 | 50 |
| 2 | 22 | 44 |
| 3 | 23 | 46 |
| 4 | 30 | 60 |
| 5 | 24 | 48 |
| 6 | 20 | 40 |
| 7 | 40 | 80 |
| 8 | 40 | 80 |
| 9 | 40 | 80 |
| 10 | 40 | 80 |

全数据集九个路径/节奏单元各 36 条；三种路径各 108 条，P10/P50/P90 各 108 条。所有任务
允许变化的连续字段采用四个等宽层内连续采样。task4 左右各 15 条，task10 左右各 20 条；
两项提拉米苏任务均覆盖 8 个 yaw 分层、初始/释放位置分层和均衡的释放 X 正负侧。task7–10
各包含 24 条 `exact` 和 16 条 `varied` 旋钮初态，变化四层各 4 条。

## 执行与门禁

```bash
MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave validate-v2 \
  --output-dir ../artifacts/tasks/microwave/<timestamp>_diversity_s3_v2 \
  --max-workers 7

MUJOCO_GL=egl uv run --project ../so101-nexus-mujoco \
  --package so101-nexus-mujoco python -m tasks.microwave collect \
  --dataset-root ../artifacts/datasets/sim/microwave/<timestamp>_real_quota_v2 \
  --max-workers 7
```

先以单个 7-worker 池完成 1131 项 v2 边界与联合随机验证。通过后，正式 CLI 自动以 7/7 worker
完成 11 项 collection-profile 全写盘预检，再最多同时运行 7 个独立 task shard。不合格 attempt
保留 trial 并按槽位补采；只有数据完整性失败停止派发新任务。11 个 shard 全部通过后才执行
确定性合并和完整数据验证。
验证和采集路径中的 `<timestamp>` 必须相同；正式 CLI 会在写入前校验同目录中的 1131 条前置
验证证据。

完成门禁为：324 个 parquet、324 个 expert trace、972 个三路训练视频及逐 episode checksum
全部有效；任务、路径、节奏和连续分层配额完全匹配；每个任务/路径/节奏、旋钮 exact/varied
模式及提拉米苏侧别的 attempt 成功率不低于 80%；task7 稳定终态落入右端 `[-10,0]°`，task8–10
旋钮稳定端点误差不超过 2°；禁止接触与机构扰动为零；至少 33 份任务乘路径视频完成人工验收，
task0 另外覆盖全部九个路径×节奏组合。

v2 三视角人工抽检完成前不得把状态改为 `complete`；heldout 划分和训练属于后续阶段。
