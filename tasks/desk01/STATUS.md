# DESK01 当前状态

更新日期：2026-08-12

## 结论

DESK01 已进入 S3 专家数据生产。活动范围为 D1/D2，生产轨迹统一使用连续多夹取。预验证在
至少 20 个动态实例后检查 Success@2 约 80%；未达到时写 WARNING，但不会丢弃已经通过全部
质量与文件门禁的成功 episode。

| 现有数据集 | 规划与动态结果 | 产物 |
| --- | --- | --- |
| D1 正式 50 条 | 91 个可执行实例，Top-1 45.1%，Success@2 54.9%，端到端 37.3% | 33,328 帧 |
| D2 正式 50 条 | 56 个可执行实例，Top-1 78.6%，Success@2 50/56（89.3%），端到端 83.3% | 33,879 帧 |

D1/D2 合计 100 个 Parquet、100 个 trace、300 个三相机视频。帧数、完整解码和 SHA-256 已
逐条复验通过。数据位于 87：

```text
artifacts/datasets/desk01_D1_continuous_50_lerobot_v21/
artifacts/datasets/desk01_D2_continuous_50_lerobot_v21/
```

## SO101 形态变体验证

2026-08-12 完成 9 个 `kinematic_proxy_v1` 同拓扑变体的独立全链路验证。build、drive、IK、
scene、plan-only 和三视角人工检查均为 9/9；正式 D2 动态门禁为 8/9。唯一失败的
`link_short` 为 Success@2 19/24（79.17%），低于 80% 门槛，因此没有为它采集 pilot 数据。
其余 8 个变体各完成 3 条数据 proof，共 24 episodes、14,446 帧，后验完整性审核全部通过；
`combo_extra` 虽为非门禁外推压力点，也完成了全链路。

权威产物已迁移到 87 的独立目录，不再与现有 task/dataset 产物混放：

```text
/work/pengkun/so101-vla-migration/artifacts/morphology/202608120111_so101_morphology_feasibility
```

机器可读 live path 和 8 个内置数据集已从新位置复验通过；`relocation.json` / `RUN_RECORD.md`
保留迁移映射，两份原样保留的 console log 则保留运行时旧路径。完整实验事实、限制和复现合同见
[MORPHOLOGY_FEASIBILITY.md](MORPHOLOGY_FEASIBILITY.md)。本次实验只验证同拓扑 morphology proxy
的工程可行性，不包含冻结 VLA checkpoint 或真实异构机械臂评测。

## 重构回归

2026-08-02 在 87 上对重构后的 guided + continuous 唯一生产路径做了无渲染
固定 seed 回归：

| 场景 | seed | 可规划 | Top-1 | Success@2 | 端到端 |
| --- | --- | ---: | ---: | ---: | ---: |
| D1 | 200000–200031 | 32/32 | 25/32（78.1%） | 26/32（81.3%） | 26/32（81.3%） |
| D2 | 300000–300059 | 55/60 | 41/55（74.5%） | 48/55（87.3%） | 48/60（80.0%） |

D1 已超过 80% 预验证警戒线；D2 动态成功率仍高于警戒线，但可规划数比归档的
正式基线少 1 个，作为后续固定 seed 回归观察项，不在本次结构重构中扩大场景
排除范围或放宽质量门禁。

同日完成 D1/D2 各 1 条真实三相机采集冒烟，均一次成功；另用 2 个 worker
并行采集并自动合并 2 条 D1 episode。Parquet、trace、三路视频、帧索引和视频
SHA-256 完整性检查全部通过。冒烟产物仅保留在 87 的 `artifacts/` 中，不经
Mutagen 回传。

## 当前实现

- D1 的 L-block→小盒和 cuboid→小盒均在物体中心 70 mm 高度释放；L-block→小盒使用 D1
  实测候选优先级。随机布局范围和所有质量门禁未放宽。
- 生产只使用 `initial_clearance_guided`；抓取候选按几何和实测可靠性排序，首个完整可行候选
  即停止。失败时最多再尝试一个候选。
- 一次无渲染动态执行记录 25 Hz 完整状态；成功后离线恢复状态并渲染三相机，不做第二次动态
  重放。分片合并前后使用同一完整性审核。
- 单/多进程采集合并为同一个 CLI。多进程必须为每个 worker 显式分配 EGL 设备。

## 已知问题与下一步

- D1 固定回归剩余 6 个动态失败；D2 有 5 个静态连续规划无解、7 个 Success@2
  动态失败。失败主要集中于双侧接触与个别 robot/box 接触。
- 后续性能调整必须在相同 seed 上做前后配对，不放宽 3 N、5 mm 和文件完整性合同。
- 当前结构重构已完成；下一项独立工作是对上述固定失败做性能专项，而不是再添加
  历史兼容分支。
