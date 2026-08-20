# sim_collect_studio

浏览器里的 MuJoCo 遥操数据采集台。手选任务、四路视角对照、人工决定开始 / 结束 / 保存。

面向用户的完整操作说明见 [`../docs/04-mac-sim-teleop.md`](../docs/04-mac-sim-teleop.md)。
本文件只记录给改代码的人看的架构约定。

```bash
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio        # http://127.0.0.1:8601
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio export --family microwave --name v1
../so101-nexus-mujoco/.venv/bin/python -m sim_collect_studio list   --family toaster
```

## 模块

| 文件 | 职责 |
| --- | --- |
| `cli.py` / `__main__.py` | `serve` / `export` / `list` 三个子命令 |
| `server.py` | 全部 REST 路由；模块级单例 `session` 与 `EXPORT_JOB` |
| `paths.py` | 路径常量。episode 库在 `artifacts/tasks/<family>/teleop_studio/` |
| `registry.py` | 任务清单（从两个 catalog 派生）与 `TaskWorld`（模型持有 / 切任务 / 重置） |
| `leader.py` | 物理 leader 连接封装 + `FakeLeader` |
| `views.py` | `PreviewService`：独立线程里渲染四路并编码 JPEG |
| `session.py` | `StudioSession`：常驻 25 Hz 控制环 + 录制状态机 |
| `library.py` | `staging → library → trash`，`meta.json` 即索引 |
| `exporter.py` | 离线重放渲染 → `LeRobotV21Writer`；也负责保存后的审核视频 |
| `gl.py` | 进程级离屏渲染互斥锁 |
| `static/index.html` | 单文件 vanilla JS 前端，无构建步骤 |

## 必须遵守的约定

1. **不做任何自动判据。** 采集台不得 import 任务的 `success.py`，不得做接触审计、穿透
   检查或回位检查。唯一保留的限制是把 leader 映射值 clip 到执行器 `ctrlrange` —— 那是
   物理必需，不是质量门禁。成功位只来自人工保存动作，`quality_gate` 恒为 `human_only`。

2. **任务定义的唯一权威源仍是各任务的 `catalog.py`。** `registry.py` 只做汇总，不得复制
   task id、instruction 或初态；初态一律走 `env.reset()` / `instance_for_task()`。

3. **控制环整拍持 `StudioSession._lock`。** `mj_step` 不能与 `env.reset()` / 初态同步并发
   改同一个 `MjData` —— 那是未定义行为，实测会偶发 `SIGBUS`。40 个 `mj_step` 只要 0.9 ms，
   占 40 ms 周期不到 3%，持锁代价可以忽略。同理，控制环每拍必须在锁里重新取一次
   `world / arm / mapper / preview`，跨任务族切换会把它们整组换掉。

4. **渲染绝不能放进控制环。** 本机实测 `mujoco.Renderer.render()` 在 macOS 上有约 12–14 ms
   固定开销（`glReadPixels` 同步），**与分辨率几乎无关**，四路一轮 43–48 ms，直接放进
   25 Hz 控制环（每拍 40 ms）必然溢出。预览线程用自己的 `MjData` 和 `Renderer`，控制环只
   `publish()` 一份 `qpos/qvel` 快照。

   同一条性质决定了预览默认就用 640×480：4 倍像素只多花约 7%（43.1 → 46.1 ms），
   降分辨率省不到时间，只会让画面糊。640×480 也是场景 XML `<global offwidth/offheight>`
   的硬上限，`PreviewService` 会按 `model.vis.global_.offwidth/offheight` 钳住。

5. **仿真与真机的 `wrist_roll` 零位相同，默认偏置是 0。** 上游
   `so101_nexus_core` 的 `DEFAULT_WRIST_ROLL_OFFSET_DEG = -90` 没有物理依据，套用会让
   同一个 leader 姿态在仿真里比真机从动臂多转 90°。依据与反证见
   `tests/test_sim_studio_wrist_alignment.py`，改这个默认值前先让那组测试跑过。

6. **所有离屏渲染都要走 `gl.RENDER_LOCK`。** 预览、审核视频、导出各有自己的 GL context，
   多个同时活跃会偶发 `SIGBUS`（不是每次都复现，不能靠"跑过一次"判定安全）。新增任何
   渲染路径都必须加锁。

7. **写盘契约只有一份。** 导出必须复用 `tasks/common/recorder.py::LeRobotV21Writer`，
   不要在这里另写 parquet / meta 生成，否则会与脚本专家数据分叉。

8. **保存要立刻返回。** `save()` 同步只做状态切换与 `states.npz` 落盘（在锁外压缩），
   审核视频渲染和晋升 library 走后台线程，操作者可以马上录下一条。

## 测试

```bash
../so101-nexus-mujoco/.venv/bin/python -m pytest tests/test_sim_studio_*.py
```

`test_sim_studio_export.py` 里的端到端用例用 `FakeLeader` 真跑控制环与渲染，不需要硬件。
