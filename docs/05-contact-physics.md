# 接触卡死诊断与修复

当前物理版本：`so101-contact-v8-series-compliance`。

## 串联柔度与夹爪碰撞盒（v8）

`shoulder_lift`、`elbow_flex`、`wrist_flex` 之后各加一个同轴被动铰链（`link_flex` 类），模拟编码器之后的
连杆下垂；固定颚无名碰撞盒与 `moving_jaw_box1` 收紧到所覆盖的 CAD 包围盒。参数与依据见
[PROVENANCE.md](../tasks/assets/robotstudio_so101/PROVENANCE.md)。模型 `nq`/`nv` 各增加 3，
保存完整积分状态的旧夹具与 `--record-physics` 轨迹不能直接载入新模型。

## 肘关节舵机标定（v7）

`elbow_flex` 采用独立的 `sts3215_elbow` 舵机类，参数与验证依据见
[PROVENANCE.md](../tasks/assets/robotstudio_so101/PROVENANCE.md)。动力学参数变更同步更新
immutable 配置与 trial hash 中的物理版本；v6 及更早的 run 需新建输出目录评测。

## 腕部相机支架对齐（v6）

`camera_box2` 与支架可视模型在 `camera_mount` 坐标系内同步平移
(-3.42, -6.94, +21.27) mm，修正真机轨迹回放时支架与家电过深接触的问题。
相机外参、原有质量、质心和惯量保持不变，资产细节见
[PROVENANCE.md](../tasks/assets/robotstudio_so101/PROVENANCE.md)。
几何变化使 immutable 配置与 trial hash 更新，v5 及更早的 run 需新建输出目录评测。

## DESK局部壁面释放（v3）

来源为 `20260919100614_30000_h25/jobs/1-3_round1/result.json`。夹爪在完成红块放置后
停在红盒内，自动回位失败。仓库保存其布局与终态姿态：
`tests/fixtures/pbench/red_box_contact.json`。

用当前模型恢复该终态 qpos，速度置零，再执行同一条 smoothstep 自动回位：

| 设置 | 回位 | 最大终态关节误差 | 控制步采样最大穿透 |
| --- | --- | --- | --- |
| 旧壁面 `condim=6`、NoSlip=5 | 失败 | 2.453947 rad | 0.160 mm |
| 局部壁面 `condim=3`、NoSlip=5 | 成功 | 0.000397 rad | 0.091 mm |

旧结果没有速度、warmstart 或逐帧动作，因此这是终态撤离实验，不是原模型闭环的精确回放，
也不能据此推算修复后的总分。初始碰撞是 `small_red_front` 与 `fixed_jaw_mesh0`。

NoSlip 是主求解器之后对摩擦维度进行的后处理。此次保留旧全局 NoSlip=5，只为 DESK
容器四侧壁与夹爪碰撞几何声明 `condim=3` 显式 pair。pair 保留旧接触的滑动摩擦、
`solref` 和 `solimp`；被抓物、盒底、桌面和其它任务机构沿用旧配置，其中夹爪抓物接触
仍为 `condim=6`。见
[MuJoCo NoSlip 文档](https://mujoco.readthedocs.io/en/latest/computation/index.html#noslip)。

v3发布时四种场景通过 `tasks.common.scene_base.NOSLIP_ITERATIONS` 保持旧全局配置，局部
pair仅由DESK资产生成。v4新增下述微波炉局部pair，v5再新增吐司机顶盖局部pair。采集与
评测一致；接触版本参与run immutable与trial hash，旧run不允许混合接续。

吐司机滑杆保留旧 `frictionloss`、`solreffriction` 和 `solimpfriction` 默认值；局部修复
不需要机构补偿。

按数据集原始 `pos_action`、50 Hz 分层回放 28 条 DESK 轨迹，覆盖 9 个任务索引和
14 个任务/布局组合。旧模型和局部 pair 均为 26/28 成功，失败的是相同两条轨迹，且无
基础设施错误。这个结果只说明该开环样本未出现回归，不是完整数据集或模型闭环验收，
也不能据此声称恢复了 VLA 闭环成功率。完整逐 episode 结果保存在
`artifacts/contact_release/local_wall_release/comparison.json`，由
`tools/sim_robot/check_local_wall_replay.py` 生成。

独立验收对归档终态及机器人关节索引 3、4、5（从零计数）各正负 0.002 rad 扰动共 7 个案例执行回位，
局部方案 7/7 成功；逐物理子步最大穿透不超过 0.416 mm，结果保存在
`artifacts/contact_release/local_pair_review.json`。模型数组对照确认新增 pair 之外的质量、
惯量、geom、相机、执行器和全局 solver 参数不变，因此外观与相机参数也未改变。

核心、物理记录、机器人资产和可选 EGL 渲染验收共 84 项通过：

```bash
MUJOCO_GL=egl PYTHONPATH=.:src .venv/bin/pytest -q \
  tests/sim_robot/pbench tests/sim_robot/simulation/test_physics_trace.py \
  tests/test_robotstudio_so101_asset.py tests/test_scene_base.py \
  tests/test_migrated_scene_runtime.py
RUN_MUJOCO_RENDER_TEST=1 MUJOCO_GL=egl PYTHONPATH=.:src .venv/bin/pytest -q \
  tests/test_migrated_scene_runtime.py -k renders
```

这些检查不包含 VLA checkpoint 的 GPU 闭环运行，不能证明闭环轨迹零偏移或总体成功率恢复。

## 微波炉门体与上沿释放（v4）

用户观察的原策略阶段分别是：`3-2`夹爪向下压门把手，在很小的可见受力点长时间卡住；
`3-3`夹爪向上顶住上壁内侧，在较大的碰撞区域长时间卡住。旧run没有保存这两个阶段的
逐步状态、动作、速度和solver warmstart。下面的`3-2_round2`、`3-3_round3`实验只从
post-settle snapshot恢复位置、速度归零，再执行回位；其终态接触不能代替原策略阶段的
接触。因此，终态回位成功不证明两个原始策略卡死均已修复。

旧终态回位中，`3-2`的顶板接触最大切向力为3724.51N、切向力/(μ×法向力)为1262.67，
`3-3`为4928.35N和94.60，并出现最高1758.81Nm/1343.96Nm的接触力矩。它们远超对应
滑动摩擦锥，说明六维接触的NoSlip扭转/滚动约束存在数值卡死；这些数值只诊断重建终态，
不能倒推原策略的受力。

v4保留全局`NoSlip=5`，为21个夹爪/相机碰撞geom与32个顶板、89个门体凸分块生成
2541个显式pair。pair采用`condim=3`、滑动摩擦0.6、`solref=(0.005,1)`和旧夹爪
`solimp=(0.9,0.95,0.001,0.5,2)`。仅降为`condim=3`时`3-3`仍卡在约0.496rad；
较短的局部接触时间常数用于排出该snapshot继承的2.796mm重叠。夹爪与蛋糕、抽屉、
拨杆仍沿用六维接触，但门把手属于门体，因此正常挂钩开门的接触求解也会改变。

| 终态 | 旧NoSlip5回位 | v4局部pair回位 | v4最大回位误差 |
| --- | --- | --- | ---: |
| `3-2_round2` | 失败，1.443473rad | 成功 | 0.000404rad |
| `3-3_round3` | 失败，2.063319rad | 成功 | 0.000382rad |

两例及关节1..5各正负0.002rad扰动的独立审核共22/22成功。最大穿透3.25046mm，最大
接触力586.01N，均受继承的初始重叠影响，不能视为真实硬件的温和受力验证。模型数组
审核确认除pair及名称/尺寸元数据外，质量、惯量、碰撞形状、执行器、相机和全局solver
参数未变。

`3-3`接触的`microwave_top_part_023_collision`包围盒约为120×2×4.99mm，凸包体积为
同包围盒体积的99.959%；原始`top.stl`在该区域也有10个三角形和相同x/y范围。整个top
碰撞分解与原网格体积比为1.01069。这说明上沿是CAD中的真实前折边，没有证据表明它由
凸分解粗暴放大；但这不验证夹爪碰撞包络与其可见表面完全一致。

定向探针每1ms采样，采用累计30mm笛卡尔位置微动并保持最后关节目标5秒，不是施加指定
外力。`3-3`上顶探针中，旧版仅上移0.050mm，v4上移6.716mm并侧移9.233mm，摩擦锥
比值从76.97降到约1；它仍保持接触，符合实体折边阻止向上穿透。`3-2`没有原策略姿态，
只能使用成功专家轨迹的一帧真实把手接触作为替代：旧版和v4分别下移19.743mm和
19.013mm，没有复现用户报告的卡死，也没有展示改善。把pair滑动摩擦设为0的非生产
下界实验中，MuJoCo采用约`1e-5`有效摩擦下限，手柄仍只下移19.416mm，上沿仍保持接触；
剩余约束来自多接触几何或位置控制运动学，而不只是滑动摩擦。

小的可见接触面积本身不保证滑动。库仑滑动还取决于切向载荷与法向载荷的比值，多个
夹爪碰撞体、门铰链和执行器约束也能形成力矩平衡或几何互锁。

全部324条归档微波炉`pos_action`轨迹在旧版和v4的现有终态判据下均为324/324成功，
但169条终态评估数值发生变化，最大门角差0.397970rad（22.8°）。该回放不独立验证长
任务的每个中间里程碑，也不是VLA闭环。当前机器GPU驱动不可用，因此尚未验证原策略
阶段的闭环恢复；下一次评测必须启用`--record-physics`保留卡住当时的逐步证据。

复现实验与完整独立审核：

```bash
PYTHONPATH=.:src .venv/bin/python \
  tools/sim_robot/check_microwave_contact_release.py
```

结果分别在`artifacts/contact_release/microwave_surface_release.json`和
`artifacts/contact_release/microwave_review/README.md`。独立回归112项及可选EGL渲染
4项全部通过。

## 吐司机顶盖释放（v5）

来源为checkpoint 19999、seed 42、horizon 50的`2-1_round2`。在远端隔离副本中使用
`--record-physics`重跑后，result状态、milestone、prompt和视频SHA256均与原run一致，
因此补录的完整状态可以作为原问题的精确证据。策略阶段从第3477帧到9000帧持续停滞：
前五轴几乎不动，最大命令误差约0.47rad；`fixed_jaw_mesh0`和`fixed_jaw_box3`同时接触
`toaster_top_cover_part_032_collision`。记录到的最大切向力为294.47N、力矩120.82Nm，
切向力/（0.6×法向力）峰值50.35，属于六维NoSlip扭转/滚动约束的异常数值锁死。

v5保留全局NoSlip=5，为已证实异常的`fixed_jaw_mesh0`、`fixed_jaw_box3`与
`top_cover`的全部64个凸分块生成128个显式pair。pair采用`condim=3`、滑动摩擦0.6、
`solref=(0.01,1)`和旧夹爪`solimp=(0.9,0.95,0.001,0.5,2)`。覆盖整个顶盖避免依赖
一次轨迹中的单个凸分块编号；夹爪与面包、按钮、滑杆、槽导向和机身的有效接触仍沿用
旧六维配置，geom属性不变。顶盖几何、夹爪几何、质量、惯量、相机、执行器和全局solver
参数均未改变。

范围筛选期的1216-pair和128-pair远端run曾使用
`so101-contact-v5-local-toaster-surface-release`。最终128-pair配置改用
`so101-contact-v5-local-toaster-fixed-jaw-release`，使immutable配置拒绝把宽候选run
接续到最终模型；该标记变化不改变任何模型数组。

记录模型在index 4000的单步回放与原state逐位一致。从index 4000和6799恢复完整
`mjSTATE_INTEGRATION`（包括速度、控制和solver warmstart），按时序继续执行原后续250帧
命令时，
旧模型前五轴最大位移分别仅为2.41e-8rad和3.48e-8rad；v5分别移动0.29484rad和
0.29535rad。index 4000再对前五轴各正负0.002rad扰动的10例也全部恢复运动，最大轴
位移范围为0.29284–0.29684rad，所有12例逐1ms采样的最大穿透为1.410mm。这验证的是
真实卡死状态在同一动作下释放，不是闭环任务成功率。

范围筛选阶段的1216-pair候选三轮闭环分数为0.875/0.25/0.875，与旧版相同。round2中
原先3477..9000的长期数值停滞消失，机械臂最终在第8930帧完成`slider_down`，但没有
完成黑色按钮并仍然超时；夹爪还误触非目标面包，使已完成的grasp/place各自减半计分，
故总分仍为0.25。候选在5000..8799帧持续接触
`moving_jaw_mesh1`与`toaster_top_cover_part_024_collision`：最大法向力31.59N、切向力
16.86N、力矩为0，切向力/（0.6×法向力）不超过1。该区间最大关节跟踪误差的中位数为
0.19285rad、P95为0.30140rad，说明整体接触阻碍尚未消失。

从候选trace的index 6000/6500恢复完整状态并继续原后续250帧动作，生产设置逐位复现，
5秒关节活动范围为0.10692/0.14624rad，且全程保持顶盖接触。把局部pair的滑动摩擦设为
诊断下界后，活动范围增至0.34105/0.36336rad，顶盖接触分别降至2411/2087个物理子步；
改成仅法向`condim=1`的结果几乎相同。把`solref`缩短至0.005则几乎没有改善。结合运动学
检查显示策略目标持续向顶盖法向压入约36–40mm，剩余阻碍符合实体顶盖法向约束与普通
滑动摩擦，而不是已修复的扭转/滚动数值锁死。诊断用零摩擦和`condim=1`不进入生产配置；
不应为提高单轮分数删除顶盖碰撞或降低原滑动摩擦。三个实际接触点到原moving-jaw可视
网格最近0.224–0.244mm，到原顶盖可视网格最近0.216–0.221mm，当时接触穿透为
0.435–0.445mm；这些点没有毫米级凸包虚假放大的证据，但不是全网格误差界。

按原始`pos_action`和50Hz完整回放430条归档吐司机轨迹，旧版终态判据为386/430成功，
最终128-pair范围为385/430成功，均无基础设施错误。共有15条发生双向翻转：8条旧成
新败、7条旧败新成，主要是长开环轨迹中面包最终落点分叉，另有少数滑杆、回位或非目标
状态翻转。作为范围对照，19个夹爪geom的1216-pair候选为383/430，缩窄到两个实证geom
减少了净退化。62条分层样本中，两个范围的失败集合相同；在候选真实state中把moving-jaw
顶盖接触恢复为六维后，最大力矩仅0.129Nm且未超出滑动摩擦锥，没有发现将原异常数值锁死
转移到活动夹爪的证据。因此不能声称旧动作零回归；该结果也不是策略闭环验收。最终范围的
完整结果保存在`artifacts/contact_release/toaster_action_replay_evidenced_full/comparison.json`。

最终128-pair模型在同一checkpoint、seed 42、horizon 50下的三轮闭环分数为
0.875/0.75/0.875。round2从旧版0.25提高到0.75：两个prompt都由策略自行回位，分别执行
4551和879个策略帧，没有触发auto-home。`slider_down`、黑按钮、白按钮、左片抓取及放置
依次在第4190、4329、4763、5228、5358帧达成；原顶盖3477..9000长期停滞消失，仅保留
前盒操作阶段1512..1566的短候选窗口。剩余0.25失分来自`slider_up`未达成，以及第一段
误触非目标面包使front grasp/place各减半。round1和round3分数仍为0.875，但动作时序有
变化，不能声称轨迹不变。

复现实验：

```bash
PYTHONPATH=.:src .venv/bin/python tools/sim_robot/check_toaster_contact_release.py
PYTHONPATH=.:src .venv/bin/python tools/sim_robot/check_toaster_residual_contact.py
PYTHONPATH=.:src .venv/bin/python tools/sim_robot/check_toaster_contact_replay.py \
  --dataset-root /archive/public/pengkun/VLA/datasets_so101/sim/toaster \
  --output-dir artifacts/contact_release/toaster_action_replay_evidenced_full \
  --workers 32 --candidate-scopes evidenced --all
```

结论限于：v5修复了已精确复现的六维NoSlip数值卡死，并使该闭环案例从0.25提高到0.75。
round2仍未完成全部节点，430条旧动作也有15条终态双向翻转，因此不能声称完整任务成功、
轨迹不变或旧数据零回归；总体成功率仍需在完整benchmark中验收。

## 运行撤离实验

从仓库根目录运行，无需模型 checkpoint 或 GPU：

```bash
PYTHONPATH=.:src .venv/bin/python tools/sim_robot/check_contact_release.py \
  --result tests/fixtures/pbench/red_box_contact.json \
  --output-dir artifacts/contact_release/red_box
```

生成 `comparison.json` 与 `legacy_wall_condim6/`、`local_wall_pair/` 两套物理记录。
旧评测 DESK 任务 `1-2`/`1-3` 的 `result.json` 也可作为输入；恢复速度为零，仍须按终态
实验解释结果。机构任务有旧快照未保存的耦合关节，应使用新的完整物理记录回放。

## 记录与精确单步回放

新评测命令加 `--record-physics`，每个 trial 生成：

```text
physics/<trial_id>/model.mjb
physics/<trial_id>/trace.npz
```

记录每个控制步前后的 `mjSTATE_INTEGRATION`（含速度、控制、外力和 warmstart）、原始
策略动作、实际关节目标、关节位置/速度/执行器力、prompt 与 policy/auto_home/settle 阶段。
模型文件有 SHA256，trace 记录 MuJoCo 版本。接触表包含机器人参与的接触对、距离、位置
和局部接触坐标系内的六维力；它是最后一个物理子步的采样，不能作为全程峰值。

`result.json.physics_trace.contact_stall_candidates` 标记约一秒内同时满足：前五关节
运动范围小于 0.01 rad，至少 90% 帧跟踪误差大于 0.05 rad，且至少 90% 帧有超过 1 N
的机器人接触。它只是排查线索，不改变动作、计分或终止逻辑；无动作停留 home 应结合
现有 `home_tracker.left_home` 和原始动作分析。

```bash
PYTHONPATH=.:src .venv/bin/python tools/sim_robot/replay_physics_trace.py \
  artifacts/contact_release/red_box/local_wall_pair --index 50
```

`index` 为零起始控制步序号。使用记录时的 MuJoCo 版本，加载同一 MJB 后恢复该步输入并
执行原物理步数，比较完整输出状态；不一致时命令返回非零。该工具不加载 VLA，也不渲染。
记录器在真实接触测试中与未记录轨迹逐位一致，runner 测试覆盖策略、自动回位和静置回放。

物理记录为可选项，会增加内存、磁盘和墙钟开销。录制过程中异常中断会标记未完成步骤；
成功关闭前不会发布新的 trace.npz。模型闭环的新分数仍需在 GPU 可用的环境重跑。
