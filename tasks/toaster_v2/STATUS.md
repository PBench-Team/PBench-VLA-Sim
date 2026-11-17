# Toaster v2 状态

## 当前（2026-11-06）

- 旧数据线（母轨迹锚点重定向、子轨迹拼接/扰动、候选库、分档采集）已删除，连同 430 个旧 clip、
  导出器与冻结候选库。仿真数据改由真机 `toaster_v21` 的 real2sim 渐进式回放生成。
- 回放口径：v8 机器人（`so101-contact-v8-series-compliance`）：肘关节 `sts3215_elbow` 标定（kp 14），
  lift、elbow、wrist 之后加串联连杆柔度，参数与依据见
  [机器人资产说明](../assets/robotstudio_so101/PROVENANCE.md)。真机 `pos_action` 经
  `tasks/common/real_joints.py` 换算（零偏加下垂补偿）并晚 2 拍；面包机 L0–L2 随串联柔度重定，见 README。
- 当前原样回放 A 为 271/430（刚性臂 242），A + B1 + B2 为 338/430，见
  [基线记录](../../../artifacts/tasks/toaster_v2/real2sim/01_baseline/README.md)。分项结果与待办见
  [回放进度](../../../artifacts/tasks/toaster_v2/real2sim/STATUS.md)；刚性臂与 kp 19 的结果归档于同目录的
  `archive_v1_kp14_rigid/`、`archive_v1_kp19/`。
- 肩、肘、腕联合模型的跨任务验证见 [诊断报告](../../../artifacts/tasks/microwave/202611041435_joint_identification/README.md)：
  联合候选未优于仅修肘的完整任务结果，尚未采用。
- **2026-11-17 定版并导出训练数据集**：全部 430 条 episode，覆盖率 100 %。
  - 等级：A / B1 / B2 / B3；B3 是阶段 5b 的 agent 修复，用户审查后入库。
  - 冻结驱动包：`artifacts/tasks/toaster_v2/real2sim/06_freeze/`。
  - 生产回放：`real2sim.py`，与阶段回放逐位一致，成功判据用生产 `success.py`。
  - 导出器：`tasks/common/real2sim_export.py`。入口：`python -m tasks.toaster_v2.real2sim --drives ... --out ...`。
  - 数据集：`artifacts/datasets/sim/toaster_v2/202611170630_real2sim_v8/`。
    - LeRobot v2.1，三相机，30 Hz，schema 与 desk01 生产数据集相同；
    - episode 序号即真机 episode 序号；
    - 逐帧 trace 的 `real_frame` 可与真机视频对齐。
  - 三视角抽样验收：用复查库 `artifacts/datasets/sim/real2sim_review/` 代替。

## 仍然有效的结论

- **初始摆放**（2026-09-19）：见 README「初始摆放」。31 个格子加 4 个分裂格的第二种摆法共 35 种初始状态，
  全部通过静置门禁（2 mm / 2°）。
- **真机数据本身的限制**：L0 task6 的上滑滑杆是侧向楔着蹭上去的，真机 layout0 没有独立的上滑；
  layout2 只有 task5、task6 两格。

## 历史数据

`artifacts/datasets/sim/toaster_v2/202609191810_placement_fixed_tiered/`（25 Hz）是旧舵机下拼接线的产物，只读保留。
