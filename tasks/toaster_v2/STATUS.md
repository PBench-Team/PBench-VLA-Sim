# Toaster v2 状态

## 当前（2026-11-05）

- 旧数据线（母轨迹锚点重定向、子轨迹拼接/扰动、候选库、分档采集）已删除，连同 430 个旧 clip、
  导出器与冻结候选库。仿真数据改由真机 `toaster_v21` 的 real2sim 渐进式回放生成。
- 回放口径：v1 机器人，肘关节已采用 `sts3215_elbow` 标定（kp 14），参数与依据见
  [机器人资产说明](../assets/robotstudio_so101/PROVENANCE.md)。真机 `pos_action` 经
  `tasks/common/real_joints.py` 换算并晚 2 拍。
- 当前原样回放 A 为 242/430，五个生产布局已完成复核，见
  [基线记录](../../../artifacts/tasks/toaster_v2/real2sim/01_baseline/README.md)。
  A、B1、B2 均已按当前参数重跑，分项结果与待办见
  [回放进度](../../../artifacts/tasks/toaster_v2/real2sim/STATUS.md)；kp 19 的结果归档于同目录的 `archive_v1_kp19/`。
- 肩、肘、腕联合模型的跨任务验证见 [诊断报告](../../../artifacts/tasks/microwave/202611041435_joint_identification/README.md)：
  联合候选未优于仅修肘的完整任务结果，尚未采用。
- 定版与三视角抽样验收尚未完成；回放到 LeRobot 数据集的导出在定版阶段提升进生产，此前不产出新数据集。

## 仍然有效的结论

- **初始摆放**（2026-09-19）：见 README「初始摆放」。31 个格子加 4 个分裂格的第二种摆法共 35 种初始状态，
  全部通过静置门禁（2 mm / 2°）。
- **真机数据本身的限制**：L0 task6 的上滑滑杆是侧向楔着蹭上去的，真机 layout0 没有独立的上滑；
  layout2 只有 task5、task6 两格。

## 历史数据

`artifacts/datasets/sim/toaster_v2/202609191810_placement_fixed_tiered/`（25 Hz）是旧舵机下拼接线的产物，只读保留。
