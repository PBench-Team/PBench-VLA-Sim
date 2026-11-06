# Microwave 状态

## 当前（2026-11-06）

- 脚本专家、S2/S3 验证与专家采集入口已删除；仿真数据改由真机 `microwave_v21` 的 real2sim 渐进式回放生成。
- 回放口径：v8 机器人（`so101-contact-v8-series-compliance`）：肘关节 `sts3215_elbow` 标定（kp 14），
  lift、elbow、wrist 之后加串联连杆柔度，参数与依据见
  [机器人资产说明](../assets/robotstudio_so101/PROVENANCE.md)。真机 `pos_action` 经
  `tasks/common/real_joints.py` 换算（零偏加下垂补偿）并晚 2 拍，微波炉根位置 `(0.05643, 0.436)`（2026-11-05 随串联柔度由 0.441 重定）。
- 当前原样回放 A 为 248/324（刚性臂 225），A + B1 + B2 为 287/324，见
  [基线记录](../../../artifacts/tasks/microwave/real2sim/01_baseline/README.md)。分项结果与待办见
  [回放进度](../../../artifacts/tasks/microwave/real2sim/STATUS.md)；刚性臂与 kp 19 的结果归档于同目录的
  `archive_v1_kp14_rigid/`、`archive_v1_kp19/`。
- 肩、肘、腕联合辨识见 [诊断报告](../../../artifacts/tasks/microwave/202611041435_joint_identification/README.md)：
  联合候选未优于仅修肘的完整任务结果，尚未采用。
- 人工复核、定版与三视角抽样验收尚未完成；回放到 LeRobot 数据集的导出在定版阶段（real2sim 阶段 6）
  提升进生产，此前不产出新数据集。
