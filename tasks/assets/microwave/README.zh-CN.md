# Microwave 资产

[English](README.md) | [中文](README.zh-CN.md)

本目录收编 2026-08-23 导出的 `microwave.step`、9 个零件 STL 和
`tiramisu.stl`。STEP 为 AP242 Edition 2、米制，SHA-256 及每个运行时网格的包围盒、
体积和三角形数固定在 `manifest.json`。

## 导入与坐标

9 个零件 STL 是零件坐标，不是最终总装坐标。导入时读取 STEP 的 occurrence
transform，把所有零件变换到 STEP 根总装系后再写入 `raw/`。这一步对旋钮尤其重要：
原始旋钮需要一个 45° 旋转和装配平移，才能得到 STEP 中长端位于右上方的外观。
运行时颜色统一使用用户提供的 PLA 基础色表，不再使用 STEP 的近似 RGB：箱体、侧板和箱顶
为拓竹绿 `#00AE42`，抽屉为橙色 `#FF6A13`，门为红色 `#C12E1F`，旋钮和提拉米苏为
黄色 `#F4EE2A`，限位块为青色 `#0086D6`，背板和旋钮底板为黑色 `#000000`。
提拉米苏 STL 平移到自身 AABB 中心，运行时使用米制网格。

- 总装前方为 `-Y`，上方为 `+Z`。
- 总装局部包围盒约为 `202.0 × 192.0 × 130.0 mm`。
- 世界根位置固定为 `(0.05643297, 0.436, 0.07752311) m`，位于桌面右后方；背板
  最外表面到桌面后边缘的净距为 `11 mm`，最低点落在桌面 `z=0`，旋钮转轴中心的
  世界 `x=0`。该位置是原布局（旋钮 `x=0`、根 `y=0.426`）平移 `(0, +10) mm`：
  2026-11-03 按真实舵机模型和关节零点、以真机 `pos_action` 回放 `microwave_v21`，
  `(0, +15) mm` 通过最多（`artifacts/tasks/microwave/202611031703_kinematic_v1`）；
  2026-11-05 加入串联柔度后再重定 `(0, -5) mm`
  （`artifacts/tasks/toaster_v2/202611051400_series_compliance`）。
- 抽屉沿 `-Y` 拉出，行程 `0–110 mm`。
- 门绕右前侧 `+Z` 轴旋转，范围 `0–150°`。
- 旋钮绕 `+Y` 轴旋转。STEP 外观是右端点 `q=0°`，左端点为 `q=-90°`，中间
  `q=-45°` 时长端竖直；因此长端与 `+Z` 的夹角始终为 `0–45°`，左右严格对称。

## 提拉米苏

提拉米苏视觉网格尺寸约 `35.3 × 35.3 × 22.7 mm`。物理碰撞使用同尺寸 box，质量
`15 g`，初始中心固定在 `(-0.120, 0.220, 0.011851) m`，位于微波炉前左侧的桌面，
不会与开门或拉抽屉路径重叠。

## 碰撞资产

`body/back/top/left/knob_bg/limit_block/drawer/door/lever_knob` 使用 CoACD 1.0.11
离线生成共 533 个凸包，视觉几何不参与碰撞。保护采样覆盖主腔、抽屉内腔和门窗，
当前误占/漏占均为 0。重现命令：

```bash
uv run --extra collision-assets python tools/generate_convex_collision.py \
  tasks/assets/microwave/collision_spec.json --force
```
