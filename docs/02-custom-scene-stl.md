# 02 · 自定义 STL 资产与 v2 任务场景

拿到一个或一批 STL 后，本文说明如何把它们引入 `tasks/`，完成资产验证、
任务场景和可行性验收。任务目录、生命周期、数据格式及命名约定以
[`tasks/README.md`](../tasks/README.md) 为唯一权威；本文只补充 STL → MuJoCo
的工程方法，不另建一套采集或 eval 流程。

> **适用范围**：所有新任务都进入 v2 `tasks/` 工作区。`data_collection/` 只读参考，不再新增资产、场景或采集入口。

## 1 · 与 v2 任务章程的关系

旧版本文围绕 v1 PickLift 管线编写。下列做法已经由 v2 章程替代：

| 旧做法 | v2 做法 |
| --- | --- |
| 资产放在 `data_collection/custom_assets/` | 放在 `tasks/assets/<object_name>/`，使用 ASCII 名称 |
| 修改 legacy `env.py` 或 `pick_env.py` 接入新物体 | 每个任务在 `tasks/<task_name>/scene.py` 定义唯一场景源 |
| 用 `collect_one_attempt` 的 PickLift 成功率代替任务验收 | S1 无头冒烟后，必须完成 S2 探针 + 多视角视频 + `NOTES.md` |
| 物体 `name` 自动拼成 PickLift 指令 | `scene.py` 的 `TASK["instruction"]` 显式定义英文指令 |
| 沿用 v1 数据单位和采集命令 | v2 全链路弧度直存，使用任务自己的 `expert/collect.py` |
| eval 只看 stdout 或 PickLift 的抬升判据 | `scene.py` 提供任务指标；结果写入 `results.jsonl` 和 `summary.json` |

最短正确路径是：

```text
S0 资产引入        S1 场景设计          S2 可行性验证
raw + decomp   →   scene.py         →   probe + 多视角视频 + NOTES
manifest + README   TASK + make_env      人工验收通过
                                                ↓
                              S3 专家采集 → S4 训练 → S5 eval → S6 归档
```

S2 是专家采集的前置门禁，不能用“模型能编译”或单次脚本成功代替。

## 2 · MuJoCo mesh 规则速查

规则来源：MuJoCo 官方文档的
[`asset/mesh`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh) 和
[`Convex decomposition`](https://mujoco.readthedocs.io/en/stable/computation/index.html#convex-decomposition)。

1. STL 应为**二进制格式**；ASCII STL 先用 trimesh 或 MeshLab 转存。STL 不包含材质和纹理坐标，
   需要贴图时应改用 OBJ 或单独配置 MuJoCo material。
2. `type="mesh"` 的碰撞按凸包处理。托盘内腔、把手下方、抽屉内部等凹区域若参与交互，
   必须拆成多个凸件并挂在同一个逻辑 body 下。
3. 本项目运行态和 v2 数据链路使用米、弧度、千克；任务 MJCF 应显式设置
   `<compiler angle="radian"/>`。毫米 STL 一般配置 `scale="0.001 0.001 0.001"`，并在
   `manifest.json` 明确记录原始单位和换算。
4. 编译器会把 mesh 重定位到质心和惯性主轴，并在 geom 变换中补偿。多个分解件使用同一装配
   变换即可对齐；直接读取 `model.mesh_vert` 时看到的是编译后的局部坐标，不是 STL 原始坐标。
5. 视觉与碰撞应分离：原始高精网格只负责渲染，凸分解件只负责接触。视觉 geom 设置
   `contype="0" conaffinity="0" mass="0"`，避免重复碰撞和重复质量。
6. 一个逻辑部件的总质量应分配到它的碰撞 geom，不能让视觉网格和每个分解件各自贡献一遍总质量。
7. `maxhullvert` 可限制凸包顶点数；`refpos` / `refquat` 可在资产级调整顶点坐标。装配关系复杂时，
   优先把变换记录进 manifest，不要直接改原始 STL 后失去来源可追溯性。
8. SO101 模型的 include 和 `meshdir` 使用相对路径。当前任务场景把临时主 XML 写到机器人 XML
   目录，并对自定义 mesh 使用绝对路径；新场景应沿用这一经过验证的解析方式。

## 3 · S0：资产引入

### 3.1 目录与职责

每个可复用资产使用如下结构：

```text
tasks/assets/<object_name>/
  raw/                 # 原始二进制 STL
  decomp/              # CoACD 或手工生成的凸碰撞件
  manifest.json        # 单位、装配、质量、关节、接触和碰撞过滤
  README.md            # 分解依据、物理边界与验证结论
  model.py             # 可选；多个任务共用复杂装配时使用
```

`model.py` 不是每个资产都必须有。简单资产可由任务 `scene.py` 直接装配；像灶台这样被多个任务
共用的关节化装配，才适合放一个资产级模型工厂。现有实现可参考
[`assets/stove/model.py`](../tasks/assets/stove/model.py)。

### 3.2 预检单位、尺寸和格式

在 `so101-nexus-mujoco` 目录执行以下一次性探针，路径替换成实际文件：

```python
# uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python check_stl.py path/to/part.stl
from pathlib import Path
import sys

import mujoco
import numpy as np

path = Path(sys.argv[1]).resolve()
with path.open("rb") as f:
    header = f.read(5).lower()
assert header != b"solid", "疑似 ASCII STL，请先转为二进制 STL"

xml = f'''<mujoco>
  <asset><mesh name="part" file="{path}" scale="0.001 0.001 0.001"/></asset>
  <worldbody><body><freejoint/><geom type="mesh" mesh="part" mass="0.02"/></body></worldbody>
</mujoco>'''
model = mujoco.MjModel.from_xml_string(xml)
count = model.mesh_vertnum[0]
extent = np.ptp(model.mesh_vert[:count], axis=0)
print("编译后包围盒 (m):", np.round(extent, 4))
```

`solid` 头只是一项快速排查，最终仍以 MuJoCo 实际编译为准。预检结论至少记录：

- 原始单位、三轴包围盒、三角面数和 SHA-256；
- 视觉部件与逻辑部件的对应关系；
- 质量来源或合理化依据；
- 是否存在必须保留的凹区域；
- 装配平移、旋转、关节轴和零位。

### 3.3 判断是否需要凸分解

关键问题不是“外形是否凹”，而是**交互是否发生在凹区域**：

- 抓取和接触只发生在凸包外表面：可以先使用单凸包验证。
- 手指要进入把手下方、物体要进入容器或抽屉、部件要在凹槽内运动：必须凸分解。
- 底板、侧壁、导轨等规则形状：手工拆成少量 box 或凸 STL，通常比大量 CoACD 小件更稳定。

CoACD 是一次性资产预处理，不进入运行时依赖。示例：

```bash
cd so101-nexus-mujoco
uv run --project "$SO101_NEXUS_ROOT" --with coacd --with trimesh --package so101-nexus-mujoco python - <<'PY'
from pathlib import Path

import coacd
import trimesh

root = Path("tasks/assets/tray")
mesh = trimesh.load(root / "raw/tray.stl")
parts = coacd.run_coacd(
    coacd.Mesh(mesh.vertices, mesh.faces),
    threshold=0.05,
)
out = root / "decomp"
out.mkdir(parents=True, exist_ok=True)
for index, (vertices, faces) in enumerate(parts):
    trimesh.Trimesh(vertices, faces).export(out / f"c{index}.stl")
print("凸分解件数:", len(parts))
PY
```

分解完成不等于可用。需要在 MuJoCo 中检查：分解件是否对齐、是否封死目标空腔、静置是否抖动、
部件之间是否有初始穿透，以及碰撞件数量是否合理。

### 3.4 manifest 和资产 README

仓内暂未把 manifest 固化为通用解析器，因此当前 JSON 是**资产事实记录**，不是可以随意假设的
统一运行时 API。字段命名应与现有资产保持一致，并至少覆盖：

- `source.stored_unit` 与 `source.mesh_scale_to_meters`；
- 每个 part 的 `raw`、`sha256`、包围盒、质量、装配变换和 `convex_directory`；
- 整体世界位姿、接触参数、关节定义和必要的 body 接触排除；
- 为简化仿真而做的物理近似。

资产 README 必须用中文记录 S0 验证命令、量化结果和不能宣称的物理保真度。可参考
[`fridge/README.md`](../tasks/assets/fridge/README.md) 与
[`stove/README.md`](../tasks/assets/stove/README.md)。

### 3.5 S0 门禁

进入场景设计前至少验证：

- 所有 mesh 能由目标 MuJoCo 环境编译；
- 原始视觉网格和凸碰撞件装配对齐；
- 静态件无异常接触，动态件静置漂移在任务允许范围内；
- 自由物体没有掉桌、爆飞或初始穿透；
- 关节零位、轴向和 range 与设计语义一致；
- `manifest.json` 与中文 README 已记录上述结论。

## 4 · S1：任务场景设计

### 4.1 `scene.py` 是唯一场景源

从 `tasks/_template/` 新开 `tasks/<task_name>/`，在 `scene.py` 至少提供：

```python
TASK = {
    "name": "place_cube_in_tray",
    "instruction": "Place the red cube in the tray.",
    "success_criteria": {
        "cube_inside_tray": True,
        "cube_resting": True,
    },
}

def task_info(model, data) -> dict:
    """返回公开任务指标，并包含权威的 success 布尔值。"""
    ...

def make_env(...):
    """采集、可行性探针和闭环 eval 共用的唯一环境工厂。"""
    ...
```

采集和 eval 必须 import 同一个 `make_env()`，instruction 也只从 `TASK` 读取。不要在 CLI
重复手写 instruction，不要为 eval 再复制一份场景，不要修改 legacy `pick_env.py` 接入新任务。

`tasks/README.md` 中的 `common/scene_base.py` 和 `common/stl_kit.py` 属于 M1 迁移目标，当前仓内
尚未实现。现阶段应沿用已有 v2 场景的最小接口；公共层落地后再统一迁移，不能提前引用不存在的模块。

### 4.2 三类物理角色

| 角色 | MuJoCo 表达 | 典型对象 |
| --- | --- | --- |
| 静态部件 | body 无 joint | 底座、围栏、固定面板 |
| 自由物体 | body 下使用 `freejoint` | 方块、锅、锅盖 |
| 关节化部件 | body 下使用 `hinge` 或 `slide` | 冰箱门、抽屉、旋钮 |

三类部件都应遵守“整体视觉 mesh + 多凸碰撞 geom”的分离方式。关节化资产还要明确：

- joint 轴、零位、range、damping 与 frictionloss；
- 视觉/碰撞 mesh 相对关节原点的变换；
- 哪些装配重叠需要 `<exclude>`，以及排除后牺牲了什么物理真实性；
- 任务操作所需的力是否在 SO101 执行器能力范围内。

### 4.3 场景约束与成功判据

- spawn 必须由任务场景负责。静态件或关节件进入原采样区域后，要显式避让，不能假设旧
  PickLift 的极坐标采样器知道新障碍物。
- 质量、摩擦、阻尼和接触软硬度需要通过静置与动作探针实测，不应把旧任务参数当成通用常数。
- visual geom 应显式设置 `rgba` 或 material。STL 本身没有颜色，语言指令中的颜色必须与像素一致。
- 成功判据应从可观测物理量计算，例如关节角、位移、物体 AABB、接触、稳定速度和撤臂后保持；
  不能只判断脚本执行到了最后一阶段。
- 任务涉及多个子目标时，`task_info()` 应分别返回子指标，便于 `results.jsonl` 记录失败发生在哪一步。
- 固定第三方相机和腕部相机的最终位姿要在 S2 `NOTES.md` 固化，采集与 eval 保持一致。

### 4.4 S1 门禁

无头冒烟至少检查：模型编译、reset、非空渲染、初始穿透、动态部件静置、关节极限、
`TASK` 指令和 `task_info()`。通过 S1 只表示“场景成立”，不表示目标动作已经可行。

## 5 · S2：可行性验证

在任务目录创建：

```text
tasks/<task_name>/feasibility/
  probe_*.py
  videos/
  NOTES.md
```

探针必须 import 任务 `scene.py` 的 `make_env()`，只能设计动作目标和轨迹，不能另建或偷偷修改
场景。复杂任务建议将每个物理风险拆开验证，再录完整动作链：

1. 到达：TCP 能否在关节范围内接近目标，腕部相机是否仍可见；
2. 接触：手指是否被错误凸包挡住，接触力是否稳定；
3. 操作：抓、推、拉或旋转是否达到成功阈值；
4. 释放与撤臂：目标状态是否保持，物体是否回弹、滑落或被夹爪带走；
5. 扰动：多个初始条件和参数边界下是否仍有可行解。

验收视频必须覆盖足以判断空间关系和接触结果的多个固定视角。`NOTES.md` 用中文记录最终可行
轨迹、参数边界、失败原因、相机位姿和不能越过的物理限制；这些内容是 S3 专家设计的直接输入。

## 6 · 抓取与交互设计检查

旧 PickLift 专家把目标固定在 mesh AABB 中心，这不是 v2 所有任务的硬约束。v2 专家可以根据
部件几何定义把手、边缘或表面目标，但每个目标都要在 S2 证明。设计时仍应检查：

1. **可入爪宽度**：在实际抓取截面上留出手指碰撞厚度和姿态误差，不只看整体包围盒。
2. **凹区域真实性**：把手下方、容器内部和抽屉内部不能被单 mesh 凸包封死。
3. **静置姿态**：自由物体的初始四元数、重心和支撑面应显式设计，不依赖旧
   `get_mujoco_ycb_rest_pose` 的“最薄轴朝上”规则。
4. **质量与驱动力**：10–50 g 只适合部分小物体，不是通用范围；大型门、抽屉和旋钮应通过
   阻尼、摩擦及执行器力探针共同确定可操作参数。
5. **碰撞成本**：凸件越多不一定越好。保留任务需要的空腔和接触面，同时合并不影响交互的小件。
6. **相机可见性**：夹爪接近后仍要能看到目标和关键状态，避免装置或机械臂遮挡固定第三方视角。
7. **附带影响**：旋钮、锅盖等任务要限制周边物体漂移；成功不能以破坏场景为代价。

## 7 · S3–S6 衔接要求

S2 人工验收通过后，才进入后续阶段：

- S3：实现 `expert/expert.py` 与 `expert/collect.py`；每次 attempt 无论成败都写
  `meta/trials.jsonl`，数据集使用 LeRobot v2.0 + EEF 扩展，关节量全程弧度直存。
- S4：每个新任务使用新数据集和新 run_id；开训前按实时 GPU 空闲情况决定路线与服务器。
- S5：held-out 和 train-seen 都要跑；每 episode 写 `results.jsonl`，汇总写 `summary.json`，
  成功与失败视频分开保存。
- S6：更新任务卡与 `tasks/README.md` 看板，索引结论性小文件并记录 postmortem。

弧度数据集与 v1 dataset-units 数据集/ckpt 不兼容，不能复用旧 unnorm key 或在旧 run 上续训。

## 8 · 常见坑速查

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `Error opening file` | 机器人 include 的相对 `meshdir` 解析错 | 临时主 XML 写入机器人 XML 目录；自定义 mesh 使用绝对路径 |
| 物体大 1000 倍或不可见 | 毫米 STL 未换算 | manifest 记录单位，mesh 使用 `scale=0.001`，再跑包围盒探针 |
| STL 加载报格式错误 | ASCII STL | 用 trimesh/MeshLab 转为二进制并重新编译验证 |
| 方块进不了容器、手指进不了把手 | 单 mesh 碰撞凸包封死凹区 | 使用手工凸件或 CoACD，并用下落/接近探针验证空腔 |
| 动态部件抖动或爆飞 | 初始穿透、质量重复、接触过硬 | 检查视觉 geom 是否无质量、分配总质量、修正装配和接触参数 |
| 部件能动但方向相反 | joint 轴、零位或装配变换错误 | 在 S0 单独驱动 joint，记录正方向和 range |
| 物体出生在装置内部 | spawn 未感知新障碍 | 在任务 `scene.py` 增加避让或限定采样区域 |
| 画面颜色与指令不一致 | STL 无材质，visual geom 未设颜色 | 显式配置 `rgba` / material，并从 `TASK` 固化 instruction |
| 采集和 eval 场景不同 | 两边复制了 XML、参数或 instruction | 两者只 import 任务 `scene.py` 的 `make_env()` 与 `TASK` |
| 脚本成功但任务不算成功 | 成功判据只看流程阶段 | 用关节、AABB、稳定性和撤臂后状态计算 `task_info()` |

## 9 · 仓内参考与历史实测

现存的资产层参考：

- 冰箱关节化装配：[`assets/fridge/model.py`](../tasks/assets/fridge/model.py)；
- 灶台共用资产模型：[`assets/stove/model.py`](../tasks/assets/stove/model.py)。

原有冰箱和灶台任务的场景与可行性探针已从仓库移除；下列历史结果只作为 STL 建模经验，不能作为
新任务的 S2 验收。

2026-07 的 v1 方法探针曾验证：六棱柱和 T 形块在 PickLift 中与原生 cube 表现持平；12 mm
方块无法落入单 mesh 凸包托盘，却能落入“底板 + 四壁”凸件托盘；CoACD 能把 90 mm 托盘
拆成 10 个凸件。这些结果继续支持“视觉/碰撞分离”和“凹区必须凸分解”的方法论，但不再作为
新任务的 S2 验收，也不能据此跳过 v2 生命周期门禁。
