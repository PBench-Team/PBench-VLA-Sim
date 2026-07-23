# 任务卡：desk01（桌面统一分拣）

> DESK01 把原来按子任务拆分的桌面任务（`desk_sort_same_color` / `desk_sort_diff_color` /
> `desk_place_all`）统一为一个任务：桌面只做一件事——把物块抓进指定盒子或留在桌面。

## 概要

| 项 | 内容 |
| --- | --- |
| 一句话目标 | SO101 按显式指令把桌面物块放进点名的『尺寸+颜色』盒子，或留在桌面 |
| 语言指令 | 由 `scene.py::build_instruction` 从 `targets` 生成，一律显式点名目标盒 |
| 成功判据 | `scene.py::evaluate`：每个放置块在其目标盒内、留桌块不在任何盒里（通用，无子任务专属逻辑） |
| 所用资产 | [`assets/desk/`](../assets/desk/)（大/中/小盒 × 红/黄/蓝；立方/长方/L 块 × 红/黄/蓝） |
| 当前阶段 | S1（场景设计 + scene.py 桥；待 S2 可行性验证） |

> 术语区分：**任务标签用 `T1–T5`**（子任务），**阶段用 `S0–S6`**（生命周期），两者不要混淆。

## 设计原则（做减法）

1. **场景由桌面资产区分**：资产集合（哪些盒 + 哪些块）相同即同一场景。用尽量少的资产
   布局，每个布局承载尽量多的子任务。
2. **一个简单的形式化数据**：`scenes/scenes.json`（单个 JSON）。资产用**规范 id** 字符串数组
   （盒 = `size_color`、块 = `shape_color`，全局唯一）；任务只存 `targets`（块 id → 盒 id 或
   `null` 留桌）。**子任务与坐标都不入库**：子任务由 `classify_targets` 现算，位置由布局函数算。
3. **子任务 = 同一资产上的不同 targets**，不改变物理布局。因此一条场景可承载多个子任务，
   从根上消除场景重复。指令全子任务共用同一显式模板。

## 五个子任务（T 前缀，避免与阶段 S 撞）

| id | 名称 | 判别语义 |
| --- | --- | --- |
| T1 | 夹取所有物块 | 全部放入，无留桌 |
| T2 | 颜色对应放入 | 每个放置块与盒同色 |
| T3 | 颜色不对应放入 | 每个放置块与盒异色（无异色盒的块留桌） |
| T4 | 按形状放入 | 同形状进同盒，≥2 形状分到≥2 盒 |
| T5 | 按形状+颜色放入 | 形状与颜色两轴都需参与判别 |

## 覆盖（当前 3 个场景）

`scenes.json` 里手写的任务是每个场景的一个子集；用 `--enumerate` 可看到该资产布局能承载的
**全部**合法任务。例如场景 A 的资产实际能覆盖 T1–T5 全部。

| 场景 | 资产 | 手写任务命中 |
| --- | --- | --- |
| A | 大红盒 + 小蓝盒；红/蓝立方 + 红长方 | T1 / T2 / T3 / T5 |
| B | 大红盒 + 小黄盒；红/蓝立方 + 黄 L 块 | T1 / T4 |
| C | 大蓝盒；黄立方 + 蓝 L 块 | T3（含留桌） |

## 文件

- `scenes/scenes.json` — 场景目录（资产规范 id + 任务 targets），单个 JSON。
- `scene.py` — 加载/保存、指令生成、子任务分类（`classify_targets`）、一键枚举
  （`enumerate_tasks`）、结构校验（纯 Python）；确定性布局 + `make_env` + 通用 `evaluate`
  （惰性 import MuJoCo/资产，需 so101_nexus 仿真环境）。
- `web/server.py` — 场景编辑前端的本地服务器（纯标准库）：静态托管 `web/` + JSON API
  （`/api/scenes` 读写、`/api/classify` 现算子任务与指令）；判别/校验全部复用 `scene.py`。
- `web/index.html` — 单文件前端（原生 JS + Three.js CDN）：场景翻页、资产勾选、3D 预览、
  任务卡片编辑、一键枚举当前资产下全部合法任务、统计面板、树形勾选 + 子任务过滤导出
  （`tasks.jsonl` + 逐行对应的 `scenes.jsonl`）；手动保存/恢复，保存前 server 端
  `validate_scene` 兜底校验。

## 用法

```bash
# 纯 Python（本地即可）：列出每个 (场景 × 任务) 的指令并跑结构校验
python tasks/desk01/scene.py

# 一键枚举某场景资产下所有合法任务组合（默认只列命中子任务的；--all 含未归类）
python tasks/desk01/scene.py --enumerate A
python tasks/desk01/scene.py --enumerate A --all

# 建 env / 判成功需仿真环境
uv run --project "$SO101_NEXUS_ROOT" --package so101-nexus-mujoco python -c \
  "from tasks.desk01.scene import get_scene, make_env; make_env(get_scene('A'))"

# Web 场景编辑器（本地，零依赖）：翻页浏览/勾选资产/3D 预览/编辑任务/统计，手动保存写回 JSON
python tasks/desk01/web/server.py --port 8000   # 浏览器打开 http://127.0.0.1:8000/
```

## 阶段记录

### S1 场景设计
- [x] `scenes/scenes.json`：3 个场景覆盖 T1–T5
- [x] `scene.py`：加载/保存 + 指令模板 + 子任务分类 + 一键枚举 + 通用成功判据 + 确定性布局
- [ ] 无头渲染冒烟、spawn 无穿模（需仿真环境）

### S2 可行性验证
- [ ] 探针脚本 + 多视角验收视频
- [ ] 盒容量（中/大）与出生槽位的真值确认（当前为假设值）

## 待确认

- 子任务是 T1–T5 五个（之前提到「6 个」是否笔误，或含一个基线「显式放置」）。
- 盒摆放白名单是否收敛到「大 / 中中 / 中小小 / 大小」（禁大中，小盒≤2 块）。
- 是否需要按规则枚举出更完整的少量场景集（当前 A/B/C 为最小覆盖示例）。
