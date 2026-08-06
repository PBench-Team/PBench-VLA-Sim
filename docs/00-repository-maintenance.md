# 三仓维护约定

## 仓库边界

- `so101-vla-project`：任务、资产、专家采集、固定 benchmark、多 Provider 闭环评测与实验结论。
- `so101-nexus-mujoco`：SO101 通用接口、MuJoCo 后端与框架测试。
- `starVLA`：模型、dataloader、trainer、policy server 与训练配方。

数据集、模型权重、checkpoint、视频、日志、导出包和历史数据统一放在三个仓库之外的
`artifacts/`。跨仓只通过公开 Python API、环境变量、命令行参数和版本化协议连接，
不复制源码，不使用 Git submodule。

## 版本对应

`stack.lock.yaml` 记录经过联调的 Nexus 与 StarVLA 完整 commit SHA、仿真协议和 benchmark 文件
SHA-256；项目版本由项目仓当前 HEAD 表示。正式训练与评测同时记录锁定版本、Provider 握手、
dataset revision、run_id 和实际配置文件。

升级框架时先在独立分支更新锁定 SHA，运行任务场景、单样本 loader、Provider Worker 握手和
短闭环评测，通过后再合入 `main`。历史 websocket 评测入口继续保留，但新评测默认使用本仓的
Unix-socket Provider 协议。

## GitHub

三个仓库都保护 `main`，通过短生命周期分支和 PR 合入；至少一个审批且 CI 必须通过。跨仓
变更分别开 PR 并互相链接。旧合并仓仅保留历史，迁移完成后归档为只读。
