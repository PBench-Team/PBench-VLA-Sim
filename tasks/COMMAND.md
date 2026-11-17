# 数据采集复现

在已安装 uv、支持 EGL 的 NVIDIA GPU Linux 机器上，从项目根目录复制执行：

```bash
uv sync --locked
RUN_ID="$(date +%Y%m%d%H%M%S)"
MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root "../artifacts/datasets/sim/${RUN_ID}_production" \
  --work-root "../artifacts/tasks/collection/${RUN_ID}_production" \
  --max-workers 10
```

默认依次采集 DESK01 和 Tic-Tac-Toe 两个专家任务，各任务内部并行，自动完成写盘预检、分片采集、
合并和数据检查。`--max-workers 10` 对应 DESK01 最多 9、Tic-Tac-Toe 最多 4 个 worker，均支持降至 1。
Microwave 和 Toaster 不走本入口：数据由真机回放（real2sim）生成，见 `artifacts/tasks/<task>/real2sim/`。
定版策略无需重新验证，也不依赖历史验证文件。运行前确认 GPU 可用，并保留至少 80 GB 内存余量。

最终数据集位于输出目录下的 `desk01/`、`tic_tac_toe/`；
根目录 `collection_summary.json` 中 `automatic_checks_passed=true` 表示全部采集检查通过。
每次运行使用新目录，临时分片和日志保留在工作目录。

验收后定版的数据集移入 `artifacts/datasets/train/<dataset_name>/`；当前四个训练数据集
及来源见 [训练数据目录](../../artifacts/datasets/train/README.md)。

只采一个任务时，在命令末尾增加 `--task desk01`（或 `tic_tac_toe`）。指定渲染 GPU 时，在命令前增加 `MUJOCO_EGL_DEVICE_ID=<index>`。
