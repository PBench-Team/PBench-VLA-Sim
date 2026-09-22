# 数据采集复现

在已安装 uv、支持 EGL 的 NVIDIA GPU Linux 机器上，从项目根目录复制执行：

```bash
uv sync --locked
RUN_ID="$(date +%Y%m%d%H%M%S)"
MUJOCO_GL=egl uv run --locked python -m tasks.collection collect \
  --output-root "../artifacts/datasets/sim/${RUN_ID}_production" \
  --work-root "../artifacts/tasks/collection/${RUN_ID}_production" \
  --max-workers 10 \
  --expert-hz 50 \
  --dataset-fps 50
```

默认依次采集四个任务，各任务内部并行，自动完成写盘预检、分片采集、合并和数据检查。
`--max-workers 10` 对应 DESK01 最多 9、Microwave 最多 7、Tic-Tac-Toe 最多 4、
Toaster 最多 10 个 worker。所有任务均支持降至 1，Microwave 的预检、采集和最终验证共用该上限。
定版策略无需重新验证，也不依赖历史验证文件。运行前确认 GPU 可用，并保留至少 80 GB 内存余量。

最终数据集位于输出目录下的 `desk01/`、`microwave/`、`tic_tac_toe/`、`toaster/`；
根目录 `collection_summary.json` 中 `automatic_checks_passed=true` 表示全部采集检查通过。
每次运行使用新目录，临时分片和日志保留在工作目录。

只采一个任务时，在命令末尾增加 `--task desk01`（也可选 `microwave`、`tic_tac_toe`、
`toaster`）。指定渲染 GPU 时，在命令前增加 `MUJOCO_EGL_DEVICE_ID=<index>`。
