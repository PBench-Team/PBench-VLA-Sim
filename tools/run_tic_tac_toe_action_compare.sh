#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/work/pengkun/so101-vla-migration/so101-vla-project}"
OUTPUT_BASE="${OUTPUT_BASE:-/archive/public/pengkun/VLA/datasets_so101}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-/work/pengkun/so101-vla-migration/artifacts}"
UV="${UV:-/home/pengkun/.local/bin/uv}"
WORKERS="${WORKERS:-4}"
GPU_25="${GPU_25:-1}"
GPU_50="${GPU_50:-5}"
LAUNCH_LIMIT_GIB="${LAUNCH_LIMIT_GIB:-440}"
MEMORY_LIMIT_GIB="${MEMORY_LIMIT_GIB:-480}"
RESUME_LIMIT_GIB="${RESUME_LIMIT_GIB:-470}"
ALLOW_TOASTER_OVERLAP="${ALLOW_TOASTER_OVERLAP:-0}"
RUN_ROOT="${RUN_ROOT:-$ARTIFACTS_ROOT/tasks/tic_tac_toe/$(date +%Y%m%d%H%M)_cadence_compare}"

memory_used_gib() {
  awk '
    /MemTotal/ { total = $2 }
    /MemAvailable/ { available = $2 }
    END { printf "%.0f", (total - available) / 1048576 }
  ' /proc/meminfo
}

dataset_root() {
  printf '%s/%s/tic_tac_toe' "$OUTPUT_BASE" "$1"
}

internal_collect() {
  local lane="$1"
  local hz="$2"
  local gpu="$3"
  local dataset
  dataset="$(dataset_root "$lane")"

  if [[ -f "$dataset/meta/info.json" ]]; then
    echo "collection already complete: $dataset"
    return 0
  fi
  if [[ -e "$dataset" ]]; then
    echo "partial output exists; skip collection and replay: $dataset" >&2
    return 20
  fi

  cd "$PROJECT_ROOT" || return 1
  exec env \
    MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID="$gpu" \
    PYTHONPATH=. \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    "$UV" run --locked python -m tasks.collection collect \
      --output-root "$OUTPUT_BASE/$lane" \
      --work-root "$RUN_ROOT/$lane" \
      --task tic_tac_toe \
      --max-workers "$WORKERS" \
      --expert-hz "$hz" \
      --dataset-fps "$hz"
}

internal_replay() {
  local lane="$1"
  local gpu="$2"
  local collection_returncode
  local dataset
  local output
  collection_returncode="$RUN_ROOT/${lane}_collect.returncode"
  dataset="$(dataset_root "$lane")"
  output="$dataset/meta/replay_pos_action"

  if [[ ! -f "$collection_returncode" ]] \
    || [[ "$(cat "$collection_returncode")" != "0" ]]; then
    echo "collection failed or was interrupted; skip replay: $lane" >&2
    return 20
  fi
  if [[ -f "$output/summary.json" ]]; then
    echo "replay already complete: $output"
    return 0
  fi
  if [[ ! -f "$dataset/meta/info.json" ]]; then
    echo "complete dataset is missing; skip replay: $dataset" >&2
    return 20
  fi
  if [[ -e "$output" ]]; then
    mv "$output" "${output}.incomplete_$(date +%Y%m%d%H%M%S)"
  fi

  cd "$PROJECT_ROOT" || return 1
  exec env \
    MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID="$gpu" \
    PYTHONPATH=. \
    "$UV" run --locked python tools/replay_dataset_actions.py tic_tac_toe \
      --dataset-root "$dataset" \
      --output-dir "$output" \
      --workers "$WORKERS" \
      --control-key pos_action
}

guard_process_groups() {
  local pid25="$1"
  local pid50="$2"
  local paused=0
  local used

  while kill -0 "$pid25" 2>/dev/null || kill -0 "$pid50" 2>/dev/null; do
    used="$(memory_used_gib)"
    if (( used >= MEMORY_LIMIT_GIB && paused == 0 )); then
      kill -STOP -- "-$pid25" "-$pid50" 2>/dev/null || true
      paused=1
      echo "$(date -Is) paused: memory=${used} GiB"
    elif (( used <= RESUME_LIMIT_GIB && paused == 1 )); then
      kill -CONT -- "-$pid25" "-$pid50" 2>/dev/null || true
      paused=0
      echo "$(date -Is) resumed: memory=${used} GiB"
    fi
    sleep 5
  done
}

run_pair() {
  local phase="$1"
  local pid25
  local pid50
  local rc25
  local rc50

  if [[ "$phase" == "collect" ]]; then
    setsid "$0" __collect sim_25_25 25 "$GPU_25" \
      >"$RUN_ROOT/logs/sim_25_25_collect.log" 2>&1 &
    pid25=$!
    setsid "$0" __collect sim_50_50 50 "$GPU_50" \
      >"$RUN_ROOT/logs/sim_50_50_collect.log" 2>&1 &
    pid50=$!
  else
    setsid "$0" __replay sim_25_25 "$GPU_25" \
      >"$RUN_ROOT/logs/sim_25_25_replay.log" 2>&1 &
    pid25=$!
    setsid "$0" __replay sim_50_50 "$GPU_50" \
      >"$RUN_ROOT/logs/sim_50_50_replay.log" 2>&1 &
    pid50=$!
  fi

  echo "$pid25" >"$RUN_ROOT/sim_25_25_${phase}.pid"
  echo "$pid50" >"$RUN_ROOT/sim_50_50_${phase}.pid"
  guard_process_groups "$pid25" "$pid50"
  wait "$pid25"; rc25=$?
  wait "$pid50"; rc50=$?
  echo "$rc25" >"$RUN_ROOT/sim_25_25_${phase}.returncode"
  echo "$rc50" >"$RUN_ROOT/sim_50_50_${phase}.returncode"
}

show_status() {
  local lane
  local phase
  local pid_file
  local returncode_file
  local pid
  local dataset
  local summary

  echo "run_root=$RUN_ROOT"
  echo "memory_used_gib=$(memory_used_gib)"
  for phase in collect replay; do
    for lane in sim_25_25 sim_50_50; do
      pid_file="$RUN_ROOT/${lane}_${phase}.pid"
      returncode_file="$RUN_ROOT/${lane}_${phase}.returncode"
      if [[ -f "$returncode_file" ]]; then
        echo "$lane $phase exited returncode=$(cat "$returncode_file")"
      elif [[ -f "$pid_file" ]]; then
        pid="$(cat "$pid_file")"
        if ps -p "$pid" >/dev/null 2>&1; then
          echo "$lane $phase running pid=$pid"
        elif [[ -f "$RUN_ROOT/runner.pid" ]] \
          && ps -p "$(cat "$RUN_ROOT/runner.pid")" >/dev/null 2>&1; then
          echo "$lane $phase exited; returncode pending while peer runs"
        else
          echo "$lane $phase interrupted pid=$pid (no returncode)"
        fi
      else
        echo "$lane $phase pending"
      fi
    done
  done
  for lane in sim_25_25 sim_50_50; do
    dataset="$(dataset_root "$lane")"
    summary="$dataset/meta/replay_pos_action/summary.json"
    if [[ -f "$summary" ]]; then
      python3 - "$lane" "$summary" <<'PY'
import json
import sys

lane = sys.argv[1]
payload = json.load(open(sys.argv[2], encoding="utf-8"))
print(
    f"{lane} result={payload['successes']}/{payload['episodes']} "
    f"success_rate={payload['success_rate']:.6%}"
)
PY
    elif [[ -f "$dataset/meta/info.json" ]]; then
      echo "$lane dataset complete; replay result pending"
    else
      echo "$lane dataset absent or incomplete"
    fi
  done
  if [[ -f "$RUN_ROOT/comparison.json" ]]; then
    echo "comparison=$RUN_ROOT/comparison.json"
  fi
}

if [[ "${1:-}" == "__collect" ]]; then
  internal_collect "$2" "$3" "$4"
  exit $?
fi
if [[ "${1:-}" == "__replay" ]]; then
  internal_replay "$2" "$3"
  exit $?
fi
if [[ "${1:-}" == "status" ]]; then
  show_status
  exit 0
fi

if [[ "$ALLOW_TOASTER_OVERLAP" != "1" ]] \
  && pgrep -af 'tasks.collection collect' | grep -q -- '--task toaster'; then
  echo "Toaster collection is still running; retry after it exits" >&2
  exit 2
fi
if [[ "$ALLOW_TOASTER_OVERLAP" != "1" ]] \
  && pgrep -af 'replay_dataset_actions.py toaster' >/dev/null; then
  echo "Toaster Action replay is still running; retry after it exits" >&2
  exit 2
fi
if [[ "$ALLOW_TOASTER_OVERLAP" == "1" ]]; then
  echo "Toaster overlap explicitly enabled"
fi
for lane in sim_25_25 sim_50_50; do
  toaster_summary="$OUTPUT_BASE/$lane/toaster/meta/replay_pos_action/summary.json"
  if [[ ! -f "$toaster_summary" ]]; then
    echo "Toaster result is absent and will remain skipped: $toaster_summary" >&2
  fi
done

used="$(memory_used_gib)"
if (( used > LAUNCH_LIMIT_GIB )); then
  echo "memory is too high to launch: ${used} GiB > ${LAUNCH_LIMIT_GIB} GiB" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/logs"
echo "run root: $RUN_ROOT"
run_pair collect
run_pair replay

python3 - "$OUTPUT_BASE" "$RUN_ROOT" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

output_base = Path(sys.argv[1])
run_root = Path(sys.argv[2])
payload = {
    "schema": "so101_tic_tac_toe_action_cadence_comparison_v1",
    "created_at": datetime.now().astimezone().isoformat(),
    "control_key": "pos_action",
    "lanes": {},
}
for lane in ("sim_25_25", "sim_50_50"):
    summary = output_base / lane / "tic_tac_toe/meta/replay_pos_action/summary.json"
    payload["lanes"][lane] = (
        json.loads(summary.read_text(encoding="utf-8"))
        if summary.is_file()
        else {"status": "skipped"}
    )
(run_root / "comparison.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
