#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/work/pengkun/so101-vla-migration/so101-vla-project}"
DATASET_ROOT="${DATASET_ROOT:-/archive/public/pengkun/VLA/datasets_so101/sim_50_50}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-/work/pengkun/so101-vla-migration/artifacts}"
UV="${UV:-/home/pengkun/.local/bin/uv}"
WORKERS="${WORKERS:-4}"
MEMORY_LIMIT_GIB="${MEMORY_LIMIT_GIB:-480}"
RESUME_LIMIT_GIB="${RESUME_LIMIT_GIB:-470}"
RUN_ROOT="${RUN_ROOT:-$ARTIFACTS_ROOT/tasks/collection/$(date +%Y%m%d%H%M)_50_50_state_replay}"

memory_used_gib() {
  awk '
    /MemTotal/ { total = $2 }
    /MemAvailable/ { available = $2 }
    END { printf "%.0f", (total - available) / 1048576 }
  ' /proc/meminfo
}

internal_replay() {
  local dataset="$1"
  local root="$DATASET_ROOT/$dataset"
  local output="$root/meta/replay_pos_state"

  if [[ -f "$output/summary.json" ]]; then
    echo "State replay already complete: $output"
    return 0
  fi
  if [[ ! -f "$root/meta/info.json" ]]; then
    echo "complete dataset is missing: $root" >&2
    return 20
  fi
  if [[ -e "$output" ]]; then
    mv "$output" "${output}.incomplete_$(date +%Y%m%d%H%M%S)"
  fi

  cd "$PROJECT_ROOT" || return 1
  exec env MUJOCO_GL=egl PYTHONPATH=. "$UV" run --locked \
    python tools/replay_dataset_actions.py "$dataset" \
      --dataset-root "$root" \
      --output-dir "$output" \
      --workers "$WORKERS" \
      --control-key observation.pos_state
}

guard_process_groups() {
  local first_pid="$1"
  local second_pid="$2"
  local paused=0
  local used

  while kill -0 "$first_pid" 2>/dev/null || kill -0 "$second_pid" 2>/dev/null; do
    used="$(memory_used_gib)"
    if (( used >= MEMORY_LIMIT_GIB && paused == 0 )); then
      kill -STOP -- "-$first_pid" "-$second_pid" 2>/dev/null || true
      paused=1
      echo "$(date -Is) paused: memory=${used} GiB"
    elif (( used <= RESUME_LIMIT_GIB && paused == 1 )); then
      kill -CONT -- "-$first_pid" "-$second_pid" 2>/dev/null || true
      paused=0
      echo "$(date -Is) resumed: memory=${used} GiB"
    fi
    sleep 5
  done
}

run_pair() {
  local first="$1"
  local second="$2"
  local first_pid
  local second_pid
  local first_rc
  local second_rc

  setsid "$0" __replay "$first" >"$RUN_ROOT/logs/$first.log" 2>&1 &
  first_pid=$!
  setsid "$0" __replay "$second" >"$RUN_ROOT/logs/$second.log" 2>&1 &
  second_pid=$!
  echo "$first_pid" >"$RUN_ROOT/$first.pid"
  echo "$second_pid" >"$RUN_ROOT/$second.pid"

  guard_process_groups "$first_pid" "$second_pid"
  wait "$first_pid"; first_rc=$?
  wait "$second_pid"; second_rc=$?
  echo "$first_rc" >"$RUN_ROOT/$first.returncode"
  echo "$second_rc" >"$RUN_ROOT/$second.returncode"
}

status() {
  local dataset
  cd "$PROJECT_ROOT" || return 1
  echo "RUN_ROOT=$RUN_ROOT"
  echo "memory=$(memory_used_gib) GiB"
  for dataset in desk01 microwave tic_tac_toe toaster; do
    printf '%s: ' "$dataset"
    if [[ -f "$DATASET_ROOT/$dataset/meta/replay_pos_state/summary.json" ]]; then
      "$UV" run --locked python -c \
        'import json,sys; x=json.load(open(sys.argv[1])); print("complete {}/{}={:.2%}".format(x["successes"], x["episodes"], x["success_rate"]))' \
        "$DATASET_ROOT/$dataset/meta/replay_pos_state/summary.json"
    elif [[ -f "$RUN_ROOT/$dataset.returncode" ]]; then
      echo "exited returncode=$(cat "$RUN_ROOT/$dataset.returncode")"
    elif [[ -f "$RUN_ROOT/$dataset.pid" ]] \
      && kill -0 "$(cat "$RUN_ROOT/$dataset.pid")" 2>/dev/null; then
      echo "running pid=$(cat "$RUN_ROOT/$dataset.pid")"
    else
      echo "pending"
    fi
  done
}

case "${1:-run}" in
  __replay)
    internal_replay "$2"
    ;;
  status)
    status
    ;;
  run)
    mkdir -p "$RUN_ROOT/logs"
    echo "$$" >"$RUN_ROOT/runner.pid"
    echo "$RUN_ROOT" >"$ARTIFACTS_ROOT/tasks/collection/latest_50_50_state_replay"
    echo "RUN_ROOT=$RUN_ROOT"
    run_pair microwave tic_tac_toe
    run_pair desk01 toaster
    "$UV" run --locked python "$PROJECT_ROOT/tools/update_50_50_state_roadmap.py" \
      --dataset-root "$DATASET_ROOT" \
      --run-root "$RUN_ROOT" \
      --roadmap "$PROJECT_ROOT/tasks/ROADMAP.md"
    status
    ;;
  *)
    echo "usage: $0 [run|status|__replay DATASET]" >&2
    exit 2
    ;;
esac
