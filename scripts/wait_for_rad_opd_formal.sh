#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf '用法  bash scripts/wait_for_rad_opd_formal.sh QUICK_RUN_DIR QUEUE_PID\n' >&2
    exit 2
fi

quick_run=$(cd -- "$1" && pwd)
queue_pid=$2
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"

export BASELINE_RUN_ROOT=${BASELINE_RUN_ROOT:-ep_loop_runs/baselines/$(date +%Y%m%d_%H%M%S)_rad_opd_formal}
mkdir -p -- "$(dirname -- "$BASELINE_RUN_ROOT")"
mkdir -- "$BASELINE_RUN_ROOT"
exec >> "$BASELINE_RUN_ROOT/queue.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$BASELINE_RUN_ROOT/exit_status"' EXIT

quick_status="$quick_run/exit_status"
printf '%s 等待快测队列 %s（PID %s）\n' "$(date -Is)" "$quick_run" "$queue_pid"
while [[ ! -s "$quick_status" ]]; do
    if ! kill -0 "$queue_pid" 2>/dev/null && [[ ! -s "$quick_status" ]]; then
        printf '%s 快测队列已退出，缺少退出状态文件。\n' "$(date -Is)" >&2
        exit 1
    fi
    sleep 10
done

read -r status < "$quick_status"
if [[ $status != 0 ]]; then
    printf '%s 快测队列退出码为 %s。\n' "$(date -Is)" "$status" >&2
    exit 1
fi
if ! jq -e 'any(.[]; .train_cap == 32768 and .evaluation["0.2"].questions == 30
    and .evaluation["0.4"].questions == 30)' "$quick_run/comparison.json" >/dev/null; then
    printf '%s 快测汇总缺少完整的 32K 评测。\n' "$(date -Is)" >&2
    exit 1
fi

printf '%s 32K 快测评测已完成，启动正式 RAD-OPD。\n' "$(date -Is)"
bash scripts/baselines.sh RAD-OPD
