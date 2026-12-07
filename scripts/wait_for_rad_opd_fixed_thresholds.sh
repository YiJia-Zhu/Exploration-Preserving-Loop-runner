#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf '用法  bash scripts/wait_for_rad_opd_fixed_thresholds.sh SOURCE_RUN SOURCE_PID QUEUE_RUN\n' >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"
source_run=$1
source_pid=$2
queue_run=$3
source_output="$source_run/RAD-OPD"
source_status="$source_run/exit_status"

mkdir -p -- "$queue_run"
exec >> "$queue_run/queue.log" 2>&1
trap 'printf "%s\n" "$?" > "$queue_run/exit_status"' EXIT
export BASELINE_GPU=${BASELINE_GPU:-0}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 EP_LOOP_STAGE_TIMESTAMPS=1
unset BASELINE_UPDATES BASELINE_PROMPTS_PER_STEP BASELINE_ROLLOUTS_PER_PROMPT BASELINE_MAX_NEW_TOKENS

verify_completed() {
    .venv/bin/python -B - "$1" "$2" <<'PY'
import json
from collections import Counter
from pathlib import Path
import sys

output = Path(sys.argv[1])
step = int(sys.argv[2])
training = json.loads((output / 'summary.json').read_text())
checkpoint = output / 'checkpoints' / f'update_{step:06d}'
marker = json.loads((checkpoint / 'checkpoint.complete.json').read_text())
if (training['status'] != 'completed' or training['completed_updates'] != step
        or marker['completed_updates'] != step or not marker['exported_model'] or not marker['resumable']):
    sys.exit(f'Step {step} training or full checkpoint is incomplete at {output}')

config = json.loads((output / 'resolved_config.json').read_text())
settings = config['evaluation']
evaluation = output / 'evaluation' / 'math500'
summary = json.loads((evaluation / 'responses.summary.json').read_text())
expected = {(threshold, index, ident) for threshold in settings['ragged_thresholds']
            for index in range(settings['samples_per_problem']) for ident in summary['data']['question_ids']}
seen = Counter()
with (evaluation / 'responses.jsonl').open() as stream:
    for line in stream:
        record = json.loads(line)
        seen[(record['exit_threshold'], record['sample'], record['id'])] += 1
if (settings['suite'] != 'math500' or summary['data']['examples'] != settings['max_questions']
        or seen.keys() != expected
        or any(count != 1 for count in seen.values())
        or sum(result['completions'] for result in summary['results'].values()) != len(seen)):
    sys.exit(f'MATH-500 evaluation is incomplete at {evaluation}')
print(f'Verified Step {step}, full checkpoint and {len(seen)} MATH-500 responses at {output}', flush=True)
PY
}

.venv/bin/python -B - "$source_output" "$queue_run" <<'PY'
from copy import deepcopy
from pathlib import Path
import json
import sys

from ep_loop.config import load_config, validate_training_config

source, queue = map(Path, sys.argv[1:])
original = load_config(source / 'resolved_config.json')
for name, threshold in [('tau010', 0.10), ('tau050', 0.50)]:
    config = deepcopy(original)
    config['run_name'] = f'rad_opd_ab_fixed_{name}_step8'
    config['paper']['new_method_thresholds'] = 'Fixed training threshold with route-fixed no-detach replay'
    config['optimization']['updates'] = 8
    route = config['algorithm']['rad_tau']
    route.pop('per_rollout', None)
    route['fixed'] = threshold
    validate_training_config(config)
    (queue / f'{name}.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
PY

printf '%s 等待 Step 32 上游训练和评测完成（PID %s）。\n' "$(date -Is)" "$source_pid"
while [[ ! -s "$source_status" ]]; do
    if ! kill -0 "$source_pid" 2>/dev/null && [[ ! -s "$source_status" ]]; then
        printf '%s 上游进程已退出，缺少完成状态。\n' "$(date -Is)" >&2
        exit 1
    fi
    sleep 15
done
read -r status < "$source_status"
if [[ $status != 0 ]]; then
    printf '%s 上游任务退出码为 %s，队列停止。\n' "$(date -Is)" "$status" >&2
    exit 1
fi
verify_completed "$source_output" 32

exec 9> "/tmp/ep-loop-gpu${BASELINE_GPU}.lock"
flock 9
for name in tau010 tau050; do
    printf '%s 启动 %s 的 Step 8 训练与评测。\n' "$(date -Is)" "$name"
    output="$queue_run/$name"
    BASELINE_RUN_ROOT="$output" BASELINE_RAD_OPD_CONFIG="$queue_run/$name.json" \
        bash scripts/baselines.sh RAD-OPD
    verify_completed "$output/RAD-OPD" 8
done
printf '%s 两组训练与评测均已完成。\n' "$(date -Is)"
