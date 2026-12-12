#!/usr/bin/env bash
set -euo pipefail

declare -A METHOD_CONFIGS=(
    [m2]=configs/cfg_m2.json
    [m1]=configs/cfg_default.json
    [m3]=configs/cfg_m3.json
    [m4]=configs/cfg_m4.json
)

TRAIN_PYTHON=.venv/bin/python
JOB_GPU=${JOB_GPU:-0}
JOB_OUT_ROOT=${JOB_OUT_ROOT:-runs/batch_$(date +%Y%m%d_%H%M%S)}
JOB_CUDA_DIR=${CUDA_HOME:-/usr/local/cuda-12.8}

methods=()
dry_run=0
screen=0
quick=0
for arg in "$@"; do
    case "$arg" in
        m1|m2|m3|m4) methods+=("$arg") ;;
        --dry-run) dry_run=1 ;;
        --screen) screen=1 ;;
        --quick) quick=1 ;;
        *)
            printf 'Usage: bash scripts/run_jobs.sh [m1] [m2] [m3] [m4] [--screen] [--quick] [--dry-run]\n' >&2
            exit 2 ;;
    esac
done
if (( ${#methods[@]} == 0 )); then
    if (( quick )); then
        methods=(m1)
    else
        methods=(m2)
    fi
fi
if (( screen )) && [[ " ${methods[*]} " != *" m2 "* ]]; then
    printf '%s\n' '--screen only applies to m2' >&2
    exit 2
fi
if (( quick )) && [[ " ${methods[*]} " != *" m1 "* ]]; then
    printf '%s\n' '--quick only applies to m1' >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$repo_root"
JOB_OUT_ROOT=$(realpath -m -- "$JOB_OUT_ROOT")
if [[ "$JOB_OUT_ROOT" != "$repo_root" && "$JOB_OUT_ROOT" != "$repo_root/"* ]]; then
    printf 'Output directory must stay inside %s: %s\n' "$repo_root" "$JOB_OUT_ROOT" >&2
    exit 2
fi
if [[ -x "$JOB_CUDA_DIR/bin/nvcc" ]]; then
    export CUDA_HOME="$JOB_CUDA_DIR"
    export CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if [[ -z "${PYTORCH_ALLOC_CONF:-}${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi

for method in "${methods[@]}"; do
    screen_method=0
    template=${METHOD_CONFIGS[$method]}
    if (( screen )) && [[ $method == m2 ]]; then
        screen_method=1
    fi
    if [[ $method == m1 ]]; then
        if (( quick )); then
            template=configs/cfg_m1_fast.json
        else
            template=${JOB_CFG_M1:-$template}
        fi
    elif [[ $method == m3 ]]; then
        template=${JOB_CFG_M3:-$template}
    elif [[ $method == m4 ]]; then
        template=${JOB_CFG_M4:-$template}
    fi

    config_json=$("$TRAIN_PYTHON" -B - "$template" "$screen_method" "$method" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

from rtcore.cfg import assets_status, load_config, validate_training_config
from rtcore.eval_io import load_evaluation_records

template, screen, method = sys.argv[1:]
config = load_config(template)
data, rollout, opt, evaluation, implementation = (
    config[key] for key in ('data', 'rollout', 'optimization', 'evaluation', 'implementation')
)
for name, section, key in (
    ('JOB_STEPS', opt, 'updates'),
    ('JOB_PROMPTS', rollout, 'prompts_per_batch'),
    ('JOB_SAMPLES', rollout, 'responses_per_prompt'),
):
    if name in os.environ:
        section[key] = int(os.environ[name])
opt['global_batch_size'] = rollout['prompts_per_batch'] * rollout['responses_per_prompt']
if 'JOB_MAX_TOK' in os.environ:
    limit = int(os.environ['JOB_MAX_TOK'])
    rollout['max_new_tokens'] = evaluation['max_new_tokens'] = limit
    if 'budget_slices' in evaluation:
        evaluation['budget_slices'] = [cap for cap in evaluation['budget_slices'] if cap < limit] + [limit]
if screen == '1' and (candidates := os.environ.get('JOB_FILTER_SRC')):
    data.update(train_path=candidates, expected_examples=None)
    if Path(data['train_path']).suffix != '.jsonl':
        sys.exit('Filter candidates must be JSONL')
if method == 'm3':
    from rtcore.alt_obj import check_cfg_m3
    check_cfg_m3(config)
elif method == 'm4':
    from rtcore.pg_obj import check_cfg_m4
    check_cfg_m4(config)
else:
    validate_training_config(config)
if importlib.util.find_spec('verl') is None:
    sys.exit('verl not found; use project .venv')
if implementation['rollout_backend'] == 'vllm' and not os.access(implementation['vllm_python_bin'], os.X_OK):
    sys.exit(f"Missing executable serve Python {implementation['vllm_python_bin']}")
assets = assets_status(config, Path.cwd())
if not assets['ready']:
    sys.exit(json.dumps(assets, ensure_ascii=False, indent=2))
if method == 'm3':
    from rtcore.dataset import read_jsonl
    from rtcore.alt_obj import load_references
    load_references(Path.cwd(), config['ragged_aware']['reference_logs'], read_jsonl(data['train_path']),
                    rollout['responses_per_prompt'])
elif method == 'm4':
    from rtcore.dataset import normalize_record, read_jsonl
    from rtcore.pg_obj import check_reward_targets
    check_reward_targets(normalize_record(row) for row in read_jsonl(data['train_path']))
load_evaluation_records(Path(evaluation['data_path']), evaluation['expected_examples'], evaluation['suite'],
                        max_questions=evaluation.get('max_questions'))
if evaluation['suite'] == 'math500' and importlib.util.find_spec('math_verify') is None:
    sys.exit('math-verify from requirements-core.txt is required')
print(json.dumps(config, ensure_ascii=False, indent=2))
PY
    )

    output="$JOB_OUT_ROOT/$method"
    launch_config="$output/cfg_in.json"
    read -r updates eval_suite eval_data < <("$TRAIN_PYTHON" -B -c \
        'import json, sys; c = json.load(sys.stdin); e = c["evaluation"]; print(c["optimization"]["updates"], e["suite"], e["data_path"])' \
        <<< "$config_json")
    update_dir=$(printf 'step_%06d' "$updates")
    checkpoint_dir="$output/ckpts/$update_dir"
    checkpoint="$checkpoint_dir/huggingface"
    if (( screen_method )); then
        screen_config="$output/cfg_filter.json"
        screen_command=("$TRAIN_PYTHON" -u scripts/run_filter_m2.py --config "$screen_config"
            --output "$output/filter_out" --train-config "$launch_config" --gpu "$JOB_GPU")
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$JOB_GPU"
        printf '%q ' "${screen_command[@]}"
        printf '\n'
    fi
    eval_output="$output/eval_out/$eval_suite/pred.jsonl"
    train_script=scripts/run_train.py
    if [[ $method == m3 ]]; then
        train_script=scripts/run_train_m3.py
    elif [[ $method == m4 ]]; then
        train_script=scripts/run_train_m4.py
    fi
    train_command=("$TRAIN_PYTHON" -u "$train_script"
        --config "$launch_config" --output "$output" --device cuda)
    eval_command=("$TRAIN_PYTHON" -u)
    if [[ $method == m2 ]]; then
        eval_command+=(scripts/run_eval_fast.py --backend vllm --gpus "$JOB_GPU")
    else
        eval_command+=(scripts/run_eval.py --vllm-rlt --write-token-ids)
    fi
    eval_command+=(--config "$output/cfg_resolved.json" --checkpoint "$checkpoint" --data "$eval_data" --output "$eval_output")
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$JOB_GPU"
    printf '%q ' "${train_command[@]}"
    printf '\n'
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$JOB_GPU"
    printf '%q ' "${eval_command[@]}"
    printf '\n'
    if (( dry_run )); then
        printf '%s\n' "$config_json"
        continue
    fi

    mkdir -p -- "$JOB_OUT_ROOT"
    mkdir -- "$output"
    if (( screen_method )); then
        printf '%s\n' "$config_json" > "$screen_config"
        CUDA_VISIBLE_DEVICES="$JOB_GPU" "${screen_command[@]}"
    else
        printf '%s\n' "$config_json" > "$launch_config"
    fi
    CUDA_VISIBLE_DEVICES="$JOB_GPU" "${train_command[@]}"
    "$TRAIN_PYTHON" -B - "$output" "$checkpoint_dir" "$checkpoint" "$updates" <<'PY'
import json
from pathlib import Path
import sys

output, checkpoint_dir, checkpoint = map(Path, sys.argv[1:4])
updates = int(sys.argv[4])
summary = json.loads((output / 'run_summary.json').read_text())
marker = json.loads((checkpoint_dir / 'ckpt.done.json').read_text())
if (summary['status'] != 'completed' or summary['completed_updates'] != updates
        or marker['completed_updates'] != updates or marker['training_backend'] != 'verl'
        or not marker['exported_model']):
    sys.exit(f'Incomplete checkpoint at step {updates}')
index = checkpoint / 'model.safetensors.index.json'
shards = set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {'model.safetensors'}
if not all((checkpoint / shard).is_file() and (checkpoint / shard).stat().st_size for shard in shards):
    sys.exit(f'Incomplete final weights at {checkpoint}')
PY
    CUDA_VISIBLE_DEVICES="$JOB_GPU" "${eval_command[@]}"
    "$TRAIN_PYTHON" -B - "${eval_output%.jsonl}.agg.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
benchmark = ', '.join(report['data']['benchmarks'])
for group, result in report['results'].items():
    score = f"{benchmark} {group} Pass@1 {result['avg']:.2%}"
    if (pass_at_4 := result.get('p_at_4', result.get('pass_at_4'))) is not None:
        score += f" | Pass@4 {pass_at_4:.2%}"
    print(score)
PY
done
