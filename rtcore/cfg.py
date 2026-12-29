from pathlib import Path
import copy
import json
import math

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/cfg_default.json"
SHORT_POOL_ROLLOUT_LIMITS = {"pool_4k.jsonl": 4096, "pool_8k.jsonl": 8192}


def project_relative_path(path, root):

    path, root = Path(path).absolute(), Path(root).absolute()
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def student_budget(config):
    a = config["algorithm"]
    return a["student_max_loops"] if a.get("student_policy", "fixed") != "fixed" else a["student_loops"]


def worker_dtype(config):
    opt = config["optimization"]
    precision = opt.get("student_mixed_precision", opt["mixed_precision"])
    return {"none": "float32", "bf16": "bfloat16", "fp16": "float16"}[precision]


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Circular configuration inheritance")
    config = json.loads(path.read_text())
    parent = config.pop("extends", None)
    if parent:
        config = merge(load_config(path.parent / parent, (*seen, path)), config)
    return config


def check_cfg_m1(config):
    a = config["algorithm"]
    if (config["model"]["family"] != "ouro"
            or a["teacher_endpoint"] != "fixed" or a["teacher_max_loops"] != 4
            or a["stage_selection"] != "endpoint" or a.get("stop_loss_weight") != 0):
        raise ValueError("mode-m1 requires Ouro, a dense four-loop endpoint teacher and zero gate loss")
    if not config["rollout"]["use_cache"] or not config["evaluation"].get("use_cache", True):
        raise ValueError("mode-m1 requires a KV cache for rollout and evaluation")
    if config["evaluation"].get("student_policy", "ragged") not in {"ragged", "fixed"}:
        raise ValueError("mode-m1 evaluation supports ragged and fixed policies")
    if config.get("distillation", {}).get("question_filter", "all") != "all":
        raise ValueError("The mode-m1 MVP retains all questions and rollout responses")
    if type(a.get("rad_detach_reused_kv", False)) is not bool:
        raise ValueError("rad_detach_reused_kv must be a boolean")
    tau = a.get("rad_tau")
    if not isinstance(tau, dict):
        raise ValueError("mode-m1 requires a threshold mixture object")
    valid_threshold = lambda value: type(value) in (int, float) and 0 < value <= 1
    initial = tau.get("initial_thresholds", [])
    if not isinstance(initial, list) or not all(map(valid_threshold, initial)):
        raise ValueError("rad_tau.initial_thresholds must be a list of thresholds in (0, 1]")
    fixed = tau.get("fixed")
    per_rollout = tau.get("per_rollout")
    low, anchors, p = tau.get("low_range", []), tau.get("anchors", []), tau.get("low_probability")
    if per_rollout is not None:
        if fixed is not None or initial:
            raise ValueError("rad_tau.per_rollout cannot be combined with fixed or initial thresholds")
        if (not isinstance(per_rollout, list) or len(per_rollout) != config["rollout"]["responses_per_prompt"]
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in per_rollout)):
            raise ValueError("rad_tau.per_rollout requires one threshold in [0, 1] per response")
    elif (type(p) not in (int, float) or not 0 <= p <= 1
            or not isinstance(low, list) or len(low) != 2 or not all(map(valid_threshold, low)) or low[0] > low[1]
            or not isinstance(anchors, list) or not anchors or not all(map(valid_threshold, anchors))
            or (fixed is not None and not valid_threshold(fixed))):
        raise ValueError("Invalid mode-m1 threshold mixture")
    warmup = tau.get("warmup_per_rollout")
    if warmup is not None:
        if (not isinstance(warmup, list) or len(warmup) != config["rollout"]["responses_per_prompt"]
                or any(type(value) not in (int, float) or not 0 < value <= 1 for value in warmup)):
            raise ValueError("rad_tau.warmup_per_rollout requires one threshold in (0, 1] per response")
        steps = tau.get("warmup_steps", 0)
        if type(steps) is not int or steps < 0:
            raise ValueError("rad_tau.warmup_steps must be a nonnegative integer")
    thresholds = config["evaluation"].get("ragged_thresholds", [])
    if (not isinstance(thresholds, list) or not thresholds or not all(map(valid_threshold, thresholds))
            or len(set(thresholds)) != len(thresholds)):
        raise ValueError("Provide distinct mode-m1 evaluation thresholds in (0, 1]")
    budgets = config["evaluation"].get("budget_slices", [])
    if (not isinstance(budgets, list) or not budgets or any(type(cap) is not int or cap < 1 for cap in budgets)
            or budgets != sorted(set(budgets)) or budgets[-1] != config["evaluation"]["max_new_tokens"]):
        raise ValueError("mode-m1 budget slices must increase to the evaluation generation cap")


def validate_config(config):
    from .dataset import RANDOM_PROMPT_SAMPLING, SEQUENTIAL_PROMPT_SAMPLING
    from .dispatch import MODE_M1, HF_SHARED, HF_TRAIN_MODES, VLLM_FIXED, validate_execution
    mode = validate_execution(config)
    from .engine.draft_cfg import rollout_ngram_enabled
    rollout_ngram_enabled(config)
    a, o, r, d = (config[k] for k in ("algorithm", "optimization", "rollout", "data"))
    if d.get("prompt_sampling", SEQUENTIAL_PROMPT_SAMPLING) not in (RANDOM_PROMPT_SAMPLING, SEQUENTIAL_PROMPT_SAMPLING):
        raise ValueError("Unknown data.prompt_sampling")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32), default 42")
    family = config["model"]["family"]
    if family not in {"ouro", "huginn"}:
        raise ValueError("Supported native backends are ouro and huginn")
    policy = a.get("student_policy", "fixed")
    signal = a.get('boundary_signal', 'js')
    if signal not in {'js','max_probability','normalized_entropy','probe_know'}:
        raise ValueError('Unknown boundary signal')
    if signal != 'js' and policy != 'learned':
        raise ValueError('Alternative boundary signals require a dynamic learned student')
    if signal != 'js' and (not math.isfinite(a.get('confidence_threshold', .05)) or not 0<=a.get('confidence_threshold', .05)<=1):
        raise ValueError('Confidence change threshold must lie in [0,1]')
    if config.get('distillation',{}).get('response_filter','all') != 'all':
        raise ValueError('Student response filtering has been removed; every student response is distilled')
    if type(config.get('distillation',{}).get('require_eos',True)) is not bool:
        raise ValueError('distillation.require_eos must be a boolean')
    question_filter = config.get('distillation',{}).get('question_filter','teacher_correct' if d.get('correctness_cache') else 'all')
    if question_filter not in {'all','teacher_correct','random_matched'}:
        raise ValueError('Question filter must be all, teacher_correct or random_matched')
    if question_filter!='all' and not d.get('correctness_cache'):
        raise ValueError('Question filtering requires data.correctness_cache from the frozen initial teacher')
    if question_filter=='all' and d.get('correctness_cache'):
        raise ValueError('Remove correctness_cache for unfiltered questions or select teacher_correct')
    if policy not in {"fixed", "learned", "native", "native_adaptive", "ragged"}:
        raise ValueError("Unknown student policy")
    if policy == "fixed":
        if not isinstance(a["student_loops"], int) or not 1 <= a["student_loops"] <= a["teacher_max_loops"]:
            raise ValueError("Require integer 1 <= S <= K")
    elif a.get("student_max_loops") != a["teacher_max_loops"] or a.get("student_loops") is not None:
        raise ValueError("Dynamic student uses maximum K and has no fixed student_loops")
    if a["teacher_update"] not in {"frozen", "current"}:
        raise ValueError("Teacher update must be frozen or current")
    if a["teacher_endpoint"] not in {"fixed", "native", "native_adaptive"}:
        raise ValueError("Teacher endpoint must be fixed or native")
    if (policy=='native_adaptive' or a['teacher_endpoint']=='native_adaptive') and family!='ouro':
        raise ValueError('The exact streamed native-CDF teacher currently supports Ouro only')
    if a["stage_selection"] not in {"endpoint", "uniform", "js", "top_n", "uniform_n", "threshold", "threshold_uniform", "threshold_endpoint"}:
        raise ValueError("Unknown stage selection")
    if a['stage_selection'] in {'top_n','uniform_n'} and policy!='fixed':
        raise ValueError('top_n/uniform_n requires a fixed student budget')
    if a['stage_selection']=='uniform_n' and a['teacher_endpoint']!='fixed':
        raise ValueError('uniform_n requires a fixed teacher endpoint')
    if a.get('shallow_target_placement','last') not in {'prefix','last'}:
        raise ValueError('shallow_target_placement must be prefix or last')
    teacher_backend=config['implementation'].get('teacher_backend','hf')
    if teacher_backend not in {'hf','vllm'}:raise ValueError('Unknown teacher backend')
    rlt_rollout = config['implementation'].get('rollout_backend') == 'vllm-rlt'
    if teacher_backend=='vllm' and (family!='ouro' or mode not in {VLLM_FIXED, MODE_M1}):
        raise ValueError('The vLLM teacher requires Ouro with vllm_fixed or mode-m1')
    if (mode == MODE_M1 and config['implementation'].get('training_backend') != 'verl'
            and rlt_rollout != (teacher_backend == 'vllm')):
        raise ValueError('Accelerated mode-m1 pairs vllm-rlt rollout with a vllm teacher')
    if type(config['implementation'].get('phase_offload',False)) is not bool:
        raise ValueError('phase_offload must be boolean')
    hf_batch=config['implementation'].get('hf_rollout_batch_size',1)
    if type(hf_batch) is not int or hf_batch<1:
        raise ValueError('hf_rollout_batch_size must be a positive integer')
    capacity=config['implementation'].get('hf_static_cache_capacity')
    if capacity is not None and (type(capacity) is not int or capacity<1):
        raise ValueError('hf_static_cache_capacity must be a positive integer or null')
    if type(config['implementation'].get('optimizer_offload_for_rollout',False)) is not bool:
        raise ValueError('optimizer_offload_for_rollout must be boolean')
    if type(a.get('teacher_reuse_student',False)) is not bool:
        raise ValueError('teacher_reuse_student must be boolean')
    max_seqs=config['implementation'].get('vllm_max_num_seqs',0)
    if type(max_seqs) is not int or max_seqs<0:
        raise ValueError('vllm_max_num_seqs must be a nonnegative integer; 0 uses the engine default')
    tp=config['implementation'].get('vllm_tensor_parallel_size',1)
    if type(tp) is not int or tp<1:
        raise ValueError('vllm_tensor_parallel_size must be a positive integer')
    if tp>1 and (family!='ouro' or config['implementation'].get('execution_mode')!='vllm_fixed'
                 or not config['implementation'].get('phase_offload',False)
                 or config['implementation'].get('rollout_backend','vllm')!='vllm'):
        raise ValueError('Paired TP inference requires Ouro vllm_fixed, vLLM rollout and phase_offload')
    if policy == "learned":
        if a["stage_selection"] not in {"threshold", "threshold_uniform", "threshold_endpoint"}:
            raise ValueError("Learned student must preserve all JS-threshold stage counts")
        if not 0 < a["student_stop_threshold"] <= 1 or not math.isfinite(a["stop_loss_weight"]) or a["stop_loss_weight"] <= 0:
            raise ValueError("Invalid student stop threshold/BCE coefficient")
    elif a["stage_selection"].startswith("threshold"):
        raise ValueError("Threshold-only phase counts require a learned dynamic student")
    if policy == "ragged":
        check_cfg_m1(config)
    gate = a.get("gate_co_adapt", False)
    if type(gate) is not bool:
        raise ValueError("algorithm.gate_co_adapt must be boolean")
    if gate:
        if policy != "ragged":
            raise ValueError("gate_co_adapt requires the ragged student policy")
        beta, temperature = a.get("gate_cost_beta"), a.get("gate_temperature")
        if type(beta) not in (int, float) or not math.isfinite(beta) or beta < 0:
            raise ValueError("algorithm.gate_cost_beta must be finite and nonnegative")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("algorithm.gate_temperature must be finite and positive")
        if a.get("gate_divergence", "js") != "js":
            raise ValueError("Only bounded JS gate divergence is implemented")
        kv_weight = a.get("gate_kv_weight", 0.0)
        if type(kv_weight) not in (int, float) or not math.isfinite(kv_weight) or kv_weight < 0:
            raise ValueError("algorithm.gate_kv_weight must be finite and nonnegative")
        gate_lr = a.get("gate_lr")
        if type(gate_lr) not in (int, float) or not math.isfinite(gate_lr) or gate_lr <= 0:
            raise ValueError("algorithm.gate_lr must be finite and positive")
        max_truncated = a.get("gate_max_truncated_tokens", 2048)
        if type(max_truncated) is not int or max_truncated < 0:
            raise ValueError("algorithm.gate_max_truncated_tokens must be a nonnegative integer")
        gate_clip = a.get("gate_clip_grad", 1.0)
        if type(gate_clip) not in (int, float) or not math.isfinite(gate_clip) or gate_clip <= 0:
            raise ValueError("algorithm.gate_clip_grad must be finite and positive")
        gate_min_tau = a.get("gate_min_threshold", 0.0)
        if type(gate_min_tau) not in (int, float) or not math.isfinite(gate_min_tau) or not 0.0 <= gate_min_tau <= 1.0:
            raise ValueError("algorithm.gate_min_threshold must be in [0, 1]")
        beta_warmup = a.get("gate_beta_warmup_steps", 0)
        if type(beta_warmup) is not int or beta_warmup < 0:
            raise ValueError("algorithm.gate_beta_warmup_steps must be a nonnegative integer")
    kv_align_weight = a.get("kv_align_weight", 0.0)
    if type(kv_align_weight) not in (int, float) or not math.isfinite(kv_align_weight) or kv_align_weight < 0:
        raise ValueError("algorithm.kv_align_weight must be finite and nonnegative")
    if kv_align_weight > 0:
        if policy != "ragged":
            raise ValueError("kv_align_weight requires the ragged student policy")
        kv_k_weight = a.get("kv_align_k_weight", 0.5)
        if type(kv_k_weight) not in (int, float) or not math.isfinite(kv_k_weight) or kv_k_weight < 0:
            raise ValueError("algorithm.kv_align_k_weight must be finite and nonnegative")
        kv_scope = a.get("kv_align_scope", "all_decode")
        if kv_scope not in {"all_decode", "exited_d1"}:
            raise ValueError("algorithm.kv_align_scope must be 'all_decode' or 'exited_d1'")
        kv_max_pos = a.get("kv_align_max_positions", 2048)
        if type(kv_max_pos) is not int or kv_max_pos < 1:
            raise ValueError("algorithm.kv_align_max_positions must be a positive integer")
    refresh_l0 = a.get("refresh_layer0_kv", False)
    if type(refresh_l0) is not bool:
        raise ValueError("algorithm.refresh_layer0_kv must be boolean")
    if refresh_l0 and policy != "ragged":
        raise ValueError("refresh_layer0_kv requires the ragged student policy")
    offline = d.get("rad_offline_responses")
    if offline is not None and (policy != "ragged" or not isinstance(offline, str) or not offline.strip()):
        raise ValueError("data.rad_offline_responses requires a mode-m1 JSONL path")
    if rlt_rollout and offline is not None:
        raise ValueError('vLLM-RLT rollout requires online responses')
    if (not math.isfinite(a["exit_threshold"]) or a["exit_threshold"] <= 0
            or (family == "ouro" and a["exit_threshold"] > 1)
            or not math.isfinite(a["js_threshold"]) or a["js_threshold"] < 0):
        raise ValueError("Invalid exit/JS threshold")
    if family == "huginn" and policy == "native" and not r["use_cache"]:
        raise ValueError("Huginn reference generation requires independent native KV caches")
    if r["prompts_per_batch"] * r["responses_per_prompt"] != o["global_batch_size"]:
        raise ValueError("Global batch must equal prompts per batch times responses per prompt")
    seeds = r.get("sample_seeds")
    if seeds is not None:
        if mode not in HF_TRAIN_MODES or mode == HF_SHARED or offline is not None:
            raise ValueError("rollout.sample_seeds requires online PyTorch or mode-m1 generation")
        if (not isinstance(seeds, list) or len(seeds) != r["responses_per_prompt"]
                or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("rollout.sample_seeds requires one distinct integer seed in [0, 2**63) per response to each prompt")
    if min(o["updates"], o["global_batch_size"], r["max_new_tokens"], d["max_prompt_tokens"]) < 1:
        raise ValueError("Counts must be positive")
    if o["learning_rate"] <= 0 or o["weight_decay"] < 0 or o["warmup_steps"] < 0:
        raise ValueError("Invalid optimizer parameters")
    if o["parameter_dtype"] != "float32":
        raise ValueError("Full training keeps FP32 parameters/master optimizer state")
    if config["implementation"]["microbatch_responses"] != 1:
        raise ValueError("The reference engine currently uses one unpadded response per microbatch")
    keep_latest = config['implementation'].get('keep_latest_checkpoints', 0)
    if type(keep_latest) is not int or keep_latest < 0:
        raise ValueError('keep_latest_checkpoints must be a nonnegative integer')
    layout=config['implementation'].get('checkpoint_layout','full')
    if layout not in {'full','split','model_only'}:
        raise ValueError('checkpoint_layout must be full, split or model_only')
    if layout=='model_only':
        if config['implementation']['save_optimizer'] or keep_latest:
            raise ValueError('model_only requires save_optimizer=false and keep_latest_checkpoints=0')
    if type(config['implementation'].get('save_final_resume',False)) is not bool:
        raise ValueError('save_final_resume must be boolean')
    if layout=='split':
        interval=config['implementation'].get('resume_save_every_updates',config['implementation']['save_every_updates'])
        if type(interval) is not int or interval<1:
            raise ValueError('resume_save_every_updates must be a positive integer')
        if not config['implementation']['save_optimizer']:
            raise ValueError('Split recovery requires save_optimizer=true')
    evaluation_every=config['evaluation'].get('every_updates',0)
    if type(evaluation_every) is not int or evaluation_every<0:
        raise ValueError('evaluation.every_updates must be a nonnegative integer')
    if evaluation_every:
        from .dispatch import execution_mode, VLLM_FIXED
        if execution_mode(config)!=VLLM_FIXED or policy!='fixed':
            raise ValueError('Periodic evaluation currently requires fixed-depth vLLM training')
        if not config['implementation'].get('phase_offload',False):
            raise ValueError('Periodic evaluation requires phase_offload=true to release training state')
        save_every=config['implementation']['save_every_updates']
        if type(save_every) is not int or save_every<1 or evaluation_every%save_every:
            raise ValueError('evaluation.every_updates must be a multiple of save_every_updates')
        from .engine.periodic_eval import evaluation_datasets
        evaluation_datasets(config,Path(__file__).resolve().parents[1])
    for settings in (r, config["evaluation"]):
        if type(settings.get("use_cache", True)) is not bool:
            raise ValueError("use_cache must be a boolean")
        if settings["temperature"] <= 0 or not 0 < settings["top_p"] <= 1:
            raise ValueError("Invalid sampling parameters")
    return config


def validate_training_config(config, *, resume=None):

    from .dataset import RANDOM_PROMPT_SAMPLING, SEQUENTIAL_PROMPT_SAMPLING
    from .dispatch import MODE_M1, VLLM_FIXED, execution_mode

    saved = json.loads((Path(resume) / 'ckpt_cfg.json').read_text()) if resume is not None else None
    data = config['data']
    if train_path := data.get('train_path'):
        limit = SHORT_POOL_ROLLOUT_LIMITS.get(Path(train_path).name)

        if limit is not None and (saved is None or saved['rollout']['max_new_tokens'] == limit):
            config['rollout']['max_new_tokens'] = limit
    if 'prompt_sampling' not in data:
        sampling = SEQUENTIAL_PROMPT_SAMPLING
        if saved is not None:
            sampling = saved['data'].get('prompt_sampling', RANDOM_PROMPT_SAMPLING)
        data['prompt_sampling'] = sampling
    config = validate_config(config)
    algorithm, implementation = config['algorithm'], config['implementation']
    mode = execution_mode(config)
    route = (mode, algorithm.get('student_policy', 'fixed'), implementation.get('rollout_backend'))
    if (implementation.get('training_backend') != 'verl'
            or route not in {(VLLM_FIXED, 'fixed', 'vllm'), (MODE_M1, 'ragged', 'vllm-rlt')}
            or config['model']['family'] != 'ouro'
            or algorithm['teacher_endpoint'] != 'fixed' or algorithm['teacher_max_loops'] != 4
            or algorithm['stage_selection'] != 'endpoint' or algorithm['teacher_update'] != 'frozen'
            or implementation.get('teacher_backend') != 'hf'
            or implementation.get('vllm_tensor_parallel_size', 1) != 1
            or implementation.get('checkpoint_layout') != 'split' or not implementation['save_optimizer']
            or config['evaluation'].get('every_updates', 0)
            or config.get('distillation', {}).get('question_filter', 'all') != 'all'
            or config.get('distillation', {}).get('require_eos', False)):
        raise ValueError(
            'Training uses verl with configs/cfg_m2.json or configs/cfg_m1.json. '
            'Use a pre-screened JSONL to filter questions.'
        )
    opt = config['optimization']
    teacher_precision = opt['mixed_precision']
    student_precision = opt.get('student_mixed_precision', teacher_precision)
    if teacher_precision not in ('bf16', 'none'):
        raise ValueError('verl trainer teacher precision must be bf16 or none (FP32)')
    student_precisions = ('bf16', 'none', 'fp16') if mode == MODE_M1 else ('bf16', 'none')
    if student_precision not in student_precisions:
        raise ValueError(f'verl trainer student precision must be one of {student_precisions} for {mode}')
    rollout = config['rollout']
    for key in ('mask_repetitive_suffix', 'drop_repetitive'):
        if key in rollout and type(rollout[key]) is not bool:
            raise ValueError(f'rollout.{key} must be a boolean')
    if 'drop_repetitive' in rollout:
        rollout.setdefault('mask_repetitive_suffix', rollout.pop('drop_repetitive'))
    if 'mask_repetitive_suffix' not in rollout:
        mask = True
        if saved is not None:
            saved_rollout = saved['rollout']
            mask = saved_rollout.get('mask_repetitive_suffix', saved_rollout.get('drop_repetitive', False))
        rollout['mask_repetitive_suffix'] = mask
    distillation = config.get('distillation', {})
    student_top_k = distillation.get('student_top_k', 0)
    if type(student_top_k) is not int or student_top_k < 0:
        raise ValueError('distillation.student_top_k must be a nonnegative integer')
    steer = distillation.get('teacher_steering_weight', 0.0)
    forward = distillation.get('forward_kl_weight', 0.0)
    if type(steer) not in (int, float) or not math.isfinite(steer) or steer < 0:
        raise ValueError('distillation.teacher_steering_weight must be finite and nonnegative')
    if type(forward) not in (int, float) or not 0 <= forward <= 1:
        raise ValueError('distillation.forward_kl_weight must be in [0, 1]')
    if forward and student_top_k:
        raise ValueError('distillation.forward_kl_weight requires full-vocabulary distillation')
    if type(implementation['readout_chunk_size']) is not int or implementation['readout_chunk_size'] < 1:
        raise ValueError('implementation.readout_chunk_size must be a positive integer')
    return config


def smoke_config(config):

    result = merge(config, {
        "run_name": config["run_name"] + "_cpu_smoke",
        "data": {"train_path": None, "expected_examples": None, "max_prompt_tokens": 128,
                 "correctness_cache": None},
        "rollout": {"prompts_per_batch": 2, "responses_per_prompt": 2, "max_new_tokens": 4},
        "optimization": {"updates": 2, "global_batch_size": 4, "learning_rate": 1e-3,
                         "warmup_steps": 0, "mixed_precision": "none", "gradient_checkpointing": False},
        "implementation": {"readout_chunk_size": 2, "save_every_updates": 1,
                           "save_optimizer": True},
        "algorithm": {"js_threshold": 0.0},
    })
    if config["rollout"].get("sample_seeds") is not None:
        responses = config["rollout"]["responses_per_prompt"]
        result["rollout"]["responses_per_prompt"] = responses
        result["optimization"]["global_batch_size"] = result["rollout"]["prompts_per_batch"] * responses
    if config["algorithm"].get("student_policy") == "learned":
        result["algorithm"]["js_threshold"] = config["algorithm"]["js_threshold"]
    if config["algorithm"].get("student_policy") == "ragged":
        result["evaluation"].update(expected_examples=None, suite=None)
    if result['implementation'].get('checkpoint_layout')=='model_only':
        result['implementation']['save_optimizer']=False
    if config["model"]["family"] == "huginn":

        dynamic = config["algorithm"].get("student_policy", "fixed") != "fixed"
        result = merge(result, {"algorithm": {"teacher_max_loops": 4, "student_loops": None if dynamic else 2}})
        if dynamic:
            result["algorithm"]["student_max_loops"] = 4
    return result


def assets_status(config, root):

    root = Path(root)
    model = (root/config["model"]["path"]).resolve()
    data = (root/config["data"]["train_path"]).resolve()
    missing = []
    source_names = (("configuration_ouro.py", "modeling_ouro.py") if config["model"]["family"] == "ouro"
                    else ("raven_config_minimal.py", "raven_modeling_minimal.py"))
    for name in ("config.json", *source_names, "tokenizer_config.json"):
        if not (model/name).is_file():
            missing.append(str(model/name))
    index = model/"model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    missing.extend(str(model/name) for name in shards if not (model/name).is_file())
    metadata = model/".cache/huggingface/download/config.json.metadata"
    observed_revision = metadata.read_text().splitlines()[0] if metadata.is_file() else None
    revision_matches = observed_revision == config["model"]["revision"]
    if not data.is_file():
        missing.append(str(data))
        rows = None
    elif data.suffix == '.parquet':
        from pyarrow.parquet import ParquetFile
        with ParquetFile(data) as parquet:
            rows = parquet.metadata.num_rows
    else:
        with data.open() as f:
            rows = sum(bool(line.strip()) for line in f)
    offline = config["data"].get("rad_offline_responses")
    if offline is not None and not (root / offline).is_file():
        missing.append(str(root / offline))
    count_matches = config["data"]["expected_examples"] is None or rows == config["data"]["expected_examples"]
    return dict(ready=not missing and revision_matches and count_matches,
                missing=missing, observed_model_revision=observed_revision,
                requested_model_revision=config["model"]["revision"],
                model_revision_metadata_matches=revision_matches,
                observed_training_rows=rows, expected_training_rows=config["data"]["expected_examples"],
                training_count_matches=count_matches, dataset_identity_verified=False,
                note="Metadata/count checks do not verify dataset content identity")
