import argparse
import ast
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
import os
import queue
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
from threading import Event
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtcore.dataset import normalize_record, prompt_ids, read_jsonl
from rtcore.eval_io import evaluation_verifier, pass_k_metrics
from rtcore.gpu_info import gpu_status, require_idle_gpus
from rtcore.decode import integer_answer, last_boxed, verify_integer_response
from rtcore.dup_guard import REPETITION_DETECTION
from rtcore.seeds import SAMPLE_SEED_SCHEME, sample_seed
from rtcore.filter_io import read_responses

DATASETS = {
    "AIME2024": ("AIME2024/*.parquet", 30),
    "AIME2025": ("AIME2025/*/*.jsonl", 30),
    "AIME2026": ("AIME2026/*/*.parquet", 30),
    "AMC23": ("amc23/*.parquet", 40),
    "BeyondAIME": ("BeyondAIME/test.jsonl", 100),
    "GPQA-Diamond": ("GPQA/test.jsonl", 198),
    "OlympiadBench": ("OlympiadBench/test.jsonl", 674),
    "HumanEval": ("openai_humaneval/test.jsonl", 164),
    "MATH-500": ("MATH-500/test.jsonl", 500),
}
DEFAULT_BENCHMARKS = tuple(name for name in DATASETS if name != "MATH-500")
BENCHMARK_LIMITS = {name: 8192 if name in ("MATH-500", "HumanEval") else 16384 for name in DATASETS}
FOUR_SAMPLES = frozenset(("AIME2024", "AIME2025", "AIME2026", "AMC23"))
INTEGER_TASKS = FOUR_SAMPLES | {"BeyondAIME"}
MODES = {"p1": 2, "p2": 4, "p3": 4}
MODEL_NAME = "ouro"
FIXED_SLOTS = 12
RAGGED_SLOTS = 4


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_snapshot(path, content):

    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"{path} has different inputs or settings; choose a new output directory")
        return
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def prepare_questions(data, out, benchmarks):


    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        pq = None

    questions, files = [], []
    counts = Counter()
    for benchmark in benchmarks:
        pattern, expected = DATASETS[benchmark]
        paths = sorted(data.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"{benchmark} expects {data / pattern}")
        for source in paths:
            if source.suffix == ".parquet":
                if pq is None:
                    raise ModuleNotFoundError("pyarrow is required for parquet benchmarks")
                rows = pq.read_table(source).to_pylist()
            else:
                rows = read_jsonl(source)
            relative = source.relative_to(data).as_posix()
            files.append(dict(benchmark=benchmark, path=relative, examples=len(rows),
                              sha256=file_digest(source)))
            for original in rows:
                row = dict(original, benchmark=benchmark)
                if benchmark == "AIME2024":
                    row.update(problem=row["Problem"], answer=row["Answer"], id=row["ID"])
                if benchmark == "AIME2026":
                    row["id"] = row["problem_idx"]
                if benchmark in INTEGER_TASKS:
                    answer = integer_answer(row["answer"])
                    if answer is None:
                        raise ValueError(f"{benchmark} has a non-integer reference: {row['answer']!r}")
                    row["answer"] = str(answer)
                ident = row.get("id", row.get("unique_id", f"{counts[benchmark] + 1:03d}"))
                row["id"] = f"{benchmark}:{ident}"
                question = normalize_record(row)
                question["source"] = relative
                if benchmark == "HumanEval":
                    question.update(entry_point=row["entry_point"], test=row["test"])
                questions.append(question)
                counts[benchmark] += 1
        if counts[benchmark] != expected:
            raise ValueError(f"{benchmark} has {counts[benchmark]} questions, expected {expected}")
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate benchmark question IDs")
    save_snapshot(out / "items.jsonl", "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
    manifest = dict(questions=len(questions), benchmarks=dict(counts), files=files)
    save_snapshot(out / "items_meta.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["benchmarks"], ensure_ascii=False), flush=True)
    return {q["id"]: q for q in questions}


def rollout_jobs(questions, samples, base_seed):
    return {(ident, sample): sample_seed(base_seed, q["problem_sha256"], sample)
            for ident, q in questions.items() for sample in range(samples[q["benchmark"]])}


def generation_limit(settings, benchmark):
    limits = settings.get("max_new_tokens_by_benchmark")
    return limits[benchmark] if limits is not None else settings["max_new_tokens"]


def completed_responses(path, jobs, settings, questions):
    with path.open("a+b") as stream:
        stream.seek(0)
        completed = read_responses(stream)
    for key, row in completed.items():
        if jobs.get(key) != row["sampling_seed"]:
            raise ValueError(f"Unexpected response or sampling seed in {path}: {key}")
        benchmark = questions[key[0]]["benchmark"]
        if row["benchmark"] != benchmark:
            raise ValueError(f"Unexpected benchmark in {path}: {key}")
        limit = generation_limit(settings, benchmark)
        if len(row["token_ids"]) != row["response_tokens"] or not 0 < row["response_tokens"] <= limit:
            raise ValueError(f"Invalid generation length in {path}: {key}")
    return completed


def prior_responses(source, settings, questions, jobs):

    config = source / "eval_cfg.json"
    path = source / "pred.jsonl"
    original = json.loads(config.read_text())
    expected = dict(settings, max_new_tokens=8192, max_model_len=max(9216, settings["max_prompt_tokens"]+8192))
    expected.pop("max_new_tokens_by_benchmark")
    if original != expected or settings["max_new_tokens"] != 16384:
        raise ValueError("Source settings must match apart from the longer generation budget")
    before = file_digest(path)
    with path.open("rb") as stream:
        if not stream.seek(0, os.SEEK_END):
            raise ValueError("Empty source responses")
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            raise ValueError("Incomplete source row")
    rows = completed_responses(path, jobs, original, questions)
    if file_digest(path) != before:
        raise ValueError("Source changed while reading")
    for (ident, sample), row in rows.items():
        depths, n = row["exit_depths"], row["response_tokens"]
        if (len(depths) != n or depths[0] != 4 or not set(depths) <= {1, 2, 3, 4} or
                row["max_loops"] != 4 or row["finish_reason"] not in ("stop", "length", "repetition") or
                (row["finish_reason"] == "length" and n != 8192) or
                row["executed_token_loops"] != 4*len(questions[ident]["encoded"])+sum(depths[1:])):
            raise ValueError(f"Invalid source trace for {ident}, sample {sample}")
    settings["source_responses_sha256"] = before
    return rows


async def await_ready(session, url, server):
    until = time.monotonic() + 600
    while time.monotonic() < until:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode}; see eng.log")
        try:
            async with session.get(f"{url}/v1/models", timeout=3) as response:
                if response.ok and any(model["id"] == MODEL_NAME for model in (await response.json())["data"]):
                    return
        except (aiohttp.ClientError, TimeoutError):
            pass
        await asyncio.sleep(2)
    raise TimeoutError("vLLM API did not become ready; see eng.log")


async def complete(session, url, body):
    for attempt in range(3):
        try:
            async with session.post(f"{url}/v1/completions", json=body) as response:
                if 400 <= response.status < 500:
                    raise ValueError(f"vLLM rejected request: HTTP {response.status} {await response.text()}")
                response.raise_for_status()
                return await response.json()
        except (aiohttp.ClientError, TimeoutError):
            if attempt == 2:
                raise
            await asyncio.sleep(3 * (attempt + 1))


async def evaluate_api(jobs, questions, pending, response_path, url, server, settings, gpu_count):
    timeout = aiohttp.ClientTimeout(total=1800, sock_connect=10)
    started = time.monotonic()
    counts = Counter()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        await await_ready(session, url, server)
        print(f"vLLM ready: {settings['max_loops']} loops, {gpu_count} replicas, {len(pending)} pending", flush=True)
        tasks = iter(pending)
        with response_path.open("a", encoding="utf-8", buffering=1) as stream:
            async def worker():
                for key in tasks:
                    ident, sample = key
                    question = questions[ident]
                    seed = jobs[key]
                    body = dict(model=MODEL_NAME, prompt=question["encoded"], n=1, seed=seed,
                                temperature=settings["temperature"], top_p=settings["top_p"],
                                max_tokens=generation_limit(settings, question["benchmark"]), stop=None,
                                repetition_penalty=settings["repetition_penalty"],
                                repetition_detection=REPETITION_DETECTION,
                                return_token_ids=True, skip_special_tokens=False)
                    result = await complete(session, url, body)
                    choice, = result["choices"]
                    tokens = choice["token_ids"]
                    if not 0 < len(tokens) <= body["max_tokens"]:
                        raise ValueError(f"Invalid completion length: {key}")
                    row = dict(id=ident, benchmark=question["benchmark"], sample=sample,
                               sampling_seed=seed, max_loops=settings["max_loops"],
                               text=choice["text"], token_ids=tokens, response_tokens=len(tokens),
                               finish_reason=choice["finish_reason"], stop_reason=choice.get("stop_reason"))
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[question["benchmark"]] += 1
                    done = counts.total()
                    if done in (1, len(pending)) or done % 20 == 0:
                        elapsed = time.monotonic() - started
                        print(f"{done}/{len(pending)} new responses after {elapsed:.1f}s {dict(counts)}", flush=True)

            concurrency = min(FIXED_SLOTS * gpu_count, len(pending))
            workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
            try:
                await asyncio.gather(*workers)
            finally:
                for worker_task in workers:
                    worker_task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
    if counts.total() != len(pending):
        raise RuntimeError(f"vLLM saved {counts.total()} of {len(pending)} expected responses")


def eval_dyn_worker(jobs, questions, pending, response_path, gpus, settings, checkpoint, tokenizer, eager,
                    *, grow_to=None, claim_idle=None, release_idle=None, replay=None):
    from rtcore.engine.dyn_rpc import DynWorkerClient

    updates = queue.Queue()
    stop = Event()
    wave = RAGGED_SLOTS * 3
    batches = queue.Queue()
    for offset in range(0, len(pending), wave):
        batches.put(pending[offset:offset + wave])
    longest = max((len(questions[q]["encoded"]) + generation_limit(settings, questions[q]["benchmark"])
                   for q, _ in pending), default=0)
    started = time.monotonic()

    def worker(gpu):
        ready = False
        try:
            from rtcore.engine.dyn_rpc import default_rlt_scheduler_options
            log = response_path.parent / f"gpu{gpu['index']}.eng.log"
            scheduler_options = default_rlt_scheduler_options(checkpoint)
            with DynWorkerClient.from_release(checkpoint, gpu["uuid"], log, loops=4,
                    max_model_len=settings["max_model_len"], dtype=settings["dtype"],
                    kv_block_size=64, eager=eager,
                    **scheduler_options,
                    refresh_layer0_kv=bool(settings.get("refresh_layer0_kv", False))) as actor:
                if actor.runtime["kv_layout"] != "last_exited":
                    raise RuntimeError("vLLM-RLT did not report LAST_EXITED")
                block = actor.runtime["kv_block_size"]
                needed = ((longest + block - 1) // block) * block * actor.runtime["kv_storage_depths"]
                slots = actor.runtime["kv_tokens"]
                if slots < needed:
                    raise RuntimeError(f"Longest request needs {needed} KV slots, only {slots} available")
                ready = True
                updates.put(("ready", gpu["index"]))
                while not stop.is_set():
                    try:
                        batch = batches.get_nowait()
                    except queue.Empty:
                        return
                    requests = [dict(input_ids=questions[ident]["encoded"], seed=jobs[(ident, sample)],
                                max_new_tokens=generation_limit(settings, questions[ident]["benchmark"]), min_loops=1,
                                exit_threshold=settings["exit_threshold"], temperature=settings["temperature"],
                                top_p=settings["top_p"]) for ident, sample in batch]
                    if replay:
                        for key, req in zip(batch, requests, strict=True):
                            if key in replay:
                                original = replay[key]
                                req["saved_prefix"] = dict(tokens=original["token_ids"], depths=original["exit_depths"])
                    for index, response, elapsed in actor.iter_responses(requests):
                        ident, sample = batch[index]
                        tokens = response["token_ids"]
                        depths = response["exit_depths"]
                        if (not 0 < len(tokens) <= requests[index]["max_new_tokens"] or
                            len(tokens) != len(depths) or depths[0] != 4):
                            raise ValueError(f"Invalid dyn-kv trace: {(ident, sample)}")
                        provenance = {"replayed_tokens": len(requests[index]["saved_prefix"]["tokens"])} if (
                            "saved_prefix" in requests[index]) else {}
                        updates.put(("row", dict(id=ident, sample=sample, max_loops=4, **provenance,
                            benchmark=questions[ident]["benchmark"], sampling_seed=jobs[(ident, sample)],
                            text=tokenizer.decode(tokens, skip_special_tokens=False), token_ids=tokens,
                            response_tokens=len(tokens), finish_reason=response["finish_reason"],
                            exit_depths=depths, executed_token_loops=response["executed_token_loops"],
                            request_elapsed_seconds=elapsed, gpu=gpu["index"])))
        except Exception as error:


            if grow_to and not ready:
                updates.put(("unavailable", (gpu["index"], str(error))))
            else:
                stop.set()
                updates.put(("error", error))
        finally:
            updates.put(("done", gpu["index"]))

    limit = grow_to or len(gpus)
    active = min(len(gpus), batches.qsize())
    counts = Counter()
    errors = []
    with ThreadPoolExecutor(max_workers=limit) as pool, response_path.open("a", encoding="utf-8", buffering=1) as stream:
        workers = [pool.submit(worker, gpu) for gpu in gpus[:active]]
        next_check = time.monotonic() + 30
        try:
            while active:
                if claim_idle and active < limit and not batches.empty() and not stop.is_set():
                    if time.monotonic() >= next_check:
                        next_check = time.monotonic() + 30
                        for gpu in claim_idle(min(batches.qsize(), limit-active)):
                            workers.append(pool.submit(worker, gpu))
                            active += 1
                try:
                    event, value = updates.get(timeout=30)
                except queue.Empty:
                    continue
                if event == "done":
                    active -= 1
                elif event == "unavailable":
                    index, reason = value
                    print(f"Skipping GPU {index} before taking work: {reason}", flush=True)
                    if release_idle:
                        release_idle(index)
                elif event == "error":
                    errors.append(value)
                    print(f"Dyn worker failed: {value}", flush=True)
                elif event == "ready":
                    print(f"dyn-kv GPU {value} ready", flush=True)
                else:
                    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
                    counts[value["benchmark"]] += 1
                    done = counts.total()
                    if done in (1, len(pending)) or done % 20 == 0:
                        elapsed = time.monotonic() - started
                        print(f"{done}/{len(pending)} new responses after {elapsed:.1f}s {dict(counts)}", flush=True)
        finally:
            stop.set()
        for result in workers:
            result.result()
    if errors:
        raise RuntimeError(f"{len(errors)} Dyn workers failed; see GPU engine logs") from errors[0]
    if counts.total() != len(pending):
        raise RuntimeError(f"vLLM-RLT saved {counts.total()} of {len(pending)} expected responses")


def sandbox_command():
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise FileNotFoundError("Install bubblewrap for HumanEval scoring, or use --phase infer to save raw responses")
    command = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for directory in ("/usr", "/lib", "/lib64"):
        if Path(directory).is_dir():
            command.extend(("--ro-bind", directory, directory))
    command.extend(("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
                    "/usr/bin/python3", "-I", "-S", "-"))
    return command


def check_sandbox(questions):
    if not any(q["benchmark"] == "HumanEval" for q in questions.values()):
        return None
    sandbox = sandbox_command()
    probe = "import os; assert not os.path.exists('/home'); assert sum([1, 2]) == 3"
    subprocess.run(sandbox, input=probe, text=True, check=True, timeout=8)
    return sandbox


def humaneval_score(question, text, sandbox):
    final = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", final, re.S | re.I)
    entry = question["entry_point"]
    for block in reversed(blocks):
        try:
            tree = ast.parse(block)
        except (SyntaxError, ValueError):
            continue
        if not any(isinstance(node, ast.FunctionDef) and node.name == entry for node in tree.body):
            continue
        program = f"""import os
import resource
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
verdict = os.dup(1)
with open("/dev/null", "w") as sink:
    os.dup2(sink.fileno(), 1)
candidate = {{"__name__": "__main__"}}
tests = {{}}
exec({block!r}, candidate)
exec({question['test']!r}, tests)
tests["check"](candidate[{entry!r}])
os.write(verdict, b"passed")
"""
        try:
            result = subprocess.run(sandbox, input=program, text=True, timeout=8,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return dict(correct=False, verifier="humaneval_bwrap", result="timeout")
        passed = result.returncode == 0 and result.stdout == "passed"
        return dict(correct=passed, verifier="humaneval_bwrap",
                    result="passed" if passed else "failed_tests")
    return dict(correct=False, verifier="humaneval_bwrap", result="missing_function")


def score_mode(folder, questions, sandbox):
    settings = json.loads((folder / "eval_cfg.json").read_text(encoding="utf-8"))
    if settings["questions_sha256"] != file_digest(folder.parent / "items.jsonl"):
        raise ValueError(f"{folder} was generated with different questions")
    jobs = rollout_jobs(questions, settings["samples_by_benchmark"], settings["base_seed"])
    responses = completed_responses(folder / "pred.jsonl", jobs, settings, questions)
    if responses.keys() != jobs.keys():
        raise ValueError(f"{folder} has {len(responses)}/{len(jobs)} responses; finish inference before scoring")
    _, math_score = evaluation_verifier("math500")
    by_benchmark = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    pending = folder / "grade.jsonl.tmp"
    with pending.open("w", encoding="utf-8") as stream:
        for key in jobs:
            result = responses[key]
            q = questions[key[0]]
            name, text = q["benchmark"], result["text"]
            if name in INTEGER_TASKS:
                details = verify_integer_response(text, q["answer"], q["messages"])
            elif name == "HumanEval":
                details = humaneval_score(q, text, sandbox)
            elif name == "GPQA-Diamond":
                value = re.sub(r"\\(?:text|mathrm)\s*\{([A-Da-d])\}", r"\1", last_boxed(text) or "")
                value = value.strip().upper()
                details = dict(correct=value == q["answer"], parsed_answer=value or None, verifier="boxed_choice")
            else:
                details = math_score(text, q["answer"], q["messages"])
            by_benchmark[name][q["id"]].append(details["correct"])
            counts[name]["response_tokens"] += result["response_tokens"]
            counts[name][f"finish_{result['finish_reason']}"] += 1
            score = dict(id=q["id"], benchmark=name, sample=result["sample"], **details)
            stream.write(json.dumps(score, ensure_ascii=False) + "\n")
    pending.replace(folder / "grade.jsonl")
    summary = {name: dict(questions=len(rows), responses=sum(map(len, rows.values())),
                          **pass_k_metrics(rows), **counts[name])
               for name, rows in sorted(by_benchmark.items())}
    (folder / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({folder.name: summary}, indent=2), flush=True)


def checkpoint_manifest(checkpoint):
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "ouro":
        raise ValueError("Expected an Ouro Hugging Face checkpoint")
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        weights = sorted(set(weight_map.values()))
        if not weights or any(Path(name).name != name or not name.endswith(".safetensors") for name in weights):
            raise ValueError(f"Invalid safetensors shard names in {index_path}")
        weights.append(index_path.name)
    else:
        weights = ["model.safetensors"]
    tokenizer_files = [
        "chat_template.jinja", "configuration_ouro.py", "generation_config.json", "merges.txt",
        "modeling_ouro.py", "special_tokens_map.json", "tokenizer.json", "tokenizer.model",
        "tokenizer_config.json", "vocab.json",
    ]
    filenames = [config_path.name, *weights]
    filenames.extend(name for name in tokenizer_files if (checkpoint / name).is_file())
    return config, {name: file_digest(checkpoint / name) for name in sorted(filenames)}


def select_gpus(requested):
    devices = gpu_status()
    aliases = {label: row["index"] for row in devices for label in (row["index"], row["uuid"])}
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = [row["index"] for row in devices] if mask is None else mask.split(",")
    if not visible or any(label not in aliases for label in visible):
        raise ValueError("CUDA_VISIBLE_DEVICES must identify visible NVIDIA GPUs by index or full GPU UUID")
    visible = [aliases[label] for label in visible]
    wanted = requested.split(",") if requested else visible
    if any(label not in aliases for label in wanted):
        raise ValueError("--gpus must identify NVIDIA GPUs by index or full GPU UUID")
    indices = [aliases[label] for label in wanted]
    if len(set(indices)) != len(indices) or set(indices) - set(visible):
        raise ValueError("--gpus must list distinct GPUs within CUDA_VISIBLE_DEVICES")
    return indices


@contextmanager
def launch_vllm(vllm_bin, checkpoint, mode_out, settings, gpus):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(vllm_bin), "serve", str(checkpoint),
        "--served-model-name", MODEL_NAME, "--host", "127.0.0.1", "--port", str(port),
        "--api-server-count", "1", "--data-parallel-size", str(len(gpus)),
        "--tensor-parallel-size", "1", "--trust-remote-code", "--dtype", settings["dtype"],
        "--seed", str(settings["base_seed"]), "--generation-config", "vllm",
        "--attention-backend", settings["attention_backend"], "--max-model-len", str(settings["max_model_len"]),
        "--gpu-memory-utilization", "0.9", "--max-num-seqs", str(FIXED_SLOTS),
        "--max-num-batched-tokens", "4096", "--no-enable-prefix-caching", "--disable-uvicorn-access-log",
        "--hf-overrides", json.dumps(dict(architectures=["OuroForCausalLM"], total_ut_steps=settings["max_loops"])),
    ]
    if settings["eager"]:
        command.append("--enforce-eager")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(row["index"] for row in gpus),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONHASHSEED=str(settings["base_seed"]),
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    bins = [str(vllm_bin.parent)]

    toolkit = next((path for path in sorted(vllm_bin.parent.parent.glob("lib/python*/site-packages/nvidia/cu13"))
                    if (path / "bin/nvcc").is_file()), None)
    if toolkit is not None:
        env["CUDA_HOME"] = env["CUDA_PATH"] = str(toolkit)
        bins.append(str(toolkit / "bin"))
    env["PATH"] = os.pathsep.join([*bins, env.get("PATH", os.defpath)])
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("MAX_JOBS", "6")
    (mode_out / "srv_cmd.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    with (mode_out / "eng.log").open("a", encoding="utf-8") as engine_log:
        engine = subprocess.Popen(command, env=env, start_new_session=True,
                                  stdout=engine_log, stderr=subprocess.STDOUT)
        try:
            yield (f"http://127.0.0.1:{port}", engine)
        finally:
            if engine.poll() is None:
                try:
                    os.killpg(engine.pid, signal.SIGTERM)
                    engine.wait(timeout=50)
                except subprocess.TimeoutExpired:
                    os.killpg(engine.pid, signal.SIGKILL)
                    engine.wait()
                except ProcessLookupError:
                    engine.wait()


def claim_extra_gpus(held, locks, count, folder):

    visible = set(select_gpus(None))
    for gpu in gpu_status(timeout=10):
        index = gpu["index"]
        if count <= 0:
            return
        if index not in visible or index in held or gpu["processes"] or gpu["memory_used_MiB"] > 64:
            continue
        lock = Path(f"/tmp/rt-gpu-{index}.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device, = require_idle_gpus([index])
        except (BlockingIOError, RuntimeError):
            lock.close()
            continue
        held[index] = locks.enter_context(lock)
        count -= 1
        with (folder / "runs_meta.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(joined_unix=time.time(), gpus=[device])) + "\n")
        yield device


def infer_mode(args, mode, mode_out, questions, jobs, settings, checkpoint, tokenizer):
    replay = prior_responses(args.extend_from, settings, questions, jobs) if args.extend_from else {}
    save_snapshot(mode_out / "eval_cfg.json", json.dumps(settings, indent=2) + "\n")
    response_path = mode_out / "pred.jsonl"
    seen = completed_responses(response_path, jobs, settings, questions)
    if replay:
        with response_path.open("a", encoding="utf-8") as stream:
            for key, row in replay.items():
                limit = generation_limit(settings, row["benchmark"])
                if row["finish_reason"] != "length" or row["response_tokens"] == limit:
                    saved = dict(row, reused_from_8k=True)
                    if key not in seen:
                        stream.write(json.dumps(saved, ensure_ascii=False)+"\n")
                        seen[key] = saved
                    elif seen[key] != saved:
                        raise ValueError(f"Reused response changed for {key}")
                elif key in seen:
                    n = row["response_tokens"]
                    if (seen[key].get("replayed_tokens") != n or
                            any(seen[key][field][:n] != row[field] for field in ("token_ids","exit_depths"))):
                        raise ValueError(f"Replayed prefix changed for {key}")
    pending = [key for key in jobs if key not in seen]
    print(f"{mode}: {len(seen)}/{len(jobs)} saved, {len(pending)} pending", flush=True)
    if not pending:
        return

    indices = select_gpus(args.gpus)
    if args.grow_to is not None and len(indices) > args.grow_to:
        raise ValueError("Initial GPU count exceeds --grow-to")
    with ExitStack() as locks:
        held = {}
        for index in sorted(indices, key=int):
            lock = locks.enter_context(Path(f"/tmp/rt-gpu-{index}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held[index] = lock
        gpus = require_idle_gpus(indices)
        with (mode_out / "runs_meta.jsonl").open("a", encoding="utf-8") as stream:
            record = dict(started_unix=time.time(), gpus=gpus, checkpoint=str(checkpoint), pending=len(pending))
            stream.write(json.dumps(record) + "\n")
        if mode == "p2":
            def claim_idle(count):
                return claim_extra_gpus(held, locks, count, mode_out)

            def release_idle(index):
                held.pop(index).close()

            eval_dyn_worker(jobs, questions, pending, response_path, gpus, settings, checkpoint,
                            tokenizer, settings["eager"], grow_to=args.grow_to,
                            claim_idle=claim_idle if args.grow_to else None,
                            release_idle=release_idle, replay=replay)
        else:
            with launch_vllm(args.vllm_bin, checkpoint, mode_out, settings, gpus) as (url, engine):
                asyncio.run(evaluate_api(jobs, questions, pending, response_path, url, engine, settings, len(gpus)))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Hugging Face Ouro checkpoint or its parent directory")
    parser.add_argument("--data", type=Path, default=ROOT / "data/benchmarks")
    parser.add_argument("--output", type=Path, required=True, help="Run directory. Reuse it to resume the same run.")
    parser.add_argument("--phase", choices=("all", "prepare", "infer", "score"), default="all",
                        help="Prepare, generate, and score by default. Score needs only saved run files.")
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(DATASETS), default=DEFAULT_BENCHMARKS,
                        help="The default suite excludes MATH-500.")
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES), default=tuple(MODES))
    parser.add_argument("--gpus", help="Comma-separated GPU indices or full UUIDs. Defaults to CUDA_VISIBLE_DEVICES or all GPUs.")
    parser.add_argument("--grow-to", type=int, help="Allow idle visible GPUs to join this dynamic run, up to this total.")
    parser.add_argument("--vllm-bin", type=Path, default=Path(os.environ.get("RT_VLLM_ENV") or (ROOT / "runtime_envs/vllm026")) / "bin/vllm")
    parser.add_argument("--seed", type=int, default=42, help="Root seed for all per-question rollout seeds")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--max-new-tokens", type=int, default=8192)
    limits.add_argument("--benchmark-limits", action="store_true",
                        help="Use 8192 new tokens for MATH-500 and HumanEval and 16384 for all other benchmarks.")
    parser.add_argument("--extend-from", type=Path,
                        help="Restore the decode histories in a previous 8K dynamic mode directory.")
    parser.add_argument("--dyn-threshold", type=float, default=0.1)
    parser.add_argument("--rlt-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--refresh-layer0-kv", action="store_true",
                        help="Refresh Layer 0 deep-plane K/V from post-Loop-1 hidden states on d=1 exits.")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA Graphs for both backends.")
    args = parser.parse_args()
    if args.extend_from and (not args.benchmark_limits or args.modes != ["p2"] or args.phase not in ("all", "infer")):
        parser.error("--extend-from requires dynamic inference with --benchmark-limits")
    if args.grow_to is not None and (args.grow_to < 1 or not args.gpus or args.modes != ["p2"]):
        parser.error("--grow-to requires a positive limit, explicit --gpus and only dynamic mode")
    if args.phase in {"all", "infer"} and args.checkpoint is None:
        parser.error("--checkpoint is required for inference")
    if args.max_new_tokens < 1 or not 0 <= args.dyn_threshold <= 1 or not 0 <= args.seed < (1 << 63):
        parser.error("Use a positive token budget, a threshold in [0, 1], and a nonnegative 63-bit seed")
    if len(set(args.modes)) != len(args.modes) or len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error("Benchmark and mode lists must not contain duplicates")
    return args


def main():
    args = arguments()
    out = args.output.resolve()
    if args.phase == "score" and not (out / "items.jsonl").is_file():
        raise FileNotFoundError(out / "items.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "score":
            questions = {q["id"]: q for q in read_jsonl(out / "items.jsonl")}
            sandbox = check_sandbox(questions)
            for mode in args.modes:
                score_mode(out / mode, questions, sandbox)
            return

        questions = prepare_questions(args.data, out, args.benchmarks)
        if args.phase == "prepare":
            return
        sandbox = check_sandbox(questions) if args.phase == "all" else None

        from transformers import AutoTokenizer

        checkpoint = args.checkpoint.resolve(strict=True)
        if (checkpoint / "huggingface/config.json").is_file():
            checkpoint = checkpoint / "huggingface"
        model_config, fingerprints = checkpoint_manifest(checkpoint)
        args.vllm_bin = args.vllm_bin.resolve()
        if any(mode != "p2" for mode in args.modes) and not os.access(args.vllm_bin, os.X_OK):
            raise FileNotFoundError(f"vLLM CLI is missing or not executable: {args.vllm_bin}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        for question in questions.values():
            question["encoded"] = prompt_ids(tokenizer, question)
        longest_prompt = max(len(q["encoded"]) for q in questions.values())
        if args.benchmark_limits:
            budgets = {name: BENCHMARK_LIMITS[name] for name in args.benchmarks}
            args.max_new_tokens = max(budgets.values())
        context = max(9216 if args.max_new_tokens == 8192 else 0, longest_prompt + args.max_new_tokens)
        if context > int(model_config["max_position_embeddings"]):
            raise ValueError(f"Required context {context} exceeds the Ouro checkpoint context limit")
        samples = {name: 4 if name in FOUR_SAMPLES else 1 for name in args.benchmarks}
        jobs = rollout_jobs(questions, samples, args.seed)
        common = dict(checkpoint_sha256=fingerprints, questions_sha256=file_digest(out / "items.jsonl"),
                      max_prompt_tokens=longest_prompt, max_model_len=context, max_new_tokens=args.max_new_tokens,
                      samples_by_benchmark=samples, base_seed=args.seed, seed_scheme=SAMPLE_SEED_SCHEME,
                      temperature=1.0, top_p=0.7, repetition_penalty=1.0,
                      repetition_detection=REPETITION_DETECTION, eager=args.eager, requests=len(jobs))
        if args.benchmark_limits:
            common["max_new_tokens_by_benchmark"] = budgets
        for mode in args.modes:
            ragged = mode == "p2"
            settings = dict(common, max_loops=MODES[mode], dtype=args.rlt_dtype if ragged else "bfloat16",
                            inference_backend="vllm-rlt" if ragged else "vllm",
                            attention_backend="triton" if ragged else "FLASHINFER",
                            exit_threshold=args.dyn_threshold if ragged else None)
            if ragged and args.refresh_layer0_kv:
                settings["refresh_layer0_kv"] = True
            folder = out / mode
            folder.mkdir(exist_ok=True)
            infer_mode(args, mode, folder, questions, jobs, settings, checkpoint, tokenizer)
            if args.phase == "all":
                score_mode(folder, questions, sandbox)


if __name__ == "__main__":
    main()
