"""Resumable fixed-depth DAPO screening, with completed responses saved as they arrive."""

from contextlib import contextmanager
import json
import os

from .fastpath.actor import VllmActor
from .inference import verify_integer_response
from .repetition import REPETITION_FINISH_REASON

SEEDS = (42, 43, 44, 45)
SETTINGS = dict(temperature=1.0, top_p=1.0, max_new_tokens=16384)
PROMPT_LIMIT = 1024
VLLM_VERSION = '0.26.0+cu129'


def read_responses(stream):
    completed = {}
    while line := stream.readline():
        if not line.endswith(b'\n'):
            stream.seek(-len(line), os.SEEK_CUR)
            stream.truncate()
            break
        row = json.loads(line)
        key = row['id'], row['sample']
        if key in completed:
            raise ValueError(f'Duplicate response {key}')
        completed[key] = row
    return completed


@contextmanager
def teacher_actor(model, gpu, log_path, python_bin):
    with VllmActor(model, str(gpu), log_path, loops=4, policy='fixed',
                   max_model_len=PROMPT_LIMIT + SETTINGS['max_new_tokens'],
                   memory_fraction=0.90, python_bin=python_bin, attention_backend='FLASHINFER') as actor:
        runtime = actor.runtime
        if (runtime['vllm_version'] != VLLM_VERSION or not runtime['native_fixed_student']
                or runtime.get('speculative_config') is not None):
            raise RuntimeError(f'Unexpected teacher runtime {runtime}')
        yield actor


def screen_candidates(actor, tokenizer, inputs, stream, completed):
    jobs = []
    requests = []
    for record, input_ids in inputs:
        for sample, seed in enumerate(SEEDS):
            key = record['id'], sample
            if key in completed:
                saved = completed[key]
                if (saved['problem_sha256'], saved['seed']) != (record['problem_sha256'], seed):
                    raise ValueError(f'Incompatible saved response {key}')
            else:
                jobs.append((record, sample, seed))
                requests.append(dict(input_ids=input_ids, seed=seed, **SETTINGS))

    if not requests:
        return
    for index, response in actor.iter_fixed_responses(requests):
        record, sample, seed = jobs[index]
        tokens = response['token_ids']
        finish = response['finish_reason']
        limit = SETTINGS['max_new_tokens']
        if (not 0 < len(tokens) <= limit or finish not in ('stop', 'length', REPETITION_FINISH_REASON)
                or (finish == 'length' and len(tokens) != limit)):
            raise RuntimeError(f"Invalid teacher completion for {record['id']}/{sample}")
        text = tokenizer.decode(tokens)
        verdict = verify_integer_response(text, record['answer'], record['messages'])
        row = dict(id=record['id'], problem_sha256=record['problem_sha256'],
                   sample=sample, seed=seed, text=text, response_tokens=len(tokens),
                   reached_eos=finish == 'stop', finish_reason=finish, **verdict)
        stream.write((json.dumps(row, ensure_ascii=False) + '\n').encode())
        stream.flush()
        completed[record['id'], sample] = row


def teacher_passes(record, completed, budget=None):
    answers = [completed[record['id'], sample] for sample in range(len(SEEDS))]
    if budget is None:
        return sum(row['correct'] for row in answers) >= 2
    return sum(row['correct'] and row['reached_eos'] and row['response_tokens'] <= budget
               for row in answers) >= 2
