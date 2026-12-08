"""Screen a fixed ordered shard of DAPO questions through one vLLM engine."""

import argparse
from contextlib import nullcontext
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ep_loop.data import normalize_record, prompt_ids, read_jsonl
from ep_loop.teacher_screening import (
    PROMPT_LIMIT,
    SEEDS,
    VLLM_VERSION,
    read_responses,
    screen_candidates,
    teacher_actor,
    teacher_passes,
)


def load_candidates(source, manifest):
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    expected = {row['id']: row for row in manifest}
    hashes = {row['problem_sha256'] for row in manifest}
    if not manifest or len(expected) != len(manifest) or len(hashes) != len(manifest):
        raise ValueError('The shard must have unique DAPO IDs and prompt hashes')
    ids = pa.array(list(expected))
    found = {}
    columns = ['prompt', 'reward_model', 'extra_info']
    for batch in ParquetFile(source).iter_batches(batch_size=8192, columns=columns):
        source_ids = pc.struct_field(batch.column('extra_info'), 'index')
        for raw in batch.filter(pc.is_in(source_ids, value_set=ids)).to_pylist():
            row = normalize_record(raw)
            ident = row['id']
            if (row['problem_sha256'], row['answer']) != (
                    expected[ident]['problem_sha256'], expected[ident]['answer']):
                raise ValueError(f'DAPO data does not match the manifest for {ident}')
            found[ident] = row
    if missing := expected.keys() - found.keys():
        raise ValueError(f'{len(missing)} manifest IDs were missing in DAPO')
    return [found[row['id']] for row in manifest]


def write_pool(path, records):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--engine-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--check', action='store_true', help='Validate the shard, tokenizer and engine version')
    args = parser.parse_args()

    from transformers import AutoTokenizer

    records = load_candidates(args.source, read_jsonl(args.manifest))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    inputs = [(row, prompt_ids(tokenizer, row, True, True)) for row in records]
    if any(not 0 < len(ids) <= PROMPT_LIMIT for _, ids in inputs):
        raise ValueError('The shard contains a prompt outside the screening length limit')
    version = subprocess.check_output([str(args.engine_python), '-I', '-c',
        'from importlib.metadata import version; print(version("vllm"))'], text=True).strip()
    if version != VLLM_VERSION:
        raise RuntimeError(f'Expected vLLM {VLLM_VERSION}, found {version}')
    if args.check:
        print(json.dumps(dict(candidates=len(records), requests=len(records) * len(SEEDS), vllm=version)))
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'teacher_responses.jsonl').open('a+b') as stream:
        flock(stream.fileno(), LOCK_EX | LOCK_NB)
        stream.seek(0)
        completed = read_responses(stream)
        expected = {(row['id'], sample) for row in records for sample in range(len(SEEDS))}
        if completed.keys() - expected:
            raise ValueError('The response log contains samples outside this shard')
        pending = len(expected) - len(completed)
        print(f'{len(records)} candidates, {pending} pending teacher responses', flush=True)
        engine = (teacher_actor(args.model, args.gpu, args.output / 'screen.engine.log', args.engine_python)
                  if pending else nullcontext())
        with engine as actor:
            screen_candidates(actor, tokenizer, inputs, stream, completed)
        pools = {
            'train': [row for row in records if teacher_passes(row, completed)],
            'short_train': [row for row in records if teacher_passes(row, completed, 4096)],
            'short_train_8k': [row for row in records if teacher_passes(row, completed, 8192)],
        }
        for name, rows in pools.items():
            write_pool(args.output / f'{name}.jsonl', rows)
        print(json.dumps({name: len(rows) for name, rows in pools.items()}), flush=True)


if __name__ == '__main__':
    main()
