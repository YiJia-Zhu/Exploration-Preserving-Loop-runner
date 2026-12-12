"""Screen DAPO questions with the initial four-loop teacher and two-loop student."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ep_loop.config import load_config, validate_training_config
from ep_loop.data import canonical_hash, normalize_record, prepare_training_records, prompt_ids
from ep_loop.fastpath.actor import VllmActor
from ep_loop.inference import integer_answer, verify_integer_response
from ep_loop.observability import RunLogger, write_json
from ep_loop.reproducibility import SAMPLE_SEED_SCHEME, sample_seed
from scripts.evaluate_stage_distillation import evaluation_responses


def sample_dapo_candidates(config, tokenizer):
    """Sample distinct, length-valid DAPO prompts in a seeded random order."""
    from pyarrow.parquet import ParquetFile

    data, model = config['data'], config['model']
    count = config.get('screening', {}).get('candidate_questions')
    if type(count) is not int or count < 1:
        raise ValueError('screening.candidate_questions must be a positive integer')
    source = ROOT / data['train_path']
    unique, conflicts = {}, set()
    with ParquetFile(source) as parquet:
        source_count = parquet.metadata.num_rows
        if data['expected_examples'] is not None and source_count != data['expected_examples']:
            raise ValueError(f'Unexpected DAPO source row count: {source_count}')
        batches = parquet.iter_batches(batch_size=8192, columns=['prompt', 'reward_model'])
        rows = (row for batch in batches for row in batch.to_pylist())
        for index, row in enumerate(rows):
            key = tuple((message['role'], message['content']) for message in row['prompt'])
            if key not in unique:
                unique[key] = normalize_record(dict(row, id=str(index)), index)
            elif (row['reward_model'] or {}).get('ground_truth') != unique[key]['answer']:
                conflicts.add(key)

    candidates = [record for key, record in unique.items()
                  if key not in conflicts and integer_answer(record['answer']) is not None]
    random.Random(config['seed']).shuffle(candidates)
    selected, rejected_by_length = [], 0
    for record in candidates:
        ids = prompt_ids(tokenizer, record, model['enable_thinking'], model['repair_template_newlines'])
        if not 0 < len(ids) <= data['max_prompt_tokens']:
            rejected_by_length += 1
            continue
        selected.append(dict(record, input_ids=ids))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'Found only {len(selected)} length-valid DAPO questions for {count} screening candidates')
    report = dict(source_path=str(source), source_examples=source_count, unique_prompts=len(unique),
                  conflicting_prompts_dropped=len(conflicts), integer_prompts=len(candidates),
                  overlong_or_empty_prompts_skipped=rejected_by_length, candidate_questions=len(selected))
    return selected, report


def screen_model(config, tokenizer, records, loops, role, gpu, output, observer):
    settings = config['rollout']
    implementation = config['implementation']
    accepted_counts = Counter()
    jobs = [(record, draw, sample_seed(config['seed'], record['problem_sha256'], draw), record['input_ids'])
            for record in records for draw in range(4)]
    model_path = ROOT / config['model']['path']
    with (output / f'{role}_responses.jsonl').open('x', encoding='utf-8') as stream:
        with VllmActor(model_path, gpu, output / f'{role}.engine.log', loops=loops, policy='fixed',
                       max_model_len=config['data']['max_prompt_tokens'] + settings['max_new_tokens'],
                       memory_fraction=implementation['vllm_memory_fraction'],
                       python_bin=implementation['vllm_python_bin'],
                       attention_backend=implementation['vllm_attention_backend'],
                       max_num_seqs=implementation.get('vllm_max_num_seqs') or None) as actor:
            observer.event('screen_engine', echo=True, role=role, loops=loops, runtime=actor.runtime)
            for record, sample, seed, response in evaluation_responses(
                    actor, 'vllm', ('fixed', loops, 1.0), jobs, settings, observer):
                text = tokenizer.decode(response.token_ids)
                verdict = verify_integer_response(text, record['answer'], record['messages'])
                qualified = response.reached_eos and (
                    verdict['correct'] if role == 'teacher' else verdict['parsed_integer'] is not None
                )
                accepted_counts[record['id']] += qualified
                row = dict(id=record['id'], problem_sha256=record['problem_sha256'], sample=sample, seed=seed,
                           response_tokens=len(response.token_ids), reached_eos=response.reached_eos,
                           finish_reason=response.finish_reason,
                           qualified=qualified, text=text, **verdict)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
    return accepted_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--train-config', required=True, type=Path)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    config = validate_training_config(load_config(args.config))
    algorithm = config['algorithm']
    source_format = Path(config['data']['train_path']).suffix
    if (algorithm['student_policy'] != 'fixed' or algorithm['student_loops'] != 2
            or source_format not in {'.jsonl', '.parquet'}):
        parser.error('Use DAPO Parquet or candidate JSONL and the fixed two-loop fixed-distill config')

    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    from transformers import AutoTokenizer

    output = args.output.resolve()
    output.mkdir(parents=True)
    with RunLogger(output / 'events.jsonl', output / 'console.log', 'loopopd_screening') as observer:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / config['model']['path'], local_files_only=True)
        with observer.stage('screen_candidates', echo=True, seed=config['seed']):
            if source_format == '.parquet':
                records, report = sample_dapo_candidates(config, tokenizer)
            else:
                records, report = prepare_training_records(config, tokenizer, ROOT, observer=observer)
        if (len({r['problem_sha256'] for r in records}) != len(records)
                or any(integer_answer(r['answer']) is None for r in records)):
            raise ValueError('Screening requires unique questions with integer references')
        candidates = output / 'candidates.jsonl'
        with candidates.open('x', encoding='utf-8') as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        summary = dict(model_revision=config['model']['revision'], candidate_report=report,
                       candidate_questions=len(records), candidate_sha256=canonical_hash(records),
                       seed=config['seed'], sampling_seed_scheme=SAMPLE_SEED_SCHEME,
                       samples_per_question=4, max_prompt_tokens=config['data']['max_prompt_tokens'],
                       sampling={k: config['rollout'][k] for k in ('temperature', 'top_p', 'max_new_tokens')},
                       teacher_min_correct_eos=2, student_min_parseable_eos=2)
        write_json(output / 'plan.json', summary)
        with observer.stage('screen_teacher', echo=True, questions=len(records)):
            teacher = screen_model(config, tokenizer, records, 4, 'teacher', args.gpu, output, observer)
        teacher_pass = [record for record in records if teacher[record['id']] >= 2]
        student = {}
        if teacher_pass:
            with observer.stage('screen_student', echo=True, questions=len(teacher_pass)):
                student = screen_model(config, tokenizer, teacher_pass, 2, 'student', args.gpu, output, observer)
        kept = [record for record in teacher_pass if student[record['id']] >= 2]
        summary.update(teacher_accepted=len(teacher_pass), accepted=len(kept),
                       teacher_correct_eos_counts=dict(teacher), student_parseable_eos_counts=dict(student))
        write_json(output / 'summary.json', summary)
        observer.event('screen_result', echo=True, teacher_accepted=len(teacher_pass), accepted=len(kept))
        if len(kept) < config['rollout']['prompts_per_batch']:
            raise ValueError('The screened pool is smaller than one training batch')
        pool = output / 'train.jsonl'
        with pool.open('x', encoding='utf-8') as stream:
            for record in kept:
                row = {key: record[key] for key in ('id', 'messages', 'answer', 'problem_sha256')}
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        config['data'].update(train_path=str(pool), expected_examples=len(kept),
                              screening_summary=str(output / 'summary.json'))
        write_json(args.train_config, config)


if __name__ == '__main__':
    main()
