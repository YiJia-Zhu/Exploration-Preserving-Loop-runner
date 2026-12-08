import io
import json
from types import SimpleNamespace

from ep_loop.fastpath.actor import VllmActor
from ep_loop.teacher_screening import read_responses, screen_candidates, teacher_passes


def test_stream_persists_out_of_order_completions_and_resumes(tmp_path):
    records = [(dict(id=str(i), messages=[], answer=str(i), problem_sha256=f'hash-{i}'), [i])
               for i in (1, 2)]
    tokenizer = SimpleNamespace(decode=lambda tokens: rf'\boxed{{{tokens[0]}}}')
    output = tmp_path / 'responses.jsonl'

    def interrupted(requests):
        assert len(requests) == 8
        yield 7, dict(token_ids=[2], finish_reason='repetition')
        assert json.loads(output.read_text())['sample'] == 3
        raise InterruptedError

    with output.open('a+b') as stream:
        try:
            screen_candidates(SimpleNamespace(iter_fixed_responses=interrupted), tokenizer, records, stream, {})
        except InterruptedError:
            pass
        else:
            raise AssertionError('Expected an interrupted engine stream')
        stream.write(b'{"unfinished":')

    def resume(requests):
        assert len(requests) == 7
        assert {(row['input_ids'][0], row['seed']) for row in requests} == {
            (i, seed) for i in (1, 2) for seed in range(42, 46)
        } - {(2, 45)}
        for index, request in reversed(list(enumerate(requests))):
            finish = 'stop' if request['seed'] == 42 else 'repetition'
            yield index, dict(token_ids=request['input_ids'], finish_reason=finish)

    with output.open('a+b') as stream:
        stream.seek(0)
        completed = read_responses(stream)
        screen_candidates(SimpleNamespace(iter_fixed_responses=resume), tokenizer, records, stream, completed)
    assert len(output.read_text().splitlines()) == 8
    assert teacher_passes(records[1][0], completed)
    assert not teacher_passes(records[1][0], completed, 8192)


def test_actor_fixed_stream_accepts_out_of_order_response_indices():
    actor = VllmActor.__new__(VllmActor)
    actor.process = SimpleNamespace(stdin=io.StringIO())
    actor._read = iter([
        dict(ok=True, index=1, response={'token_ids': [2]}),
        dict(ok=True, index=0, response={'token_ids': [1]}),
        dict(ok=True, done=True),
    ]).__next__
    requests = [dict(input_ids=[1]), dict(input_ids=[2])]
    assert list(actor.iter_fixed_responses(requests)) == [
        (1, {'token_ids': [2]}), (0, {'token_ids': [1]})
    ]
    assert json.loads(actor.process.stdin.getvalue()) == dict(op='generate_fixed_stream', requests=requests, logprobs=None)
