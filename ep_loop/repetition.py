"""Shared stopping policy for sampled token streams."""

REPETITION_DETECTION = dict(min_count=8, min_pattern_size=1, max_pattern_size=64)
REPETITION_FINISH_REASON = 'repetition'


def has_repeating_suffix(token_ids):
    count = REPETITION_DETECTION['min_count']
    maximum = min(REPETITION_DETECTION['max_pattern_size'], len(token_ids) // count)
    for size in range(REPETITION_DETECTION['min_pattern_size'], maximum + 1):
        if token_ids[-1] == token_ids[-1 - size]:
            if token_ids[-size:] * count == token_ids[-size * count:]:
                return True
    return False


def first_repetition_start(token_ids):
    """Return the start of the earliest run containing eight complete copies."""
    import numpy as np

    count = REPETITION_DETECTION['min_count']
    maximum = min(REPETITION_DETECTION['max_pattern_size'], len(token_ids) // count)
    tokens = np.asarray(token_ids)
    earliest = len(tokens)
    for size in range(REPETITION_DETECTION['min_pattern_size'], maximum + 1):
        mismatches = np.flatnonzero(tokens[size:] != tokens[:-size])
        boundaries = np.concatenate(([-1], mismatches, [len(tokens) - size]))
        starts = boundaries[:-1][np.diff(boundaries) > (count - 1) * size] + 1
        if starts.size:
            earliest = min(earliest, int(starts[0]))
            if earliest == 0:
                break
    return earliest if earliest < len(tokens) else None


def vllm_repetition_detection():
    from vllm.sampling_params import RepetitionDetectionParams

    return RepetitionDetectionParams(**REPETITION_DETECTION)
