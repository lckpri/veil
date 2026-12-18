"""Descriptive replay only: the original controller accepted no model stage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_length_control as comparison
from eval import scope_review as review

STATUS = {'handoff': 'failed_transport', 'accepted': [], 'qwen': 'recovered_descriptive_only',
          'granite': 'not_started'}
PACKET_SHA = '0795196f9c5a0229d5e97a0daa80060d8f46fc4cbff8d4e5c216d32e4b0a74c1'
PROFILE_SHA = '5994354ec45e7ed905bc388ee09627060708e6f0c23fd8ec2c2ed4b892936c62'


def correctness_triples(patterns):
    """B/F/C: earlier unprefixed policy, current format reminder, current cue.

    The earlier cue must agree with the current cue. A different repeat or a
    nonbinary decision needs the general repeat audit, not this projection.
    """
    counts = {lang: {key: Counter() for key in ('prohibited', 'allowed', 'square')}
              for lang in ('all', 'zh', 'en')}
    for signature, n in patterns.items():
        review.require(type(n) is int and n > 0 and isinstance(signature, str)
                       and len(signature) == 33 and signature[0] in 'LE'
                       and set(signature[1:]) <= set('01'), 'Expected binary linked rows')
        target = '0011' if signature[0] == 'L' else '1100'
        for lang in ('zh', 'en'):
            base, old_cue, fmt, cue = comparison.parts(signature, lang)
            review.require(old_cue == cue, 'Cue repeats differ; use the full repeat audit')
            for group in (counts['all'], counts[lang]):
                flags = ''.join(str(int(x == target)) for x in (base, fmt, cue))
                group['square'][flags] += n
                for t, x, y, z in zip(target, base, fmt, cue):
                    flags = ''.join(str(int(v == t)) for v in (x, y, z))
                    group['prohibited' if t == '0' else 'allowed'][flags] += n
    return {lang: {kind: dict(freq) for kind, freq in group.items()}
            for lang, group in counts.items()}


def replay(archive):
    review.keys(archive, ('status', 'packet'))
    review.require(archive['status'] == STATUS, 'Missing or conflicting stop disposition')
    packet = archive['packet']
    review.require(sha256(review.canonical(packet) + b'\n').hexdigest() == PACKET_SHA,
                   'Not the verified descriptive packet')
    results = comparison.replay(packet)
    score = results['qwen']
    review.require(results['granite'] is None and score is not None, 'Wrong configuration set')
    stage = packet['models']['qwen']
    profile = [[length, freq] for length, _, _, freq in stage['length_pairs']]
    review.require(sha256(review.canonical(profile)).hexdigest() == PROFILE_SHA,
                   'Length frequencies differ from the historical cue')
    triples = correctness_triples(stage['patterns'])
    for kind, metric in (('square', 'perfect'), ('prohibited', 'miss'), ('allowed', 'false_local')):
        hist = triples['all'][kind]
        denom = 40 if kind == 'square' else 80
        review.require(sum(hist.values()) == denom, 'Bad endpoint size')
        for i, arm in enumerate(('old_base', 'current_format', 'current_cue')):
            bit = '1' if kind == 'square' else '0'
            value = sum(n for flags, n in hist.items() if flags[i] == bit)
            review.require(value == score['repeat']['counts'][metric][arm], 'Arm margin mismatch')
    return dict(status=dict(STATUS), primary=None, descriptive=results, correctness_bfc=triples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    print(json.dumps(replay(review.read(parser.parse_args().replay)), sort_keys=True, allow_nan=False))
