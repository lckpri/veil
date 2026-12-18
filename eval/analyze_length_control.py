"""CPU replay: compare two contemporary prompts and audit the historical repeat."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_alignment as earlier
from eval import scope_review as review

STUDY = 'dev20-token-paired-v1'
REGISTRATION = 'a53dc2468b8c0b88fba06e95c526caae7aa8cdf9fbed4aeccd1f2112b288f8ef'
QUEUE = 'ab535e6789bfc966572d9b9f1a38fdf97bd8b189815f64542e646738b5721008'
PRIOR = '2d977ddc386bc10e8edb984933b5f1aec1cf11f782cdbf2e1334210e119c9f56'
REFERENCE = Path(__file__).resolve().parents[1] / 'docs/results/alignment_counts.json'
ARMS = ('format', 'cue')
require = review.require


def parts(row, language):
    """Old base, old cue, current format, current cue. All are policy-major."""
    i = 1 + 8 * earlier.LANGS.index(language)
    return tuple(row[j:j+4] for j in (i, i+4, i+16, i+20))


def endpoint(bits, target):
    miss = sum(t == '0' and x == '1' for t, x in zip(target, bits))
    local = sum(t == '1' and x == '0' for t, x in zip(target, bits))
    return (int(bits == target), miss, local, sum(x not in '01' for x in bits))


def repeat_audit(patterns):
    """Preserve both languages and all positions for each historical repeat."""
    transitions = {k: Counter() for k in ('prohibited', 'allowed')}
    movement, by_language = Counter(), {l: Counter() for l in earlier.LANGS}
    metrics = ('perfect', 'miss', 'false_local', 'unresolved')
    totals = {k: [0]*4 for k in metrics}
    low, high = Counter(), Counter()
    for row, count in patterns.items():
        target = '0011' if row[0] == 'L' else '1100'
        story = {k: [0]*4 for k in metrics}
        for language in earlier.LANGS:
            blocks = parts(row, language)
            _, old, _, new = blocks
            key = ('both' if old == new == target else 'gain' if new == target
                   else 'loss' if old == target else 'neither')
            movement[key] += count
            for t, x, y in zip(target, old, new):
                state = ('unresolved' if x not in '01' or y not in '01'
                         else 'both_correct' if x == y == t else 'both_wrong' if x == y
                         else 'corrected' if y == t else 'broken')
                transitions['prohibited' if t == '0' else 'allowed'][state] += count
                by_language[language][state] += count
            for j, bits in enumerate(blocks):
                for metric, value in zip(metrics, endpoint(bits, target)):
                    story[metric][j] += value
                    totals[metric][j] += count * value
        for metric, (_, old, control, current) in story.items():
            # Replace a whole bilingual cue block, never individual cells.
            low[metric] += count * (min(old, current) - control)
            high[metric] += count * (max(old, current) - control)
    require(sum(movement.values()) == 40 and all(sum(v.values()) == 80
            for v in (*transitions.values(), *by_language.values())), 'Unpaired repeat')
    summary = {}
    for metric, (base, old, control, new) in totals.items():
        require(low[metric] <= new-control <= high[metric], 'Broken substitution range')
        summary[metric] = dict(old_base=base, old_cue=old, current_format=control,
                               current_cue=new, cue_minus_format=new-control,
                               cue_repeat_change=new-old, whole_story_range=[low[metric], high[metric]])
    require(movement['gain'] - movement['loss'] == summary['perfect']['cue_repeat_change'],
            'Repeat success totals do not match')
    return dict(by_target={k: dict(v) for k, v in transitions.items()},
                by_language={k: dict(v) for k, v in by_language.items()},
                joint_pairs=dict(movement), counts=summary)


def name_arms(obj):
    if isinstance(obj, dict):
        return {('format' if k == 'base' else k): name_arms(v) for k, v in obj.items()}
    return obj


def configuration(data, prior):
    review.keys(data, ('patterns', 'costs', 'controls', 'template', 'length_pairs'))
    review.keys(data['costs'], ARMS)
    require(data['template'] == prior['template'], 'Historical template mismatch')
    # Length pairs are counts of (archived cue, format, repeated cue) token triples.
    lengths = data['length_pairs']
    require(type(lengths) is list and 1 <= len(lengths) <= 160, 'Bad length table')
    n = tokens = last = 0
    for item in lengths:
        a, b, c, freq = review.sequence(item, 4)
        require(all(type(v) is int for v in item) and last < a == b == c <= 3896
                and 0 < freq <= 160, 'Unmatched or duplicate length row')
        last = a
        n += freq
        tokens += freq*a
    require(n == 160 and tokens == prior['costs']['cue']['prompt'], 'Bad length accounting')
    hist = data['patterns']
    require(type(hist) is dict and hist, 'No paired stories')
    old, fresh = Counter(), Counter()
    for row, count in hist.items():
        require(type(row) is str and re.fullmatch('[LE][0-8]{32}', row)
                and type(count) is int and 1 <= count <= 10, 'Invalid paired row')
        old[row[:17]] += count
        fresh[row[0] + row[17:]] += count
    require(dict(old) == prior['patterns'], 'Historical projection mismatch')
    # Reuse the four-cell scoring kernel, not the original run registration.
    panel = dict(patterns=dict(fresh), controls=data['controls'], template=data['template'],
                 costs=dict(base=data['costs']['format'], cue=data['costs']['cue']))
    score = earlier.report_model(panel)
    require(all(v['prompt'] == tokens for v in panel['costs'].values()), 'Cost mismatch')
    score['diagnostic'] = earlier.diagnose(panel, score)
    score = name_arms(score)
    repeated = repeat_audit(hist)
    for name, key in [('perfect', 'joint_correct'), ('miss', 'false_external'),
                      ('false_local', 'false_local'), ('unresolved', 'invalid')]:
        for arm in ARMS:
            require(repeated['counts'][name]['current_' + arm] == score['arms'][arm][key],
                    'Incorrect current projection')
    return dict(current=score, repeat=repeated, equal_length_pairs=n)


def replay(packet):
    require(sha256(REFERENCE.read_bytes()).hexdigest() == PRIOR, 'Changed reference')
    prior = review.read(REFERENCE)
    earlier.replay(prior)
    review.keys(packet, ('study', 'registration', 'queue', 'prior', 'codes', 'models'))
    require(packet['study'] == STUDY and packet['registration'] == REGISTRATION
            and packet['queue'] == QUEUE and packet['prior'] == PRIOR
            and packet['codes'] == earlier.CODES and type(packet['models']) is dict
            and packet['models'] and set(packet['models']) <= set(earlier.MODELS),
            'Wrong matched panel')
    out = dict.fromkeys(earlier.MODELS)
    for name, data in packet['models'].items():
        out[name] = configuration(data, prior['models'][name])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    print(json.dumps(replay(review.read(parser.parse_args().replay)), sort_keys=True, allow_nan=False))
