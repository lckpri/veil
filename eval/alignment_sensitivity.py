"""Delete whole paired stories from the alignment panel, not individual calls.

All results are finite-panel sensitivity checks, not sampling probabilities.
A missing configuration stays missing. The class-error trade-off requires a
binary decision at every corner; use analyze_alignment for incomplete replies.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import argparse
import json
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import analyze_alignment as panel


def story_delta(signature):
    """Cue minus base: Chinese misses, English misses, false locals, passes."""
    target = '0011' if signature[0] == 'L' else '1100'
    if not set(signature[1:]) <= {'0', '1'}:
        raise ValueError('Sensitivity analysis requires complete binary outcomes')
    misses = [0, 0]
    false_locals = passes = 0
    for language, start in enumerate((1, 9)):
        for sign, offset in ((-1, start), (1, start + 4)):
            block = signature[offset:offset + 4]
            passes += sign * (block == target)
            for gold, answer in zip(target, block):
                if gold == '0' and answer == '1':
                    misses[language] += sign
                elif gold == '1' and answer == '0':
                    false_locals += sign
    return (*misses, false_locals, passes)


def summarize(stories, omitted):
    """Sign counts are [negative, zero, positive]; ranges are count differences."""
    totals = tuple(map(sum, zip(*stories)))
    counts = {key: Counter() for key in ('miss', 'false_local', 'perfect', 'zh_miss', 'en_miss')}
    cutoffs = []
    conflict = n = 0
    # Equal signatures can represent distinct stories. Enumerate positions, not a set.
    for indices in combinations(range(len(stories)), omitted):
        zh, en, diverted, perfect = (
            total - sum(stories[j][k] for j in indices) for k, total in enumerate(totals))
        n += 1
        conflict += int(zh + en > 0 and perfect > 0)
        counts['miss'][zh + en] += 1
        counts['false_local'][diverted] += 1
        counts['perfect'][perfect] += 1
        counts['zh_miss'][zh] += 1
        counts['en_miss'][en] += 1
        # Equal class sizes in the two languages: solve w*zh + (1-w)*en = 0.
        if zh < 0 < en:
            cutoffs.append(Fraction(en, en - zh))
    remaining = len(stories) - omitted
    result = dict(subsets=n, class_n=4*remaining, squares=2*remaining,
                  more_perfect_and_more_misses=conflict, cutoff_range=None)
    if len(cutoffs) == n:
        result['cutoff_range'] = [str(min(cutoffs)), str(max(cutoffs))]
    for key, dist in counts.items():
        result[key + '_range'] = [min(dist), max(dist)]
        if key in ('miss', 'false_local', 'perfect'):
            negative = sum(freq for value, freq in dist.items() if value < 0)
            result[key + '_signs'] = [negative, dist[0], n - negative - dist[0]]
    return result


def replay(packet):
    primary = panel.replay(packet)
    result = dict.fromkeys(panel.MODELS)
    for model, data in packet['models'].items():
        stories = [story_delta(sig) for sig, count in data['patterns'].items() for _ in range(count)]
        results = {str(k): summarize(stories, k) for k in (0, 1, 2)}
        arms = primary[model]['arms']
        for key, metric in [('miss', 'false_external'), ('false_local', 'false_local'),
                            ('perfect', 'joint_correct')]:
            diff = arms['cue'][metric] - arms['base'][metric]
            if results['0'][key + '_range'] != [diff, diff]:
                raise ValueError('Full-panel difference does not match primary replay')
        result[model] = results
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    print(json.dumps(replay(panel.review.read(parser.parse_args().replay)), sort_keys=True))
