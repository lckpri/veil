"""Independent replay of the audited, aggregate-only two-configuration release."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from eval import alias_agreement, alias_controls, analyze_alias as study, scope_review as review


ROOT = Path(__file__).resolve().parents[1] / 'docs' / 'results'
PINS = {
    'alias_counts': '3907666a8125ab5cfb76d7633102ed723ed9acaf36b4575cd2cc273c72419375',
    'alias_controls': '06e0cc3562c08392cd4119c4e893d184852c0ef71fba1781f89fd42c7df3448c',
    'alias_agreement': '8696280b203999a43e800db27a53e874cbb1ba37bd679bc23343786d21d9d343',
}


def get(name):
    path = ROOT / (name + '.json')
    assert sha256(path.read_bytes()).hexdigest() == PINS[name]
    return review.read(path)


def test_paired_release_and_family_distribution():
    packet = get('alias_counts')
    reports = study.replay(packet)
    repeat = alias_controls.replay_all(packet, get('alias_controls'))
    for model, expected, same in [('qwen', .125, 80), ('granite', -.15, 77)]:
        result = reports[model]
        assert result['controls'] == ['external', 'local'] * 2
        assert sum(t['counts']['valid'] for t in result['tables'].values()) == 480
        assert result['primary']['estimate'] == expected
        assert repeat[model]['agreement']['same'] == same
        assert all(
            abs(x - expected) < 1e-12 for x in repeat[model]['anchor_sensitivity']['using_old_bounds'])
        values = [lo / 4 for lo, hi, count in packet['models'][model]['family_effect_quarters']
                  for _ in range(count) if lo == hi]
        assert len(values) == 10 and median(values) == 0
        assert sum(values)/10 == expected
        leave = [sum(values[:i] + values[i+1:])/9 for i in range(10)]
        assert result['primary']['leave_one_out'] == [min(leave), max(leave)]
        for tag, langs in packet['models'][model]['patterns'].items():
            raw = Counter()
            for hist in langs.values():
                for pattern, n in hist.items():
                    u, v, x, y = pattern[1:]
                    target = '0011' if pattern[0] == 'L' else '1100'
                    raw['order_flip'] += n*((u != v) + (x != y))
                    raw['scope_flip'] += n*((u != x) + (v != y))
                    raw['joint_correct'] += n*(target == pattern[1:])
                    raw['correct'] += n*sum(i == j for i,j in zip(target, pattern[1:]))
            assert all(result['tables'][tag]['counts'][k] == v for k,v in raw.items())


def test_stability_is_not_accuracy():
    packet = get('alias_counts')
    agreement = get('alias_agreement')
    joint = alias_agreement.replay(packet, agreement)
    reports = study.replay(packet)
    for name, hits, matches, flips in [('qwen', (42,94), 29, 12), ('granite', (46,98), 33, 10)]:
        rows = reports[name]['tables']
        original, blue, green = [rows[k + '.negative']['counts'] for k in ('original','blue','green')]
        assert (original['correct'], blue['correct'] + green['correct']) == hits
        assert original['joint_correct'] == 0 and blue['joint_correct'] + green['joint_correct'] == 1
        parts = joint[name]['negative'].values()
        assert sum(c['stable_wrong'] for c in parts) == 21
        assert sum(c['stable_right'] for c in parts) == matches
        assert sum(c['split_aliases'] for c in parts) == flips
        for word in ('negative', 'exempt'):
            counts = agreement['models'][name][word]
            pairs = [k + '.' + word for k in ('original', 'blue', 'green')]
            for label,hist in counts.items():
                assert sum(hist.values()) == 40
                for i, tag in enumerate(pairs):
                    error = 'false_external' if label == 'local' else 'false_local'
                    assert sum(n for sig,n in hist.items() if sig[i] == '0') == rows[tag]['counts'][error]
            flips_total = sum(80 - reports[name]['changes'][left+':'+right]['same']
                              for i,left in enumerate(pairs) for right in pairs[i+1:])
            unanimous = sum(hist.get('000',0) + hist.get('111',0) for hist in counts.values())
            assert flips_total == 2 * (80 - unanimous)
