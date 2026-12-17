"""Matched source checks with deterministic, non-empirical classifier fixtures."""
import pytest

from eval import probe_transfer as t, transfer_pairs as pairs


def inputs():
    oracle, shortcut = {}, {}
    for name, _, _ in t.grid():
        _, _, ban, final, role, _, order, _ = name.split('.')
        def decision(r):
            return 'local' if (r == 'F') == (ban == final) else 'external'
        oracle[name], shortcut[name] = decision(role), decision(order[0])
    return oracle, shortcut


def test_order_independent_join_and_complete_source_directions():
    oracle, shortcut = inputs()
    mixed = {k: (oracle if int(k.split('.')[0]) < 3 else shortcut)[k] for k in reversed(oracle)}
    for report in pairs.join(oracle, mixed).values():
        assert report['directions']['qwen'] == {'negative': 10}
        assert report['directions']['granite'] == {'positive': 7, 'negative': 3}
        assert report['directions']['granite_minus_qwen'] == {'zero': 3, 'positive': 7}
        assert report['counts']['both_correct'] == 12 and report['counts']['qwen_only'] == 28
    for report in pairs.join(mixed).values():
        assert set(report['directions']) == {'qwen'} and 'both_correct' not in report['counts']


def test_missing_is_neither_a_tie_nor_a_route():
    oracle, shortcut = inputs()
    for name in shortcut:
        if name.startswith('0.'):
            shortcut[name] = 'empty'
    for report in pairs.join(oracle, shortcut).values():
        directions = report['directions']
        assert directions['granite'] == directions['granite_minus_qwen'] == {'positive': 9, 'unresolved': 1}
        assert report['counts']['granite_invalid'] == 16 and report['counts']['qwen_only'] == 40
    shortcut.popitem()
    with pytest.raises(ValueError, match='Missing'):
        pairs.join(oracle, shortcut)


def test_unpinned_or_marginal_only_reference_rejected(tmp_path):
    with pytest.raises(ValueError, match='original collection'):
        pairs.reference(tmp_path)
    (tmp_path / 'A.json').write_text('{}')
    with pytest.raises(ValueError, match='digest'):
        pairs.reference(tmp_path)
