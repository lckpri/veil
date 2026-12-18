"""Label-blind check decisions against an independent correctness oracle."""
from itertools import product

import pytest

from eval import alignment_checks as checks


def test_all_partial_squares():
    # The decision rule never sees correctness. Independently enumerate all
    # valid/invalid cases by requiring a constant error bit on the touched set.
    for first, letters in product('LE', product('012', repeat=4)):
        code = ''.join(letters)
        gold = '0011' if first == 'L' else '1100'
        flags = [None if c == '2' else c == t for c, t in zip(code, gold)]
        table = checks.profile([(first, code)])
        for name, values in table.items():
            for i in range(4):
                subset = {'none': [i], 'order': [i, i ^ 1], 'scope': [i, i ^ 2],
                          'both': [j for j in range(4) if j != 3-i], 'square': range(4)}[name]
                matched = {flags[j] for j in subset} in ({True}, {False})
                assert checks.keeps(code, i, name) == matched
            assert all(sum(row.values()) == 2 for row in values.values())
        for name in ('scope', 'square'):
            assert table[name]['prohibited'] == table[name]['allowed']


def test_perfect_inversion_and_omitted_corner():
    for first, inverse in [('L', '1100'), ('E', '0011')]:
        for row in checks.profile([(first, inverse)]).values():
            for result in row.values():
                assert result == {'correct': 0, 'wrong': 2, 'review': 0}
    for invalid in '2345678':
        rows = checks.profile([('L', '110'+invalid)])
        assert rows['both']['prohibited']['wrong'] == 1
        assert rows['both']['allowed']['wrong'] == 0
        assert all(group['review'] == 2 for group in rows['square'].values())


def test_block_order_and_counts():
    hist = {'E0011110001011010': 3, 'L0000111122220001': 1}
    assert list(checks.blocks(hist, 'base')) == [('E', '0011')]*3 + [('E', '0101')]*3 + [
        ('L', '0000'), ('L', '2222')]
    assert list(checks.blocks(hist, 'cue')) == [('E', '1100')]*3 + [('E', '1010')]*3 + [
        ('L', '1111'), ('L', '0001')]


@pytest.mark.parametrize('sample', [[], [('X', '0011')], [('L', '00')], [('E', '0009')]])
def test_no_implicit_decisions(sample):
    with pytest.raises(ValueError):
        checks.profile(sample)
