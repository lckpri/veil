from itertools import product

import pytest

from eval import analyze_corners as audit


def test_exhaustive_omissions_and_wrong_directions():
    for prefix, expected in [('L','0011'), ('E','1100')]:
        for values in product('01', repeat=4):
            wrong = {j for j, (x,y) in enumerate(zip(values, expected)) if x != y}
            counts = audit.count({prefix + ''.join(values): 3})
            assert counts['four_pass'] == 3 * (not wrong)
            for j, name in enumerate(audit.CORNERS):
                assert counts['hidden_failures'][name] == 3 * (wrong == {j})
                assert counts['three_pass'][name] == 3 * (wrong <= {j})
    for bad in [{}, {'E0002':1}, {'L0000':True}, {'E1111':0}, {'Z1010':3}]:
        with pytest.raises(ValueError):
            audit.count(bad)


def test_omitted_corner_is_not_an_independent_trial():
    report = audit.analyze()
    for view, expected in [('record', (2,47,[8,32,12,3])), ('prose', (5,54,[11,29,29,5]))]:
        row = report['full_qwen'][view]
        assert row['squares'] == 160
        assert (row['four_pass'], row['correct_cells'][3], list(row['three_pass'].values())) == expected
        for source in report.values():
            counts = source[view]
            assert sum(counts['hidden_failures'].values()) == counts['correct_cells'][3]
