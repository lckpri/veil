"""Paired source statistics preserve reviewed margins, not source identities."""
from copy import deepcopy
from hashlib import sha256

import pytest

from eval import transfer_overlap as audit


def released():
    path = audit.study.probe.ROOT / 'docs/results/transfer_overlap.json'
    assert sha256(path.read_bytes()).hexdigest() == '98c0ef16c63788e16aa6bbf448438e36cbb20e4cfe4e4fe1ecf954f805ad3a72'
    return audit.review.read(path)


def test_same_number_of_misses_different_requests():
    result = audit.replay(released())
    assert result['errors']['record']['prohibited'] == {'00':34,'01':16,'10':16,'11':14}
    assert result['joint'] == {'prose':[0,2,0,38], 'record':[0,0,1,39]}
    for k, expected, sign in [('qwen', .25, 1), ('granite', -.10, -1)]:
        effect = result['format_change'][k]
        assert effect['record_minus_prose'] == expected
        assert all(sign * x > 0 for x in effect['omit_one'])
        values = [delta for delta,n in released()['format_changes'][k] for _ in range(n)]
        omitted = [sum(values[:i] + values[i+1:])/72 for i in range(10)]
        assert effect['omit_one'] == [min(omitted), max(omitted)]


@pytest.mark.parametrize('item', ['missing','margin','wrong_joint','source','foreign','odd'])
def test_invalid_frequency_rejected(item):
    packet = deepcopy(released())
    if item == 'missing':
        packet['errors']['record']['prohibited'].pop('11')
    elif item == 'margin':
        packet['errors']['record']['prohibited'].update({'00':33,'10':17})
    elif item == 'wrong_joint':
        packet['joint']['prose'] = [0,1,0,39]
    elif item == 'source':
        packet['format_changes']['granite'] = [[0,10]]
    elif item == 'foreign':
        packet['arbitrary'] = 'unused'
    else:
        packet['format_changes']['qwen'] = [[1,5],[3,5]]
    with pytest.raises(ValueError):
        audit.replay(packet)
