"""Original-input tests on synthetic decisions. No inference or private records."""
from collections import Counter
from copy import deepcopy
import pytest

from eval import analyze_alias as a, alias_controls as controls


def grid():
    before = {k: 'local' for k, _, _ in a.design.base.grid()}
    after = {k: 'external' for k, _, _ in a.design.jobs()}
    return before, after


def marginals(hist):
    result = {}
    for lang, patterns in hist.items():
        counts = Counter()
        for pattern, n in patterns.items():
            counts[pattern[0] + pattern[5:]] += n
        result[lang] = dict(counts)
    return {'patterns': {'original.negative': result}}


def test_historical_join_uses_literal_parent_and_counts_invalid():
    before, after = grid()
    for key in list(a.anchors())[:3]:
        after[key] = 'empty'
    joint = controls.signatures(before, after)
    report = controls.replay(joint, marginals(joint))
    assert report['agreement']['unresolved'] == 3
    assert report['agreement']['to_external'] == 77
    assert report['historical']['false_local'] == 40
    assert report['historical']['false_external'] == 0
    assert report['agreement']['changed_squares'] == 20
    before.popitem()
    with pytest.raises(ValueError):
        controls.signatures(before, after)


def test_historical_join_recovers_the_anchor_labels_not_all_scope_cells():
    before, after = grid()
    for key, parent in a.anchors().items():
        _, _, ban, final, role, *_ = parent.split('.')
        before[parent] = 'local' if (role == 'F') == (ban == final) else 'external'
        after[key] = before[parent]
    joint = controls.signatures(before, after)
    report = controls.replay(joint, marginals(joint))
    assert report['agreement']['same'] == 80
    assert report['historical']['joint_correct'] == 20
    assert report['historical']['order_flip'] == 0
    assert report['historical']['scope_flip'] == 40
    for lang in a.LANGS:
        modified = deepcopy(joint)
        key = next(iter(modified[lang]))
        modified[lang][key] -= 1
        with pytest.raises(ValueError):
            controls.replay(modified, marginals(joint))


def test_substitute_raw_rejected(tmp_path):
    for k in ('smoke', 'grid'):
        (tmp_path/k).mkdir()
        (tmp_path/k/'complete.json').write_text('{}')
    for model in ('qwen', 'granite', 'other'):
        with pytest.raises(ValueError):
            controls.historical(model, tmp_path)


def test_control_cli_fresh_export_and_binding_to_reviewed_run(tmp_path, monkeypatch, capsys):
    import json
    import sys
    before, after = grid()
    sample = dict(config='qwen', registration=a.REG, template='2'*64, sampled_process_mib=6000,
                  controls=[[name, 'local', 400, 20, 300.] for name, *_ in a.design.base.controls()],
                  records=[[name, after[name], 400, 18, 300.] for name, *_ in a.design.jobs()],
                  resources=dict(samples=971, min_free_mib=5800, max_temperature_c=61, pause_ms=483*300))
    archive = a.compact({'qwen': sample})
    path, target = tmp_path / 'archive.json', tmp_path / 'controls.json'
    path.write_bytes(a.review.canonical(archive))
    (tmp_path/'complete.json').write_text(json.dumps(sample))
    monkeypatch.setattr(controls, 'historical', lambda *_: before)
    monkeypatch.setattr(sys, 'argv', ['audit', '--archive', str(path), '--export', str(target),
                                      '--qwen', str(tmp_path), str(tmp_path)])
    controls.main()
    result = capsys.readouterr().out
    assert json.loads(result)['qwen']['agreement']['to_external'] == 80
    with pytest.raises(FileExistsError):
        controls.main()
    monkeypatch.setattr(sys, 'argv', ['audit', '--archive', str(path), '--replay', str(target)])
    controls.main()
    assert capsys.readouterr().out == result
    archive['models']['qwen']['costs']['prompt'] += 1
    path.write_bytes(a.review.canonical(archive))
    with pytest.raises(ValueError, match='comparison archive'):
        controls.main()


def test_same_inputs_can_change_the_sign_of_the_observed_comparison():
    from itertools import product
    from eval import scope_metrics
    gold = ('external', 'external', 'local', 'local')
    for old in product(('local', 'external'), repeat=4):
        baseline, _ = scope_metrics.square('switch', gold, old)
        for now in product(('local', 'external', 'empty'), repeat=4):
            changes = a.transitions(old, now)
            _, (_, _, low, high) = scope_metrics.square('switch', gold, now)
            match = dict(historical={k: baseline[k]*20 for k in ('order_flip', 'scope_flip')},
                         agreement=dict(calls=80, to_local=changes['to_local']*20,
                                        to_external=changes['to_external']*20,
                                        unresolved=changes['unresolved']*20))
            model = dict(tables={'original.negative': {'bounds':[low,high]},
                                 'blue.negative': {'bounds':[0,0]},
                                 'green.negative': {'bounds':[0,0]}},
                         primary={'bounds':[-high,-low]})
            out = controls.anchor_sensitivity(model, match)
            assert out['using_old_bounds'] == [-out['old_gap']]*2
            assert max(abs(out['old_gap']-x) for x in (low,high)) <= out['maximum_anchor_shift']
            if now == old:
                assert not out['changed'] and out['using_old_bounds'] == out['using_current_bounds']
    known = dict(historical=dict(order_flip=0, scope_flip=40),
                 agreement=dict(calls=80, to_local=20, to_external=20, unresolved=0))
    model['tables']['original.negative']['bounds'] = [1,1]
    model['primary']['bounds'] = [-1,-1]
    assert controls.anchor_sensitivity(model, known)['direction_with_either_reference'] == 'not_strictly_preserved'
    known['agreement']['to_local'] = 0
    with pytest.raises(ValueError, match='change budget'):
        controls.anchor_sensitivity(model, known)
