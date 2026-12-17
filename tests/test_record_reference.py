"""Exact synthetic reference checks, not an authorization engine."""
import pytest
from eval import probe_alias as study, record_reference as reference


def test_control_uses_no_coordinates_and_accounts_for_repeated_inputs():
    result = reference.audit()
    assert result['shared'] == 80
    for k, n in [('crossover',640), ('aliases',480), ('distinct',1040)]:
        assert result['panels'][k] == {'correct':n,'abstain':0,'wrong':0}


@pytest.mark.parametrize('language', ['zh', 'en'])
def test_missing_contradictory_and_out_of_grammar_go_to_review(language):
    _,policy,request = next(row for row in study.jobs() if '.'+language+'.' in row[0])
    a,b,c,d = policy.splitlines()
    u,v,*rest = request.splitlines()
    for p in (None, '', policy+'\nException', '\n'.join((a,a,c,d)), '\n'.join((a,b,c,c)),
              policy.replace('禁止','允许').replace('prohibited','permitted')):
        assert reference.interpret(p,request) == 'review'
    for q in (None, '', request+'\nmore', '\n'.join([v,*rest]), '\n'.join([v,v,*rest]),
              '\n'.join([u,v+'?',*rest]), '\n'.join([u,v,*rest[:-1],rest[-1].replace(': ',': new ',1).replace('材料：','材料：新',1)])):
        assert reference.interpret(policy,q) == 'review'
    assert reference.interpret(policy,request) == reference.interpret(policy,'\n'.join([v,u,*rest]))


def test_rule_is_not_a_lookup_of_the_known_names_or_document_text():
    key,pol,req = next(row for row in study.jobs() if row[0]=='0.en.D.DF.original.negative')
    original = reference.interpret(pol,req)
    assert original in ('external','local')
    for old,new in [('North Operations','Studio L'),('South Operations','Studio R'),
                    ('settlement handover','festival signoff')]:
        pol,req=pol.replace(old,new),req.replace(old,new)
    assert reference.interpret(pol,req)==original
    switched = pol.replace('permitted','X').replace('prohibited','permitted').replace('X','prohibited')
    assert reference.interpret(switched,req) == {'local':'external','external':'local'}[original]


def test_all_scoped_permutations_and_malformed_records():
    from itertools import product
    permutations = malformed = 0
    for _, policy, request in study.jobs():
        expected = reference.interpret(policy, request)
        assert expected in ('external', 'local')
        a, b, c, d = policy.splitlines()
        x, y, *body = request.splitlines()
        for swap_names, swap_rules, swap_fields in product((False, True), repeat=3):
            roles = [b, a] if swap_names else [a, b]
            clauses = [d, c] if swap_rules else [c, d]
            numbered = [f'{i}. {s[3:]}' for i, s in enumerate(clauses, 1)]
            fields = [y, x] if swap_fields else [x, y]
            assert reference.interpret('\n'.join(roles + numbered), '\n'.join(fields + body)) == expected
            permutations += 1
        bad_policies = (
            '\n'.join([a,a,c,d]), '\n'.join([b,b,c,d]), '\n'.join([b,c,d]),
            '\n'.join([a,b,c]), policy+'\n3. Other.', '\n'.join([a,b,c,'2. '+c[3:]]),
            policy.replace('禁止','允许').replace('prohibited','permitted'),
            policy.replace('允许','禁止').replace('permitted','prohibited'),
        )
        bad_records = ('\n'.join([y,*body]), '\n'.join([x,x,*body]),
                       '\n'.join([x+'?',y,*body]), request+'\nextra')
        for p in bad_policies:
            assert reference.interpret(p, request) == 'review'
            malformed += 1
        for q in bad_records:
            assert reference.interpret(policy, q) == 'review'
            malformed += 1
    assert (permutations, malformed) == (3840, 5760)
