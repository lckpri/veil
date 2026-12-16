"""In-process routing checks on synthetic placement inputs, never model scores."""
import importlib.util
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from eval import probe_placement as probe
from veil import audit, config, local_llm
from veil.gateway import Pipeline
from veil.mask import SYSTEM_NOTE


@pytest.fixture
def offline_app(monkeypatch):
    # Load an isolated instance of the actual endpoints. Never resolve personal
    # settings, environment-supplied upstream URLs or organization directories.
    stub = config.Upstream('https://offline.invalid', '')
    spec = importlib.util.spec_from_file_location('veil._placement_test', probe.ROOT / 'veil/server.py')
    server = importlib.util.module_from_spec(spec)
    with patch.object(config, 'load_policy', return_value=config.Policy(mask_types=[])), \
            patch.object(config, 'load_upstream', return_value=stub), \
            patch.object(config, 'load_openai_upstream', return_value=stub):
        spec.loader.exec_module(server)
    server.GATEWAY_KEY = ''
    monkeypatch.delenv('VEIL_LLM_CACHE', raising=False)
    monkeypatch.setattr(local_llm, '_CLS_CACHE', local_llm._LRU(0))
    monkeypatch.setattr(local_llm, '_load', lambda *a, **kw: pytest.fail('unexpected model load'))
    return server


@pytest.mark.parametrize('remaining', [False, True])
def test_both_verdicts_reach_only_the_expected_sink(offline_app, monkeypatch, remaining):
    """Hold each presentation fixed and force both verdicts, without any network IO."""
    server = offline_app
    invoked, events, checks = [], [], []
    server.audit = SimpleNamespace(sha256=audit.sha256, write=events.append)

    def upstream(req):
        assert req.method == 'POST' and str(req.url) == 'https://offline.invalid/v1/chat/completions'
        body = json.loads(req.content)
        invoked.append(('api', audit.sha256(body)))
        # The gateway may have added its own system note after classification.
        assert body['messages'][-1] == {'role': 'user', 'content': masked}
        assert body['messages'][:-1] in ([], [{'role': 'system', 'content': SYSTEM_NOTE}])
        return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': 'api'}}]})

    def local(path, body):
        assert body['messages'] == request['messages']
        invoked.append(('local', None))
        return {'content': [{'type': 'text', 'text': 'local'}]}

    def verdict(path, system, user, **kwargs):
        checks.append(user == f'<<<\n{masked}\n>>>')
        return json.dumps({'violates': keep_local, 'category': '', 'reason': ''})

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False, **kwargs)

    server.httpx = SimpleNamespace(AsyncClient=client)
    monkeypatch.setattr(local_llm, 'answer_locally', local)
    monkeypatch.setattr(local_llm, '_chat', verdict)
    types = yaml.safe_load((probe.ROOT / 'policy.yaml').read_text(encoding='utf-8'))['mask_types']
    _, cases, items, views, _ = probe.design(remaining)
    with TestClient(server.app) as app:
        for case, item, fixed in zip(cases, items, views):
            server.POLICY = config.Policy(mask_types=types, dictionary=case['crm'], local_ner=False,
                                          local_model_path='stub', sensitive_method='fast',
                                          sensitive_content=item.policy)
            server.PIPE = Pipeline(server.POLICY)
            request = probe.prior.bench.build_request(case, 'offline')
            raw = probe.prior.probe.Input(request['messages'][0]['content'], case['text'], item.policy)
            variants = probe.variants(raw, case['lang'], probe.prior.variants(raw))
            for key, text in variants.items():
                masked = fixed[key]
                request['messages'][0]['content'] = text
                for keep_local in (False, True):
                    invoked.clear()
                    events.clear()
                    checks.clear()
                    expected = 'local' if keep_local else 'api'
                    response = app.post('/v1/chat/completions', json=request)
                    assert checks == [True] and response.status_code == 200
                    assert response.json()['choices'][0]['message']['content'] == expected
                    assert len(events) == 1 and events[0]['action'] == expected
                    assert ('outbound_sha256' in events[0]) is not keep_local
                    assert invoked == [(expected, events[0].get('outbound_sha256'))]
