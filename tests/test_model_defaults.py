"""离线检查外部模型默认值、协议和独立的本地路由。"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from eval import run_eval
from veil import config
from veil.gateway import Pipeline


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path):
    for key in ("VEIL_MODEL", "VEIL_OPENAI_MODEL", "VEIL_OPENAI_URL", "VEIL_OPENAI_KEY",
                "VEIL_UPSTREAM_URL", "VEIL_UPSTREAM_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"env": {"ANTHROPIC_MODEL": "old-model",
                                            "ANTHROPIC_BASE_URL": "https://relay.invalid",
                                            "ANTHROPIC_AUTH_TOKEN": "fixture-only"}}))
    monkeypatch.setattr(config, "CLAUDE_SETTINGS", settings)
    monkeypatch.setenv("VEIL_AUDIT_LOG", str(tmp_path / "audit.jsonl"))


@pytest.fixture
def server(isolated_config, monkeypatch):
    # 直接运行本文件时，也必须先设置离线策略，再加载网关。
    monkeypatch.setenv("VEIL_POLICY", str(config.ROOT / "tests" / "policy_rules_only.yaml"))
    from veil import server as gateway
    return gateway


def test_external_model_and_overrides(monkeypatch):
    assert config.load_upstream().default_model == "gpt-6.3-astra"
    assert config.load_openai_upstream().default_model == "gpt-6.3-astra"
    assert "fixture-only" not in repr(config.load_upstream())
    monkeypatch.setenv("VEIL_MODEL", "common-model")
    monkeypatch.setenv("VEIL_OPENAI_MODEL", "chat-model")
    assert config.load_upstream().default_model == "common-model"
    assert config.load_openai_upstream().default_model == "chat-model"


def test_new_endpoint_does_not_inherit_key(monkeypatch):
    monkeypatch.setenv("VEIL_OPENAI_URL", "https://chat.invalid/v1")
    monkeypatch.setenv("VEIL_UPSTREAM_URL", "https://messages.invalid")
    assert not config.load_openai_upstream().token
    assert not config.load_upstream().token


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"])
def test_gateway_model_default_and_override(monkeypatch, path, server):
    monkeypatch.setattr(server, "GATEWAY_KEY", "")
    monkeypatch.setattr(server, "PIPE", Pipeline(config.Policy(mask_types=["PERSON"])))
    monkeypatch.setattr(server, "OUP", config.load_openai_upstream())
    monkeypatch.setattr(server, "UP", config.load_upstream())
    seen = []

    def capture(request):
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(200, json={"choices": [], "content": [], "input_tokens": 1})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(capture), **kw))
    with TestClient(server.app) as client:
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 5}
        assert client.post(path, json=body).status_code == 200
        assert client.post(path, json={**body, "model": "client-model"}).status_code == 200
    assert seen == ["gpt-6.3-astra", "client-model"]


def test_preview_and_local_route(monkeypatch, server):
    pol = config.Policy(mask_types=["PERSON"], local_only_markers=["仅限本地"], local_endpoint="http://127.0.0.1:11434")
    monkeypatch.setattr(server, "PIPE", Pipeline(pol))
    monkeypatch.setattr(server, "GATEWAY_KEY", "")
    monkeypatch.setattr(server, "OUP", config.load_openai_upstream())
    with TestClient(server.app) as client:
        def preview(text):
            return client.post("/v1/veil/preview?format=openai", json={
                "messages": [{"role": "user", "content": text}]}).json()
        assert preview("hello")["outbound"]["model"] == "gpt-6.3-astra"
        local = preview("仅限本地")
        assert local["action"] == "local" and local["outbound"] is None


def test_eval_chat_round_trip(monkeypatch):
    monkeypatch.setenv("VEIL_OPENAI_URL", "https://chat.invalid/v1/")
    monkeypatch.setenv("VEIL_OPENAI_KEY", "fixture-chat")
    sent = []

    def completion(url, **kwargs):
        sent.append((url, kwargs["json"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": '["[PERSON_1]"]'}}]})

    monkeypatch.setattr(httpx, "post", completion)
    pipe = Pipeline(config.Policy(mask_types=["PERSON"], dictionary={"示例甲": "PERSON"}))
    body, vault, _ = pipe.prepare({"messages": [{"role": "user", "content": "示例甲"}]})
    result = run_eval.restore_response(run_eval.call(body), vault)
    url, payload = sent[0]
    assert url == "https://chat.invalid/v1/chat/completions"
    assert payload["model"] == "gpt-6.3-astra"
    assert payload["messages"][0]["role"] == "system" and "system" not in payload
    assert payload["messages"][-1]["content"] == "[PERSON_1]"
    assert json.loads(run_eval.text_of(result)) == ["示例甲"]


def test_analysis_model(monkeypatch):
    from veil import analyze
    seen = []

    def completion(url, **kwargs):
        seen.append((url, kwargs["json"]["model"]))
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": "```python\nresult = 1\n```"}}]})

    monkeypatch.setattr(httpx, "post", completion)
    assert analyze.ask_for_code(analyze.pd.DataFrame({"n": [1]}), "count") == "result = 1"
    assert seen == [("https://relay.invalid/v1/chat/completions", "gpt-6.3-astra")]


@pytest.mark.parametrize("prefix,endpoint", [("VEIL_OPENAI", "chat/completions"), ("VEIL_UPSTREAM", "messages")])
def test_script_protocol_follows_configuration(monkeypatch, prefix, endpoint):
    monkeypatch.setenv(prefix + "_URL", "https://chosen.invalid")
    monkeypatch.setenv(prefix + "_KEY", "fixture-only")
    sent = []

    def capture(url, **kwargs):
        sent.append((url, kwargs["json"]["model"]))
        data = {"content": [{"type": "text", "text": "ok"}]} if endpoint == "messages" else {
            "choices": [{"message": {"content": "ok"}}]}
        return httpx.Response(200, json=data)

    monkeypatch.setattr(httpx, "post", capture)
    for model in ("gpt-6.3-astra", "claude-example"):
        reply = run_eval.call({"model": model, "messages": [{"role": "user", "content": "hello"}]})
        assert run_eval.text_of(reply) == "ok"
        assert sent[-1] == (f"https://chosen.invalid/v1/{endpoint}", model)
