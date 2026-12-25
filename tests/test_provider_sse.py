import asyncio

import httpx
import pytest

from freefall.providers import _http
from freefall.providers.base import Message, ProviderError
from freefall.providers.openai_compatible import OpenAICompatibleProvider


def collect(monkeypatch, body: str) -> list[str]:
    async def stream():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            provider = OpenAICompatibleProvider("test", None, "https://example.invalid")
            return [s async for s in provider.stream([Message("user", "hello")])]

    return asyncio.run(stream())


def test_comments_alone_are_not_stream_data(monkeypatch):
    with pytest.raises(ProviderError, match="sent no stream events"):
        collect(monkeypatch, ": keepalive\n\n")


def test_stream_can_finish_without_text(monkeypatch):
    assert collect(monkeypatch, "data: [DONE]\n\n") == []
    assert collect(monkeypatch, ': keepalive\n\ndata: {"usage": {"prompt_tokens": 7}}\n\n') == []


def test_multiline_event_keeps_nested_data_and_ignores_comments(monkeypatch):
    body = (
        "event: message\r\n"
        'data: {"choices": [\r\n'
        ": keepalive\r\n"
        'data: {"delta": {"content": "hello"}}\r\n'
        "data:]}\r\n\r\n"
        "data: [DONE]\r\n\r\n"
        'data: {"choices": [{"delta": {"content": "ignored"}}]}\r\n\r\n'
    )
    assert collect(monkeypatch, body) == ["hello"]


def test_blank_line_discards_incomplete_event_and_eof_keeps_last_event(monkeypatch):
    body = 'data: {"choices":\n\ndata: {"choices":\ndata: [{"delta": {"content": "last"}}]}'
    assert collect(monkeypatch, body) == ["last"]


def test_single_line_events_without_blank_separators(monkeypatch):
    body = (
        'data: {"choices": [{"delta": {"content": "one"}}]}\n'
        'data: {"choices": [{"delta": {"content": "two"}}]}\n'
        "data: [DONE]\n"
    )
    assert collect(monkeypatch, body) == ["one", "two"]


def test_bad_line_does_not_hide_next_complete_object(monkeypatch):
    body = 'data: not-json\ndata: {"choices": [{"delta": {"content": "ok"}}]}\n\n'
    assert collect(monkeypatch, body) == ["ok"]


def test_planner_effort_is_per_request_not_provider_state(monkeypatch):
    import json

    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    async def run():
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            provider = OpenAICompatibleProvider("test", None, "https://example.invalid", reasoning_effort="none")
            for effort, budget in (("xhigh", 8192), ("none", 600), (None, 600)):
                _ = [s async for s in provider.stream([Message("user", "hello")],
                                                      reasoning_effort=effort, max_tokens=budget)]
            assert provider.reasoning_effort == "none"

    asyncio.run(run())
    assert [(p["reasoning_effort"], p["max_tokens"]) for p in seen] == [
        ("xhigh", 8192), ("none", 600), ("none", 600)
    ]


def test_ebi_glimmer_reasoning_never_runs_as_content(monkeypatch):
    import json

    seen = []
    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, text=(
            'data: {"choices":[{"delta":{"reasoning_content":"click 10 10"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"press #1\\n"}}]}\n\n'
            'data: {"usage":{"prompt_tokens":50,"completion_tokens":12,'
            '"prompt_tokens_details":{"cached_tokens":30},"completion_tokens_details":{"reasoning_tokens":8}}}\n\n'
            'data: [DONE]\n\n'
        ))

    async def run():
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            provider = OpenAICompatibleProvider("muse-glimmer-1.5-30b", None, "http://localhost:10002/v1",
                                                reasoning_effort="none")
            for effort in (None, "none", "low", "medium", "high", "xhigh"):
                output = [s async for s in provider.stream([Message("user", "hello")], reasoning_effort=effort)]
                assert output == ["press #1\n"]
                assert provider.timing.first_reasoning_at <= provider.timing.first_token_at
                assert provider.timing.cached_tokens == 30
                assert provider.timing.reasoning_tokens == 8

    asyncio.run(run())
    assert [p["reasoning_effort"] for p in seen] == ["low", "low", "low", "medium", "high", "xhigh"]
