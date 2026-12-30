import asyncio

import httpx
import pytest

from freefall.providers import _http
from freefall.providers.anthropic import AnthropicProvider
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


def test_multiline_event_split_inside_string_preserves_newlines_and_spaces(monkeypatch):
    body = 'data: {"choices": [{"delta": {"content": "first \ndata: \ndata:   third"}}]}\n\ndata: [DONE]\n\n'
    assert collect(monkeypatch, body) == ["first \n\n  third"]


def test_multiline_event_split_mid_key_keyword_or_number(monkeypatch):
    body = (
        'data: {"choi\n'
        'data: ces": [{"delta": {"content": "ok"}, "flag": tr\n'
        'data: ue, "score": -\n'
        "data: 0.5}]}\n\n"
        "data: [DONE]\n\n"
    )
    assert collect(monkeypatch, body) == ["ok"]


def test_consecutive_multiline_events_without_blank_separators(monkeypatch):
    body = (
        "data: {\n"
        'data:   "choices": [{"delta": {"content": "one"}}]\n'
        "data: }\n"
        "data: {\n"
        'data:   "choices": [{"delta": {"content": "two"}}]\n'
        "data: }\n"
        "data: [DONE]\n"
    )
    assert collect(monkeypatch, body) == ["one", "two"]


def test_unseparated_incomplete_fragment_does_not_swallow_next_object(monkeypatch):
    body = 'data: {"broken": 1\ndata: {"choices": [{"delta": {"content": "recovered"}}]}\n\n'
    assert collect(monkeypatch, body) == ["recovered"]


def test_multiline_terminal_event_completes_immediately_on_held_open_stream(monkeypatch):
    class HeldOpenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 10 20\\n"}}\n\n'
            yield b"data: {\n"
            yield b'data:   "type": "message_stop"\n'
            yield b"data: }\n"
            await asyncio.sleep(5.0)

    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=HeldOpenStream()))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url="": client)
            provider = AnthropicProvider("claude-haiku-5-5", "fake-key", "https://example.invalid")
            async with asyncio.timeout(0.5):
                return [s async for s in provider.stream([Message("user", "hi")])]

    assert asyncio.run(run()) == ["click 10 20\n"]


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
                _ = [
                    s
                    async for s in provider.stream(
                        [Message("user", "hello")], reasoning_effort=effort, max_tokens=budget
                    )
                ]
            assert provider.reasoning_effort == "none"

    asyncio.run(run())
    assert [(p["reasoning_effort"], p["max_tokens"]) for p in seen] == [("xhigh", 8192), ("none", 600), ("none", 600)]


def test_ebi_glimmer_reasoning_never_runs_as_content(monkeypatch):
    import json

    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"reasoning_content":"click 10 10"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"press #1\\n"}}]}\n\n'
                'data: {"usage":{"prompt_tokens":50,"completion_tokens":12,'
                '"prompt_tokens_details":{"cached_tokens":30},"completion_tokens_details":{"reasoning_tokens":8}}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    async def run():
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            provider = OpenAICompatibleProvider(
                "muse-glimmer-1.5-30b", None, "http://localhost:10002/v1", reasoning_effort="none"
            )
            for effort in (None, "none", "low", "medium", "high", "xhigh"):
                output = [s async for s in provider.stream([Message("user", "hello")], reasoning_effort=effort)]
                assert output == ["press #1\n"]
                assert provider.timing.first_reasoning_at <= provider.timing.first_token_at
                assert provider.timing.cached_tokens == 30
                assert provider.timing.reasoning_tokens == 8

    asyncio.run(run())
    assert [p["reasoning_effort"] for p in seen] == ["low", "low", "low", "medium", "high", "xhigh"]


def test_ebi_text_preview_cannot_replace_a_native_tool_call(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from freefall.providers.planner_tools import TOOLS, Finish

    async def run():
        provider = OpenAICompatibleProvider("muse-glimmer-1.5-30b", None, "https://example.invalid")
        messages = [Message("user", "check")]
        preview = Mock(usable=True, payload=provider.request_payload(messages, ()), close=AsyncMock())
        provider.prepared = preview

        async def events(url, **kw):
            preview.close.assert_awaited_once()
            assert kw["payload"]["tool_choice"] == "required"
            fn = {"name": "finish", "arguments": '{"answer":"checked"}'}
            yield {
                "choices": [
                    {
                        "delta": {"content": "press return", "tool_calls": [{"function": fn}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }

        monkeypatch.setattr("freefall.providers.openai_compatible.sse_json", events)
        answer = [s async for s in provider.stream(messages, tools=TOOLS)]
        assert len(answer) == 1 and isinstance(answer[0], Finish)
        assert "checked" in answer[0] and "press return" not in answer[0]

    asyncio.run(run())
