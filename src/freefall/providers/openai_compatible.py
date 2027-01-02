"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""

from __future__ import annotations

from contextlib import aclosing
from typing import AsyncIterator, Sequence
from urllib.parse import urlsplit

from .planner_tools import commands, has_planner_tools
from ..commands import model_space
from ..config import _is_loopback
from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec, prompt_cache_key
from .gemini import gemini_frame_image


def is_glimmer(model: str) -> bool:
    """The configured Muse Glimmer model (including quantization suffixes)."""
    return "muse-glimmer" in model.lower()


OLLAMA_PORT = 11434
# Thinking off on Ollama. /v1/chat/completions reads `reasoning_effort`
# ("none" turns thinking off; GPT-OSS maps it to "low"); the native /api/chat
# reads `think`. Ollama ignores fields it does not know, so both are sent and
# whichever this Ollama version reads takes effect.
OLLAMA_THINK_OFF = {"reasoning_effort": "none", "think": False}


def _requires_unit_temperature(model: str) -> bool:
    # Moonshot's Kimi models (kimi-k2.5 and later, also as moonshotai/kimi-*
    # on OpenRouter) answer HTTP 400 "only 1 is allowed" to any other value.
    leaf = model.rsplit("/", 1)[-1].lower()
    return leaf.startswith("kimi-")


def _image_url(frame: Frame, model: str) -> str:
    # Gemini 3.5/3.6 served through OpenRouter or another OpenAI-compatible
    # gateway (google/gemini-3.6-flash) hit the same 41x26 patch-grid cliff as
    # on Google's own API; other models get the frame unchanged.
    mime, data = gemini_frame_image(frame, model)
    return f"data:{mime};base64,{data}"


def stream_error_text(err: object, limit: int = 200) -> str:
    """Scrubbed error text for a Chat Completions SSE `error` payload.

    `message` may be missing, null or not a string (a number, an object);
    fall back to `code` or `type`, then to the whole payload, and redact."""
    if isinstance(err, dict):
        raw = err.get("message")
        if isinstance(raw, str) and raw.strip():
            msg = raw
        else:
            label = next(
                (
                    text
                    for k in ("code", "type")
                    if (v := err.get(k)) is not None
                    and not isinstance(v, (bool, dict, list))
                    and (text := str(v).strip())
                ),
                "",
            )
            if raw is not None and not isinstance(raw, str):
                detail = str(raw)
                msg = f"{label} ({detail})" if label and label not in detail else detail
            else:
                msg = label or (raw if isinstance(raw, str) else str(err))
    else:
        msg = str(err)
    return redact_provider_text(msg)[:limit]


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": _image_url(f, model)}} for f in images]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 1 if _requires_unit_temperature(model) else 0.2,
        "stream_options": {"include_usage": True},
    }


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        vendor: str | None = None,
        think_off: bool = False,
        reasoning_effort: str = "",
    ):
        if vendor:
            self.vendor = vendor
        # Ollama thinking models spend seconds thinking before the first
        # command line; off unless config keeps it on (is_ollama, create).
        self.think_off = think_off
        # Config reasoning_effort, only from create() below: the OpenRouter,
        # DeepSeek and Vercel subclasses build their own and never send it.
        self.reasoning_effort = reasoning_effort.strip()
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()
        self.coordinate_space = model_space(model)
        self.planner_idle_effort = "low" if is_glimmer(model) else "none"
        self.prepared = None  # one committed voice turn may adopt its provisional stream
        self.prompt_cache_key = prompt_cache_key()

    def set_cache_key(self, seed: str | None) -> None:
        self.prompt_cache_key = prompt_cache_key(seed)

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = build_payload(self.model, messages, images, max_tokens)
        if self.think_off:
            p.update(OLLAMA_THINK_OFF)
        elif self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
        return p

    @property
    def supports_planner_effort(self) -> bool:
        # Do not change Ollama or the hosted subclasses with different APIs.
        return self.vendor == "openai-compatible" and not self.think_off

    @property
    def supports_anticipation(self) -> bool:
        return self.supports_planner_effort and is_glimmer(self.model)

    def request_payload(self, messages, images, *, max_tokens=800, reasoning_effort=None):
        payload = self.payload(messages, images, max_tokens)
        if reasoning_effort is not None and self.supports_planner_effort:
            payload["reasoning_effort"] = reasoning_effort
        if is_glimmer(self.model) and payload.get("reasoning_effort") == "none":
            payload["reasoning_effort"] = "low"
        if self.supports_anticipation:
            # Native llama-server reuses the longest matching prompt prefix.
            # Do not pin a slot or reserve GPU memory from unrelated clients.
            payload["cache_prompt"] = True
        return payload

    async def discard_prepared(self):
        prepared, self.prepared = self.prepared, None
        if prepared is not None:
            await prepared.close()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[str]:
        payload = self.request_payload(messages, images, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
        # Include the complete tool contract in the comparison. A text-only
        # preview must never stand in for a native batch request.
        if tools:
            payload["tools"] = [{"type": "function", "function": vars(t)} for t in tools]
        if has_planner_tools(tools):
            payload.update(tool_choice="required", parallel_tool_calls=False)
        prepared, self.prepared = self.prepared, None
        if prepared is not None:
            if prepared.usable and prepared.payload == payload:
                self.timing = prepared.timing
                prepared.report("adopted", prepared)
                async with aclosing(prepared.consume()) as stream:
                    async for part in stream:
                        yield part
                return
            prepared.report("rejected", prepared)
            await prepared.close()
        self.timing = StreamTiming()
        async with aclosing(self.stream_payload(payload, self.timing)) as stream:
            async for part in stream:
                yield part

    async def stream_payload(self, payload, timing) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        planner = payload.get("tool_choice") == "required" and payload.get("parallel_tool_calls") is False
        name = arguments = ""
        call_id = None
        finished = False
        stream = sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=payload,
            timing=timing,
            base_url=self.base_url,
            model_spec=self.name,
        )
        async with aclosing(stream):
            async for ev in stream:
                if "error" in ev:
                    raise ProviderError(f"{self.vendor} error: {stream_error_text(ev['error'])}")
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        timing.mark_reasoning()
                    text = delta.get("content")
                    if planner:
                        for part in delta.get("tool_calls", []):
                            if finished or choice.get("index", 0) != 0 or part.get("index", 0) != 0:
                                raise ProviderError("Unexpected additional planner call")
                            if part.get("id"):
                                if call_id is not None and part["id"] != call_id:
                                    raise ProviderError("Unexpected additional planner call")
                                call_id = part["id"]
                            fn = part.get("function") or {}
                            name += fn.get("name") or ""
                            arguments += fn.get("arguments") or ""
                            timing.mark_token()
                        if choice.get("finish_reason"):
                            finished = choice["finish_reason"] == "tool_calls"
                    elif text:
                        timing.mark_token()
                        yield text
                    if choice.get("finish_reason") == "length":
                        timing.truncated = True
                usage = ev.get("usage")
                if usage:
                    timing.input_tokens = usage.get("prompt_tokens")
                    timing.output_tokens = usage.get("completion_tokens")
                    completion = usage.get("completion_tokens_details")
                    if isinstance(completion, dict):
                        timing.reasoning_tokens = completion.get("reasoning_tokens")
                    details = usage.get("prompt_tokens_details")
                    cached = details.get("cached_tokens") if isinstance(details, dict) else None
                    if cached is None:
                        cached = usage.get("cache_read_input_tokens")
                    if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                        timing.cached_tokens = cached
                    created = usage.get("cache_creation_input_tokens")
                    if isinstance(created, int) and not isinstance(created, bool) and created >= 0:
                        timing.cache_creation_tokens = created
                    cost = usage.get("cost")
                    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
                        timing.cost_usd = float(cost)
        timing.mark_done()
        if planner:
            yield commands([(name, arguments)], finished and not timing.truncated)


def is_ollama(vendor: str, base_url: str) -> bool:
    """The `ollama:` spec, or any compatible spec at Ollama's port on this Mac."""
    if vendor == "ollama":
        return True
    try:
        parts = urlsplit(base_url)
        return parts.port == OLLAMA_PORT and _is_loopback(parts.hostname)
    except ValueError:
        return False


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    base_url = config.base_url(vendor)
    think_off = is_ollama(vendor, base_url) and not config.ollama_think(model)
    return OpenAICompatibleProvider(
        model,
        config.api_key(key_vendor),
        base_url,
        vendor=vendor,
        think_off=think_off,
        reasoning_effort=config.reasoning_effort,
    )
