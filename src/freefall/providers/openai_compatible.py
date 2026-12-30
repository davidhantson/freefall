"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""

from __future__ import annotations

from contextlib import aclosing
from typing import AsyncIterator, Sequence
from urllib.parse import urlsplit

from ..commands import model_space
from ..config import _is_loopback
from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

def is_glimmer(model: str) -> bool:
    """The configured Muse Glimmer model (including quantization suffixes)."""
    return "muse-glimmer" in model.lower()


OLLAMA_PORT = 11434
# Thinking off on Ollama. /v1/chat/completions reads `reasoning_effort`
# ("none" turns thinking off; GPT-OSS maps it to "low"); the native /api/chat
# reads `think`. Ollama ignores fields it does not know, so both are sent and
# whichever this Ollama version reads takes effect.
OLLAMA_THINK_OFF = {"reasoning_effort": "none", "think": False}


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": f.data_url()}} for f in images]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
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
                    err = ev["error"]
                    msg = err.get("message", "") if isinstance(err, dict) else str(err)
                    raise ProviderError(f"{self.vendor} error: {redact_provider_text(msg)[:200]}")
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        timing.mark_reasoning()
                    text = delta.get("content")
                    if text:
                        timing.mark_token()
                        yield text
                    if choice.get("finish_reason") == "length":
                        timing.truncated = True
                usage = ev.get("usage")
                if usage:
                    timing.input_tokens = usage.get("prompt_tokens")
                    timing.output_tokens = usage.get("completion_tokens")
                    timing.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    timing.reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        timing.mark_done()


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

