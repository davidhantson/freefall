"""Voice-only speculative planner transport; never parses or runs commands.

The prepared stream belongs to one utterance. Only an identical committed
planner payload may consume it; cancellation closes the producer first.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Any

from .base import StreamTiming


class PreparedStream:
    def __init__(self, provider, payload: dict, text: str, report, *, warm: bool = False):
        self.payload = payload
        self.text = text
        self.warm = warm
        self.report = report
        self.timing = StreamTiming()
        self.parts: asyncio.Queue[Any] = asyncio.Queue()
        self.error: Exception | None = None
        self.cancelled = False
        self.task = asyncio.create_task(self._produce(provider, report))

    @property
    def usable(self) -> bool:
        return not self.warm and not self.cancelled and self.error is None

    async def _produce(self, provider, report):
        try:
            async with aclosing(provider.stream_payload(self.payload, self.timing)) as stream:
                async for part in stream:
                    if not self.warm:
                        self.parts.put_nowait(part)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        except Exception as exc:
            self.error = exc
        finally:
            self.parts.put_nowait(None)
            report("finished", self)

    def cancel(self):
        if not self.task.done():
            self.cancelled = True
            self.task.cancel()

    async def close(self):
        self.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def consume(self):
        try:
            while (part := await self.parts.get()) is not None:
                yield part
            if self.error is not None:
                raise self.error
        finally:
            await self.close()


class VoiceAnticipation:
    """One producer per utterance; retain the newest unsent hypothesis only.

    The first cache-warming request is allowed to finish (rather than repeatedly
    interrupt cold prefill). Later superseded speculative generations are
    cancelled; their HTTP stream is closed before the replacement is opened.
    """

    def __init__(self, build, report):
        self.build = build
        self.report = report
        self.latest: str | None = None
        self.pending: str | None = None
        self.candidate: PreparedStream | None = None
        self.worker: asyncio.Task | None = None
        self.closed = False

    def offer(self, text: str):
        if self.closed or self.latest == text:
            return
        self.latest = self.pending = text
        if self.candidate is not None and not self.candidate.warm:
            self.candidate.cancel()
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._run())

    async def _run(self):
        while self.pending is not None and not self.closed:
            text, self.pending = self.pending, None
            try:
                request = await self.build(text)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Preparing is optional; the committed request still runs
                # through the ordinary planner and reports its own errors.
                continue
            if self.closed or request is None:
                continue
            if self.pending is not None and text:
                continue
            provider, payload = request
            # The pinned llama.cpp chat parser explicitly forwards n_predict
            # (overriding max_tokens). Native zero requests prefill only.
            # The OpenAI cap also bounds older builds that ignore n_predict.
            warm = len(text.split()) < 2
            if warm:
                payload = {**payload, "n_predict": 0, "max_tokens": 1}
            candidate = PreparedStream(provider, payload, text, self.report, warm=warm)
            self.candidate = candidate
            self.report("started", candidate)
            # The worker may hand off the producer to the final planner.
            try:
                await asyncio.shield(candidate.task)
            except asyncio.CancelledError:
                if self.closed:
                    raise
                # A superseded producer was cancelled, not the worker.
                if not candidate.cancelled:
                    raise
            if self.closed:
                return

    def cancel(self):
        self.closed = True
        self.pending = None
        if self.candidate is not None:
            self.candidate.cancel()
        if self.worker is not None and not self.worker.done():
            self.worker.cancel()

    async def close(self):
        self.cancel()
        if self.worker is not None:
            await asyncio.gather(self.worker, return_exceptions=True)
        if self.candidate is not None:
            await self.candidate.close()
            self.candidate = None

    async def take(self, final: str) -> PreparedStream | None:
        """Terminate speculative scheduling; transfer only a matching stream.

        Payload equivalence (including screen, context and effort) is checked
        again by the real provider immediately before the first planner call.
        """
        self.closed = True
        self.pending = None
        candidate = self.candidate
        self.candidate = None
        if self.worker is not None and not self.worker.done():
            self.worker.cancel()
        try:
            if self.worker is not None:
                await asyncio.gather(self.worker, return_exceptions=True)
            if candidate is not None and candidate.text == final and candidate.usable:
                return candidate
        except BaseException:
            if candidate is not None:
                await candidate.close()
            raise
        if candidate is not None:
            await candidate.close()
        return None
