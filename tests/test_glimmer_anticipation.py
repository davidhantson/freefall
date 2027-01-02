"""Fake transport, real voice scheduler, provider and planner. No GPU or OS input."""

import asyncio
import itertools
import unittest

import httpx
from contextlib import aclosing
from unittest.mock import patch

from freefall.config import Config
from freefall.providers.anticipation import VoiceAnticipation
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.server.session import Session
from freefall.types import Frame, Message


class FakeTransport:
    def __init__(self):
        self.requests = []
        self.closed = []
        self.gates = asyncio.Queue()
        self.active = 0
        self.max_active = 0

    async def stream(self, provider, payload, timing):
        self.requests.append(payload)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        gate = asyncio.Event()
        if payload.get("n_predict") == 0:
            timing.input_tokens = 100
            timing.cached_tokens = 0
            timing.output_tokens = 0
            timing.mark_done()
            gate.set()
        else:
            timing.mark_reasoning()
        await self.gates.put(gate)
        try:
            await gate.wait()
            if payload.get("n_predict") != 0:
                timing.mark_token()
                yield 'done "synthetic task"\n'
                timing.input_tokens = 104
                timing.cached_tokens = 99
                timing.output_tokens = 4
                timing.mark_done()
        finally:
            self.active -= 1
            self.closed.append(payload)

    def fake_method(self):
        async def stream(provider, payload, timing):
            async with aclosing(self.stream(provider, payload, timing)) as response:
                async for part in response:
                    yield part

        return stream


class VoiceAnticipationTests(unittest.IsolatedAsyncioTestCase):
    def make_provider(self):
        return OpenAICompatibleProvider("muse-glimmer-1.5-30b", None, "http://127.0.0.1:10002/v1")

    async def test_native_prefill_serial_supersession_and_exact_reuse(self):
        transport = FakeTransport()
        provider = self.make_provider()
        reports = []

        async def build(text):
            return provider, provider.request_payload(
                [Message("system", "fixed"), Message("user", text)], (), reasoning_effort="xhigh"
            )

        anticipation = VoiceAnticipation(build, lambda stage, p: reports.append((stage, p.text)))
        with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
            anticipation.offer("")
            await asyncio.wait_for(transport.gates.get(), 1)
            self.assertEqual(transport.requests[0]["n_predict"], 0)
            self.assertEqual(transport.requests[0]["max_tokens"], 1)
            self.assertTrue(transport.requests[0]["cache_prompt"])
            anticipation.offer("open Notes")
            await asyncio.wait_for(transport.gates.get(), 1)
            self.assertEqual(transport.requests[1]["reasoning_effort"], "xhigh")
            anticipation.offer("open Calendar instead")
            newest_gate = await asyncio.wait_for(transport.gates.get(), 1)
            self.assertEqual(transport.max_active, 1)
            self.assertIn(transport.requests[1], transport.closed)
            candidate = await anticipation.take("open Calendar instead")
            self.assertIsNotNone(candidate)
            self.assertEqual(transport.active, 1)
            self.assertIsNotNone(candidate.timing.first_reasoning_at)
            provider.prepared = candidate
            newest_gate.set()
            result = [
                p
                async for p in provider.stream(
                    [Message("system", "fixed"), Message("user", "open Calendar instead")],
                    reasoning_effort="xhigh",
                )
            ]
            self.assertEqual(result, ['done "synthetic task"\n'])
            self.assertEqual(len(transport.requests), 3)  # no fourth request
            self.assertEqual(provider.timing.cached_tokens, 99)
            self.assertEqual(transport.active, 0)
            self.assertIn(("adopted", "open Calendar instead"), reports)

    async def test_final_payload_mismatch_closes_before_new_request(self):
        transport = FakeTransport()
        provider = self.make_provider()

        async def build(text):
            return provider, provider.request_payload(
                [Message("system", "old"), Message("user", text)], (), reasoning_effort="xhigh"
            )

        anticipation = VoiceAnticipation(build, lambda *_: None)
        with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
            anticipation.offer("open Notes")
            await asyncio.wait_for(transport.gates.get(), 1)
            provider.prepared = await anticipation.take("open Notes")

            async def collect():
                return [
                    p
                    async for p in provider.stream(
                        [Message("system", "changed"), Message("user", "open Notes")],
                        reasoning_effort="xhigh",
                    )
                ]

            next_call = asyncio.create_task(collect())
            next_gate = await asyncio.wait_for(transport.gates.get(), 1)
            self.assertEqual(transport.max_active, 1)
            self.assertIn(transport.requests[0], transport.closed)
            next_gate.set()
            self.assertEqual(await next_call, ['done "synthetic task"\n'])
            self.assertEqual(transport.active, 0)

    async def test_session_no_task_or_actions_before_final_and_dry_run_adopts(self):
        transport = FakeTransport()
        cfg = Config(
            provider="openai-compatible:muse-glimmer-1.5-30b", decider="local", stt="open-webui:ebi", app_notes=False
        )
        cfg.base_urls["openai-compatible"] = "http://127.0.0.1:10002/v1"
        session = Session(cfg, task_ids=itertools.count(100).__next__)
        session.ring.push(Frame(b"synthetic-image", 640, 480, session.clock.now()))
        session.draw_notes = ["existing feedback"]
        try:
            with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
                session.begin_voice_anticipation()
                await asyncio.wait_for(transport.gates.get(), 1)
                session.voice_hypothesis("inspect this illustration")
                gate = await asyncio.wait_for(transport.gates.get(), 1)
                self.assertEqual(session.tasks.list(), [])
                self.assertIsNone(session.job)
                self.assertEqual(session.draw_notes, ["existing feedback"])
                self.assertEqual(transport.requests[1]["reasoning_effort"], "xhigh")
                await session.start("inspect this illustration", user=True, voice=True)
                self.assertEqual(len(session.tasks.list()), 1)
                gate.set()
                await asyncio.wait_for(session.job, 2)
                self.assertEqual(len(transport.requests), 2)
                self.assertEqual(session.tasks.list()[0].status, "done")
                self.assertEqual(transport.active, 0)
        finally:
            await session.close()

    async def test_session_stop_discards_before_any_task(self):
        cfg = Config(
            provider="openai-compatible:muse-glimmer-1.5-30b", decider="local", stt="open-webui:ebi", app_notes=False
        )
        cfg.base_urls["openai-compatible"] = "http://127.0.0.1:10002/v1"
        session = Session(cfg, task_ids=itertools.count(100).__next__)
        transport = FakeTransport()
        try:
            session.ring.push(Frame(b"image", 640, 480, session.clock.now()))
            with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
                session.begin_voice_anticipation()
                await asyncio.wait_for(transport.gates.get(), 1)
                session.voice_hypothesis("inspect this illustration")
                await asyncio.wait_for(transport.gates.get(), 1)
                await session.stop(False)
                self.assertEqual(transport.active, 0)
                self.assertEqual(session.tasks.list(), [])
                self.assertIsNone(session.voice_anticipation)
                self.assertIsNone(session.voice_committed)
        finally:
            await session.close()

    async def test_corrected_final_transcript_discards_speculation(self):
        transport = FakeTransport()
        provider = self.make_provider()

        async def build(text):
            return provider, provider.request_payload([Message("user", text)], (), reasoning_effort="xhigh")

        anticipation = VoiceAnticipation(build, lambda *_: None)
        with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
            anticipation.offer("open Notes")
            await asyncio.wait_for(transport.gates.get(), 1)
            self.assertIsNone(await anticipation.take("do not open Notes"))
            self.assertEqual(transport.active, 0)
            self.assertEqual(len(transport.closed), 1)

    async def test_changed_frame_replans_before_execution(self):
        transport = FakeTransport()
        cfg = Config(
            provider="openai-compatible:muse-glimmer-1.5-30b", decider="local", stt="open-webui:ebi", app_notes=False
        )
        cfg.base_urls["openai-compatible"] = "http://127.0.0.1:10002/v1"
        session = Session(cfg, task_ids=itertools.count(100).__next__)
        try:
            session.ring.push(Frame(b"old-image", 640, 480, session.clock.now()))
            with patch.object(OpenAICompatibleProvider, "stream_payload", transport.fake_method()):
                session.begin_voice_anticipation()
                await asyncio.wait_for(transport.gates.get(), 1)
                session.voice_hypothesis("inspect this illustration")
                await asyncio.wait_for(transport.gates.get(), 1)
                session.ring.push(Frame(b"new-image", 640, 480, session.clock.now()))
                await session.start("inspect this illustration", user=True, voice=True)
                gate = await asyncio.wait_for(transport.gates.get(), 1)
                self.assertEqual(len(transport.requests), 3)
                self.assertIn(transport.requests[1], transport.closed)
                self.assertEqual(transport.max_active, 1)
                gate.set()
                await asyncio.wait_for(session.job, 2)
                self.assertEqual(session.tasks.list()[0].status, "done")
        finally:
            await session.close()

    async def test_http_sse_cancellation_closes_response(self):
        provider = self.make_provider()
        started, closed = asyncio.Event(), asyncio.Event()

        class BlockingSSE(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}\n\n'
                started.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        async def build(text):
            return provider, provider.request_payload([Message("user", text)], (), reasoning_effort="xhigh")

        anticipation = VoiceAnticipation(build, lambda *_: None)
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=BlockingSSE())
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with patch("freefall.providers._http.client", return_value=client):
                anticipation.offer("inspect illustration")
                await asyncio.wait_for(started.wait(), 1)
                await anticipation.close()
                self.assertTrue(closed.is_set())

    async def test_other_provider_is_untouched(self):
        cfg = Config(provider="fake:demo", stt="open-webui:ebi")
        session = Session(cfg)
        try:
            session.begin_voice_anticipation()
            self.assertIsNone(session.voice_anticipation)
            provider = OpenAICompatibleProvider("other-model", None, "http://127.0.0.1:10002/v1")
            payload = provider.request_payload([Message("user", "hello")], ())
            self.assertNotIn("cache_prompt", payload)
            self.assertNotIn("n_predict", payload)
        finally:
            await session.close()


if __name__ == "__main__":
    unittest.main()
