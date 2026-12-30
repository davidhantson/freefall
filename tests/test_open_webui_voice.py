"""Loopback tests. No microphone, account, model, screen or OS actions."""

import asyncio
import io
import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from PIL import Image
from websockets.asyncio.server import serve

from freefall import instant
from freefall.audio.local_conversation import pcm16_16k
from freefall.audio.stt import make_stt
from freefall.brain.loop import Brain, BrainConfig
from freefall.config import Config
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.server.session import HEADER, Session

PCM = b"\x00\x10\x00\xf0" * 600
MODEL = "whisper-large-v3-turbo"


class Voice(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen, self.buffers, self.events = [], [], []
        self.ready = asyncio.Event()
        self.drop = self.invalid = self.delay = self.premature = False
        self.commits = 0
        self.done = asyncio.Event()
        self.release = asyncio.Event()
        listener = await serve(self.handle, "127.0.0.1", 0)
        self.addAsyncCleanup(listener.wait_closed)
        self.addCleanup(listener.close)
        self.addCleanup(self.release.set)
        self.enterContext(patch.dict(os.environ, {
            "OPEN_WEBUI_API_KEY": "test-account",
            "FREEFALL_OPEN_WEBUI_BASE_URL": f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}",
        }))
        self.cfg = Config(stt="open-webui:" + MODEL, local_voice_enabled=True, decider="local", provider="fake:test")
        self.session = Session(self.cfg)
        self.addAsyncCleanup(self.session.close)
        self.session.start = AsyncMock()
        self.session.warm_connections = Mock()

        async def emit(kind, **data):
            self.events.append((kind, data))
            if kind == "live.transcript" and not data["final"]:
                self.ready.set()

        self.session.emit = emit

    async def handle(self, ws):
        self.assertEqual(ws.request.path, "/api/v1/audio/realtime/transcribe")
        self.assertEqual(ws.request.headers["Authorization"], "Bearer test-account")
        self.seen.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "session.updated", "model": MODEL}))
        audio = bytearray()
        self.buffers.append(audio)
        async for message in ws:
            if isinstance(message, bytes):
                audio.extend(message)
                if self.drop and len(self.buffers) == 1:
                    await ws.close(code=1011)
                    self.done.set()
                    return
                if self.premature:
                    await ws.send(json.dumps({"type": "final", "text": "open"}))
                    return
                await ws.send(json.dumps({"type": "partial", "text": "open", "samples": len(audio) // 2}))
            else:
                self.assertEqual(message, "commit")
                self.commits += 1
                self.done.set()
                if self.delay:
                    await self.release.wait()
                    if ws.close_code is not None:
                        return
                await ws.send(json.dumps({"type": "final", "text": "" if self.invalid else "Open Ebi niet"}))
                return

    def send(self, data=PCM):
        self.session.media(HEADER.pack(2, 0, 0) + data)

    async def end(self):
        await self.session.receive('{"type":"input.audio.end","data":{}}')
        await asyncio.wait_for(self.session.transcription, 3)

    async def test_push_to_talk_streams_once_and_only_final_can_plan(self):
        self.send(bytes(len(PCM)))
        self.assertIsNone(self.session.early)
        self.send()
        await asyncio.wait_for(self.ready.wait(), 3)
        self.session.start.assert_not_awaited()
        self.send()
        await self.end()
        self.assertEqual(self.buffers, [pcm16_16k(bytes(len(PCM)) + PCM * 2)])
        self.assertEqual(self.commits, 1)
        self.assertFalse(self.seen[0]["memory"])
        self.session.start.assert_awaited_once_with("Open Ebi niet", user=True)

    async def test_vad_turn(self):
        await self.session.local_voice_start()
        for _ in range(12):
            self.send()
        await asyncio.wait_for(self.ready.wait(), 3)
        self.session.start.assert_not_awaited()
        for _ in range(14):
            self.send(bytes(len(PCM)))
        await asyncio.wait_for(self.session.local_voice.final, 3)
        self.assertEqual(self.commits, 1)
        self.session.start.assert_awaited_once_with("Open Ebi niet", user=True)

    async def test_disconnect_before_commit_replays_audio_once(self):
        self.drop = True
        self.send()
        await asyncio.wait_for(self.done.wait(), 3)
        self.send()
        await asyncio.wait_for(self.ready.wait(), 3)
        await self.end()
        self.assertEqual(self.buffers[-1], pcm16_16k(PCM * 2))
        self.assertEqual(self.commits, 1)
        self.session.start.assert_awaited_once()

    async def test_empty_final_never_promotes_partial(self):
        self.invalid = True
        self.send()
        await asyncio.wait_for(self.ready.wait(), 3)
        await self.end()
        self.session.start.assert_not_awaited()
        self.assertFalse(any(data.get("speech_fallback") for _, data in self.events))

    async def test_early_final_refused(self):
        self.premature = True
        self.send()
        await asyncio.wait_for(asyncio.wait([self.session.early.task]), 3)
        await self.end()
        self.session.start.assert_not_awaited()

    async def test_escape_during_commit(self):
        self.delay = True
        self.send()
        await self.session.receive('{"type":"input.audio.end","data":{}}')
        await asyncio.wait_for(self.done.wait(), 3)
        await self.session.stop()
        self.release.set()
        self.assertTrue(self.session.transcription.done())
        self.session.start.assert_not_awaited()

    async def test_context_isolated_and_opt_out(self):
        s = self.session
        await s.receive('{"type":"memory.set","data":{"text":"private preference","enabled":true}}')
        s._history = [(s.clock.now(), mode, q, "ok", user) for mode, q, user in [
            ("guide", "other", True), ("dry-run", "machine", False), ("dry-run", "Ebi", True)
        ]]
        self.send()
        await self.end()
        self.assertEqual(self.seen[0]["history"], [{"role": "user", "content": "Ebi"},
                                                   {"role": "assistant", "content": "ok"}])
        self.assertNotIn("private preference", str(self.seen))
        await s.receive('{"type":"memory.set","data":{"text":"","enabled":false}}')
        self.assertEqual(s.voice_context(), {"memory": False, "history": []})

    def test_refuse_account_token_to_plaintext_lan(self):
        with patch.dict(os.environ, {"FREEFALL_OPEN_WEBUI_BASE_URL": "http://voice.test",
                                     "FREEFALL_ALLOW_CLEARTEXT_BASE_URL": "1"}):
            with self.assertRaises(ValueError):
                make_stt(self.cfg.stt, self.cfg)

    def test_glimmer_planner_profile(self):
        provider = OpenAICompatibleProvider("muse-glimmer-1.5-30b", None, "http://localhost/v1")
        brain = Mock(cfg=BrainConfig(planner_profile="high"), provider=provider, _planner_rethink=False)
        self.assertEqual(Brain._planner_options(brain, 1)["reasoning_effort"], "xhigh")
        self.assertEqual(Brain._planner_options(brain, 2)["reasoning_effort"], "low")
        brain._planner_rethink = True
        self.assertEqual(Brain._planner_options(brain, 3)["reasoning_effort"], "xhigh")
        self.assertTrue(provider.payload([], [], 10)["stream"])

    async def test_dutch_negation_reaches_the_planner_intact(self):
        self.assertEqual(instant.match("Open Ebi").text, "Ebi")
        for text in ("Open Ebi niet.", "Open geen tabblad", "Open dat nooit"):
            self.assertIsNone(instant.match(text))
        s = self.session
        s.start = Session.start.__get__(s)
        s.ws = Mock()
        s.local = False
        emit = s.emit

        async def client_event(kind, **data):
            await emit(kind, **data)
            if kind == "computer.commands":
                results = [dict(cmd_id=cmd["cmd_id"], at=1, ok=True) for cmd in data["cmds"]]
                await s.receive(json.dumps({"type": "computer.command.results", "data": {"results": results}}))

        s.emit = client_event
        s.cfg.provider = "openai-compatible:muse-glimmer-1.5-30b"
        s.cfg.planner_profile = "high"
        s.cfg.base_urls["openai-compatible"] = "http://127.0.0.1:10002/v1"
        self.assertEqual(s.mode, "dry-run")
        self.assertEqual(s.cfg.decider, "local")
        calls = []

        def response(request):
            calls.append(json.loads(request.content))
            pieces = ['done "', "Ik laat Ebi dicht.", '"\n']
            events = [{"choices": [{"delta": {"content": piece}}]} for piece in pieces]
            reply = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=reply)

        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            with patch("freefall.providers._http.client", return_value=client):
                self.send()
                await asyncio.wait_for(self.ready.wait(), 3)
                self.assertFalse(calls)
                frame = io.BytesIO()
                Image.new("RGB", (800, 480), "gray").save(frame, "JPEG")
                s.media(HEADER.pack(1, s.clock.now(), 1) + frame.getvalue())
                await self.end()
                if s.job:
                    await asyncio.wait_for(s.job, 4)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["stream"])
        self.assertEqual(calls[0]["reasoning_effort"], "xhigh")
        self.assertIn("Open Ebi niet", str(calls[0]["messages"]))
        self.assertIn("image_url", str(calls[0]["messages"]))
        self.assertTrue(any(d.get("state") == "done" for k, d in self.events if k == "task.updated"))
        commands = [cmd for k, d in self.events if k == "computer.commands" for cmd in d["cmds"]]
        self.assertEqual([cmd["line"].split()[0] for cmd in commands], ["done"])
        self.assertFalse(s.acted)
