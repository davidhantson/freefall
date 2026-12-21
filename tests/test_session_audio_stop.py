"""A push-to-talk recognizer can take time to close after cancellation."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from freefall.config import Config
from freefall.providers.fake import FakeProvider
from freefall.server.session import HEADER, Session

from test_server import frame


@pytest.mark.parametrize("scope", ["escape", "user-input"])
def test_stop_cancels_the_planner_before_waiting_for_speech_cleanup(monkeypatch, scope):
    async def run():
        planning = asyncio.Event()
        transcribing = asyncio.Event()
        cleaning_up = asyncio.Event()
        settled = asyncio.Event()
        commands = []

        class Planner(FakeProvider):
            async def stream(self, *args, **kwargs):
                planning.set()
                await cleaning_up.wait()
                yield "click 12 20\n"

        async def transcribe(pcm, rate):
            transcribing.set()
            try:
                await asyncio.Future()
            finally:
                # Hold cleanup until the planner exits or sends the late command.
                cleaning_up.set()
                await settled.wait()

        async def send(raw):
            event = json.loads(raw)
            if event["type"] == "computer.commands":
                commands.extend(c["line"] for c in event["data"]["cmds"])
                settled.set()

        monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: Planner())
        monkeypatch.setattr("freefall.server.session.make_stt", lambda *_: SimpleNamespace(transcribe=transcribe))
        session = Session(Config(provider="fake", decider="fake", stt="fake"), ws=SimpleNamespace(send=send))
        try:
            await session.receive(frame())
            task = await session.start("find the calendar", user=True)
            session.job.add_done_callback(lambda _: settled.set())
            await planning.wait()
            await session.receive(HEADER.pack(2, 0.6, 1) + b"\x00\x20" * 2400)
            await session.receive(json.dumps({"type": "input.audio.end", "data": {}}))
            await transcribing.wait()
            nack = {"scope": scope, "cmd_ids": [], "released": ["shift"] if scope == "user-input" else []}
            await session.receive(json.dumps({"type": "computer.input.nack", "data": nack}))

            assert not commands
            assert session.job.done() and session.transcription.done()
            assert session.describe(session.tasks.get(task["task_id"]))["state"] == "stopped"
            assert not session.pending and not session.turn_busy()
        finally:
            settled.set()
            await session.close()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_local_voice_waits_for_active_task_then_accepts_fresh_audio():
    from unittest.mock import AsyncMock, Mock

    async def run():
        session = Session(Config(provider="fake", decider="fake", stt="fake"))
        session.emit = AsyncMock()
        session.start = AsyncMock()
        voice = SimpleNamespace(feed=Mock(), close=AsyncMock())
        session.local_voice = voice
        session.job = asyncio.create_task(asyncio.sleep(60))
        packet = HEADER.pack(2, 0.6, 1) + b"\x00\x20" * 2400
        try:
            session.media(packet)
            voice.feed.assert_not_called()
            await session.local_voice_partial("late partial")
            await session.listen(b"", transcript="stop", local_request=True)
            await session.listen(b"", transcript="late command", local_request=True)
            session.emit.assert_not_awaited()
            session.start.assert_not_awaited()
            assert not session.job.done()

            await session.stop()
            voice.close.assert_awaited_once()
            assert not session.turn_busy()
            session.emit.reset_mock()
            session.media(packet)
            voice.feed.assert_called_once_with(packet[HEADER.size:])
            await session.local_voice_partial("new partial")
            await session.listen(b"", transcript="Open Finder", local_request=True)
            session.start.assert_awaited_once_with("Open Finder", user=True)
            assert session.emit.await_count == 2

            await session.live_stop()
            session.emit.reset_mock()
            await session.local_voice_partial("stale after mic off")
            await session.listen(b"", transcript="stale final", local_request=True)
            session.emit.assert_not_awaited()
        finally:
            await session.close()

    asyncio.run(run())
