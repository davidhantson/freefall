"""Offline contract of the local voice lane: no real model or microphone."""

import asyncio
import json
import os
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

from freefall.audio.local_conversation import LocalConversation, RATE, STREAM_RATE, pcm16_16k, normalize_transcript


def chunk(level):
    return struct.pack("<h", level) * (RATE // 20)


async def feed(voice, level, count):
    for _ in range(count):
        voice.feed(chunk(level))
        await asyncio.sleep(0)


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.01)


class FakeSTT:
    async def transcribe(self, pcm, rate):
        assert rate == RATE
        return "partial"


class LocalVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_is_display_only_and_one_final_per_turn(self):
        partials, finals, errors = [], [], []

        async def partial(text):
            partials.append(text)

        async def completed(pcm):
            finals.append(pcm)

        async def error(message):
            errors.append(message)

        voice = LocalConversation(
            FakeSTT(), SimpleNamespace(partial_every_s=0.2, local_voice_stream_url=""), partial, completed, error
        )
        await feed(voice, 0, 10)
        await feed(voice, 8000, 16)
        await until(lambda: partials)
        self.assertFalse(finals)
        await feed(voice, 0, 14)
        await until(lambda: len(finals) == 1)
        await feed(voice, 0, 20)
        self.assertEqual(len(finals), 1)
        await feed(voice, 8000, 16)
        await feed(voice, 0, 14)
        await until(lambda: len(finals) == 2)
        await voice.close()
        self.assertFalse(errors)

    async def test_stop_discards_unfinished_utterance(self):
        finals = []

        async def partial(text):
            pass

        async def completed(pcm):
            finals.append(pcm)

        voice = LocalConversation(
            FakeSTT(), SimpleNamespace(partial_every_s=0.2, local_voice_stream_url=""), partial, completed, partial
        )
        await feed(voice, 8000, 12)
        await voice.close()
        await feed(voice, 0, 20)
        self.assertFalse(finals)
        await voice.close()

    async def test_agreement_skips_model_call(self):
        self.assertEqual(await normalize_transcript(None, "Open Gmail.", "open gmail"), "Open Gmail.")

    async def test_noise_tags_cannot_override_valid_second_recognizer(self):
        self.assertEqual(await normalize_transcript(None, "[BLANK_AUDIO]", "Open Gmail"), "Open Gmail")
        self.assertEqual(await normalize_transcript(None, "Open Gmail", "(silence)"), "Open Gmail")

    async def test_empty_stream_final_keeps_current_committed_hypothesis(self):
        from websockets.asyncio.server import serve

        async def server(ws):
            await ws.send(json.dumps({"type": "session.created"}))
            await ws.recv()
            await ws.send(json.dumps({"type": "session.updated"}))
            async for msg in ws:
                if isinstance(msg, bytes):
                    await ws.send(
                        json.dumps(
                            {"type": "conversation.item.input_audio_transcription.delta", "transcript": "Open Gmail"}
                        )
                    )
                else:
                    await ws.send(
                        json.dumps({"type": "conversation.item.input_audio_transcription.completed", "transcript": ""})
                    )
                    return

        class BlankSTT:
            async def transcribe(self, pcm, rate):
                return "[BLANK_AUDIO]"

        errors, partials = [], []

        async def partial(text):
            partials.append(text)

        async def error(message):
            errors.append(message)

        async with serve(server, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            with patch.dict(os.environ, {"FREEFALL_LOCAL_VOICE_STREAM_API_KEY": "test"}):
                v = LocalConversation(
                    BlankSTT(),
                    SimpleNamespace(
                        partial_every_s=0.2, local_voice_normalize=True, local_voice_stream_url=f"ws://127.0.0.1:{port}"
                    ),
                    partial,
                    partial,
                    error,
                )
            self.assertEqual(await v.recognize(chunk(8000)), "Open Gmail")
            self.assertFalse(errors)

    async def test_failed_stream_does_not_discard_successful_primary(self):
        async def partial(text):
            pass

        errors = []

        async def error(message):
            errors.append(message)

        with patch.dict(os.environ, {"FREEFALL_LOCAL_VOICE_STREAM_API_KEY": "test"}):
            v = LocalConversation(
                FakeSTT(),
                SimpleNamespace(
                    partial_every_s=0.2, local_voice_normalize=True, local_voice_stream_url="ws://127.0.0.1:1"
                ),
                partial,
                partial,
                error,
            )

        async def failed_stream(queue):
            raise RuntimeError("disconnected")

        with patch.object(v, "_stream", side_effect=failed_stream):
            self.assertEqual(await v.recognize(chunk(8000)), "partial")
        self.assertFalse(errors)

    async def test_normalization_uses_existing_planner_without_reasoning(self):
        import httpx

        cfg = SimpleNamespace(
            provider="openai-compatible:existing-model",
            api_key=lambda _: "test-key",
            base_url=lambda _: "http://127.0.0.1:10001/v1",
            local_voice_hotwords="Gmail,Microsoft Edge",
        )
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            self.assertEqual(request.url.path, "/v1/chat/completions")
            return httpx.Response(200, json={"choices": [{"message": {"content": "Open Gmail in Microsoft Edge"}}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            result = await normalize_transcript(cfg, "Open je mail in Microsoft Etch", "Open Gmail in Microsoft Edge")
        self.assertEqual(result, "Open Gmail in Microsoft Edge")
        self.assertEqual(seen[0]["model"], "existing-model")
        self.assertFalse(seen[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(seen[0]["strata_checkpoint"])

    async def test_native_websocket_sends_suffixes_not_replayed_prefixes(self):
        from websockets.asyncio.server import serve

        received = bytearray()
        partials, finals, errors = [], [], []
        committed = asyncio.Event()

        async def server(ws):
            await ws.send(json.dumps({"type": "session.created"}))
            update = json.loads(await ws.recv())
            self.assertEqual(update["session"]["sample_rate"], STREAM_RATE)
            self.assertEqual(update["session"]["language"], "nl-NL")
            await ws.send(json.dumps({"type": "session.updated"}))
            async for msg in ws:
                if isinstance(msg, bytes):
                    received.extend(msg)
                    if len(received) == len(msg):
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.delta",
                                    "delta": "open",
                                }
                            )
                        )
                else:
                    self.assertEqual(json.loads(msg)["type"], "input_audio_buffer.commit")
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Open Gmail in Microsoft Edge",
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "input_audio_buffer.committed"}))
                    committed.set()
                    return

        async def partial(text):
            partials.append(text)

        async def completed(pcm, text):
            await committed.wait()
            finals.append((pcm, text))

        async def error(message):
            errors.append(message)

        async with serve(server, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            with patch.dict(os.environ, {"FREEFALL_LOCAL_VOICE_STREAM_API_KEY": "test-key"}):
                voice = LocalConversation(
                    FakeSTT(),
                    SimpleNamespace(
                        partial_every_s=1,
                        local_voice_normalize=True,
                        stt_language="nl",
                        local_voice_stream_url=f"ws://127.0.0.1:{port}/v1/audio/transcriptions/realtime",
                    ),
                    partial,
                    completed,
                    error,
                )
            await feed(voice, 0, 8)
            await feed(voice, 8000, 8)
            await until(lambda: partials)
            self.assertEqual(partials, ["open"])
            self.assertFalse(finals)
            with patch(
                "freefall.audio.local_conversation.normalize_transcript",
                new_callable=AsyncMock,
                return_value="Open Gmail in Microsoft Edge",
            ) as normalize:
                await feed(voice, 8000, 8)
                await feed(voice, 0, 14)
                await until(lambda: finals)
                normalize.assert_awaited_once_with(voice.cfg, "partial", "Open Gmail in Microsoft Edge")
            self.assertEqual(bytes(received), pcm16_16k(finals[0][0]))
            self.assertEqual(finals[0][1], "Open Gmail in Microsoft Edge")
            self.assertFalse(errors)
            await voice.close()


if __name__ == "__main__":
    unittest.main()


def test_nelf_uses_independent_endpoint_and_credential(monkeypatch):
    from freefall.audio.stt import make_stt
    from freefall.config import Config

    monkeypatch.setenv("FREEFALL_NELF_BASE_URL", "http://127.0.0.1:8767/v1")
    monkeypatch.setenv("FREEFALL_OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:10002/v1")
    monkeypatch.setenv("NELF_API_KEY", "test-nelf")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "test-planner")
    cfg = Config(stt_language="nl")
    stt = make_stt("nelf:nelfproject/NeLF_S2T_Pytorch", cfg)
    assert stt.base_url == "http://127.0.0.1:8767/v1"
    assert stt._key == "test-nelf"
    assert cfg.api_key("openai-compatible") == "test-planner"
    assert stt.form()["language"] == "nl"
