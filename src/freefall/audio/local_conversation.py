"""Continuous, turn-based voice using the configured STT and planner.

No audio model is used. VAD segments the existing PCM stream; provisional
transcripts are display-only and only completed utterances reach the planner.
An optional native transcription WebSocket receives PCM suffixes (not replays).
"""
from __future__ import annotations

import asyncio
import json
import os
from urllib.parse import urlsplit

from .vad import EnergyVAD

RATE = 24000


class LocalConversation:
    def __init__(self, stt, cfg, partial, completed, error):
        self.stt = stt
        self.partial = partial
        self.completed = completed
        self.error = error
        self.interval = cfg.partial_every_s
        self.url = cfg.local_voice_stream_url
        self.key = os.environ.get("FREEFALL_LOCAL_VOICE_STREAM_API_KEY")
        if self.url:
            from ..config import check_base_url

            parts = urlsplit(self.url)
            if parts.scheme not in ("ws", "wss"):
                raise ValueError("Local voice streaming URL must use ws or wss")
            check_base_url("local voice streaming", self.url.replace("ws", "http", 1))
            if not self.key:
                raise ValueError("Set FREEFALL_LOCAL_VOICE_STREAM_API_KEY for streaming STT")
        self.vad = EnergyVAD(rate=RATE)
        self.preview = None
        self.final = None
        self.queue = None
        self.sent = 0
        self.last = 0.0
        self.speaking = False

    def feed(self, pcm):
        # A final may still be recognizing. Do not mix the next turn into it.
        if self.final is not None and not self.final.done():
            return
        for event in self.vad.feed(pcm):
            if event.kind == "start":
                self.speaking = True
                self.last = event.t
                self.sent = 0
                if self.url:
                    self.queue = asyncio.Queue()
                    self._suffix(self.vad.utterance())
                    self.preview = asyncio.create_task(self._stream(self.queue))
            elif event.kind == "speech":
                if self.queue is not None:
                    self._suffix(event.pcm)
                elif event.t - self.last >= self.interval and (self.preview is None or self.preview.done()):
                    self.last = event.t
                    self.preview = asyncio.create_task(self._batch(event.pcm))
            elif event.kind == "end":
                self.speaking = False
                if self.queue is not None:
                    self._suffix(event.pcm)
                    self.queue.put_nowait(None)
                self.final = asyncio.create_task(self._finish(event.pcm, self.preview))
                self.queue = None

    def _suffix(self, pcm):
        if len(pcm) > self.sent:
            self.queue.put_nowait(pcm[self.sent:])
            self.sent = len(pcm)

    async def _batch(self, pcm):
        try:
            text = await self.stt.transcribe(pcm, RATE)
            if self.speaking and text:
                await self.partial(text)
        except Exception:
            # A failed preview cannot turn into a command or discard the final.
            pass

    async def _stream(self, queue):
        from websockets.asyncio.client import connect

        try:
            async with connect(self.url, additional_headers={"Authorization": "Bearer " + self.key}) as ws:
                created = json.loads(await ws.recv())
                if created.get("type") != "session.created":
                    raise RuntimeError("streaming STT did not create a session")
                await ws.send(json.dumps({"type": "session.update", "session": {
                    "sample_rate": RATE, "language": "auto", "word_timestamps": True,
                }}))
                if json.loads(await ws.recv()).get("type") != "session.updated":
                    raise RuntimeError("streaming STT did not accept PCM format")

                async def send():
                    while True:
                        chunk = await queue.get()
                        if chunk is None:
                            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                            return
                        await ws.send(chunk)

                async def receive():
                    text = ""
                    async for raw in ws:
                        event = json.loads(raw)
                        kind = event.get("type")
                        if kind == "error":
                            raise RuntimeError("streaming STT rejected audio")
                        if kind == "conversation.item.input_audio_transcription.delta":
                            if isinstance(event.get("transcript"), str):
                                text = event["transcript"]
                            else:
                                text += event.get("delta", "")
                            if self.speaking and text:
                                await self.partial(text)
                        if kind == "input_audio_buffer.committed":
                            return

                async with asyncio.TaskGroup() as group:
                    group.create_task(send())
                    group.create_task(receive())
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.error("Live transcript unavailable; final recognition continues")

    async def _finish(self, pcm, preview):
        try:
            # A batch partial may still be running; do not start a second
            # recognition on that same backend until the preview has ended.
            if preview is not None and not self.url:
                await asyncio.gather(preview, return_exceptions=True)
            await self.completed(pcm)
        finally:
            if preview is not None and not preview.done():
                preview.cancel()
                await asyncio.gather(preview, return_exceptions=True)
            self.preview = None

    async def close(self):
        """Cancel unfinished audio (stop/disconnect), then accept a fresh turn."""
        self.speaking = False
        self.queue = None
        self.vad = EnergyVAD(rate=RATE)
        current = asyncio.current_task()
        tasks = [t for t in (self.preview, self.final) if t is not None and t is not current and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.preview = None
        if self.final is not current:
            self.final = None
