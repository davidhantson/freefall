"""One authenticated Open WebUI transcription per spoken Freefall command."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.client import backoff
from websockets.exceptions import ConnectionClosed, InvalidStatus

from ..config import _is_loopback, ws_proxy
from .utterance import clean_transcript


class _VoiceConnection(connect):
    def process_redirect(self, exc):
        # The account token belongs only to the configured Open WebUI host.
        return exc


class OpenWebUISpeech:
    def __init__(self, cfg, model):
        base = cfg.base_url("open-webui")
        parts = urlsplit(base)
        if (
            not parts.hostname
            or parts.query
            or parts.fragment
            or (parts.scheme != "https" and not _is_loopback(parts.hostname))
        ):
            raise ValueError("Set the HTTPS Open WebUI address in Ebi settings")
        self.url = base.replace("http", "ws", 1) + "/api/v1/audio/realtime/transcribe"
        self.key = cfg.api_key("open-webui")
        if not self.key:
            raise ValueError("Set OPEN_WEBUI_API_KEY in Ebi settings")
        self.name = f"open-webui:{model}"
        self.language = cfg.stt_language or "auto"
        self.context = lambda: {"memory": False, "history": []}
        self.trace_headers = dict

    async def stream(self, queue, partial=None):
        # The decoder has no resume cursor. Keep this turn in RAM only. A
        # disconnected, uncommitted decoder can be replaced while recording.
        # Never submit the same commit twice, even if its response was lost.
        frames = []
        committed = False
        visible = 0

        async def send(ws):
            nonlocal committed
            for frame in frames:
                await ws.send(frame)
            while (frame := await queue.get()) is not None:
                if frame:
                    frames.append(frame)
                    await ws.send(frame)
            committed = True
            await ws.send("commit")

        async def receive(ws):
            nonlocal visible
            while True:
                event = json.loads(await ws.recv())
                if event.get("type") == "partial":
                    if not committed and partial and event["samples"] >= visible:
                        visible = event["samples"]
                        await partial(event["text"])
                elif event.get("type") == "final" and committed:
                    if not isinstance(event.get("text"), str) or not clean_transcript(event["text"]):
                        raise RuntimeError("No speech heard")
                    return clean_transcript(event["text"])
                else:
                    raise RuntimeError("Unexpected voice response")

        async def run(ws):
            await ws.send(json.dumps(dict(self.context(), language=self.language)))
            ready = json.loads(await ws.recv())
            if ready.get("type") != "session.updated" or not ready.get("model"):
                raise RuntimeError("Open WebUI did not start transcription")
            sender = asyncio.create_task(send(ws))
            receiver = asyncio.create_task(receive(ws))
            try:
                done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                if sender in done:
                    sender.result()
                return await receiver
            finally:
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)

        headers = {"Authorization": "Bearer " + self.key, **self.trace_headers()}
        delays = backoff(initial_delay=0)
        while True:
            try:
                async with _VoiceConnection(
                    self.url, proxy=ws_proxy(self.url), additional_headers=headers
                ) as ws:
                    return await run(ws)
            except InvalidStatus as exc:
                raise RuntimeError(f"Open WebUI voice refused ({exc.response.status_code})") from None
            except (ConnectionClosed, OSError, TimeoutError) as exc:
                if committed or (isinstance(exc, ConnectionClosed) and exc.rcvd and exc.rcvd.code == 1008):
                    raise RuntimeError("Voice disconnected, command not sent") from None
                # Retry immediately once, then use the transport's backoff.
                # Keep collecting PCM in order. Never let a released command
                # sit in an offline retry loop and run later.
                retry_at = asyncio.get_running_loop().time() + next(delays)
                while True:
                    try:
                        async with asyncio.timeout_at(retry_at):
                            frame = await queue.get()
                    except TimeoutError:
                        break
                    if frame is None:
                        raise RuntimeError("Voice disconnected, command not sent") from None
                    frames.append(frame)
                    if asyncio.get_running_loop().time() >= retry_at:
                        break

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        from .local_conversation import pcm16_16k

        if rate not in (16000, 24000):
            raise ValueError("Ebi needs 16 or 24 kHz mono PCM16")
        queue = asyncio.Queue()
        for start in range(0, len(pcm), rate * 2):
            data = pcm[start : start + rate * 2]
            queue.put_nowait(pcm16_16k(data) if rate == 24000 else data)
        queue.put_nowait(None)
        return await self.stream(queue)


class PushToTalk:
    """Feed the same stream while the talk keys are held. Release owns commit."""

    def __init__(self, stt, partial):
        self.queue = asyncio.Queue()
        self.sent = 0
        self.task = asyncio.create_task(stt.stream(self.queue, partial))

    def feed(self, chunk, audio):
        from .local_conversation import pcm16_16k

        end = len(audio) // 6 * 6
        if end > self.sent:
            self.queue.put_nowait(pcm16_16k(audio[self.sent : end]))
            self.sent = end

    async def take(self):
        self.queue.put_nowait(None)
        return await self.task

    def cancel(self):
        self.task.cancel()
        if self.task.done() and not self.task.cancelled():
            self.task.exception()
