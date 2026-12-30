"""Endpointing regressions using deterministic acoustic probabilities.

The real model contracts are tested by the installation warmup on the owner
Mac; these tests exercise turn retention and action timing without weights.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from freefall.audio.turn_detection import SmartTurnVAD, FRAME_BYTES
from freefall.audio.local_conversation import LocalConversation

VOICE = b"\x00\x40" * (FRAME_BYTES // 2)
SILENCE = bytes(FRAME_BYTES)


class SileroFake:
    def reset(self):
        pass

    def probability(self, pcm):
        return 0.9 if pcm == VOICE else 0.05


class SmartFake:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.calls = 0

    def complete(self, pcm):
        self.calls += 1
        return next(self.decisions)


def feed(vad, chunk, frames):
    return [event for _ in range(frames) for event in vad.feed(chunk)]


class EndpointTests(unittest.TestCase):
    def test_incomplete_pause_preserves_one_utterance(self):
        smart = SmartFake(False, True)
        vad = SmartTurnVAD(SileroFake(), smart)
        first = feed(vad, VOICE, 20)
        self.assertEqual(sum(event.kind == "start" for event in first), 1)
        self.assertFalse(any(event.kind == "end" for event in feed(vad, SILENCE, 35)))
        second = feed(vad, VOICE, 20)
        self.assertFalse(any(event.kind == "start" for event in second))
        tail = feed(vad, SILENCE, 30)
        ends = [event for event in tail if event.kind == "end"]
        self.assertEqual(len(ends), 1)
        self.assertIn(VOICE * 20 + SILENCE * 35 + VOICE * 20, ends[0].pcm)
        self.assertEqual(smart.calls, 2)

    def test_complete_hypothesis_still_waits_for_reopening(self):
        vad = SmartTurnVAD(SileroFake(), SmartFake(True, True))
        feed(vad, VOICE, 20)
        self.assertFalse(any(event.kind == "end" for event in feed(vad, SILENCE, 16)))
        feed(vad, VOICE, 20)
        self.assertEqual(sum(event.kind == "end" for event in feed(vad, SILENCE, 30)), 1)

    def test_incomplete_timeout_matches_native_grace(self):
        vad = SmartTurnVAD(SileroFake(), SmartFake(False))
        feed(vad, VOICE, 20)
        self.assertFalse(any(event.kind == "end" for event in feed(vad, SILENCE, 63)))
        self.assertEqual(sum(event.kind == "end" for event in feed(vad, SILENCE, 4)), 1)

    def test_continuous_speech_never_split_at_twenty_seconds(self):
        vad = SmartTurnVAD(SileroFake(), SmartFake())
        for _ in range(700):
            self.assertFalse(any(event.kind == "end" for event in vad.feed(VOICE)))

    def test_failed_classifier_does_not_finalize(self):
        vad = SmartTurnVAD(SileroFake(), SmartFake())
        feed(vad, VOICE, 20)
        with self.assertLogs("freefall.audio.turn_detection", level="ERROR"):
            events = feed(vad, SILENCE, 3)
        self.assertTrue(any(event.kind == "error" for event in events))
        self.assertFalse(any(event.kind == "end" for event in events))


class VoiceIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_planner_commit_before_turn_is_complete(self):
        class STT:
            async def transcribe(self, pcm, rate):
                return "Open Gmail in Edge"

        tasks = []

        async def partial(text):
            pass

        async def completed(pcm):
            tasks.append(pcm)

        async def error(message):
            self.fail(message)

        detector = SmartTurnVAD(SileroFake(), SmartFake(False, True))
        with patch("freefall.audio.turn_detection.load_detector", return_value=detector):
            voice = LocalConversation(
                STT(),
                SimpleNamespace(local_voice_turn_model_dir="test", partial_every_s=0.32, local_voice_stream_url=""),
                partial,
                completed,
                error,
            )
        for chunk, frames in [(VOICE, 20), (SILENCE, 35), (VOICE, 20)]:
            for _ in range(frames):
                voice.feed(chunk)
                await asyncio.sleep(0)
            self.assertFalse(tasks)
        for _ in range(30):
            voice.feed(SILENCE)
            await asyncio.sleep(0)
        await voice.final
        self.assertEqual(len(tasks), 1)
        self.assertIn(VOICE * 20 + SILENCE * 35 + VOICE * 20, tasks[0])
        await voice.close()


if __name__ == "__main__":
    unittest.main()
