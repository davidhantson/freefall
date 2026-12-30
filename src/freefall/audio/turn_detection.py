"""Local speech endpointing using Silero ONNX and Smart Turn v3.2.

The thresholds and reopen windows follow Speech-to-Speech v1.1.0, used by
Ebi. Unlike conversational speculative responses, desktop actions cannot
be recalled, so no final command is emitted during a reopen window.

References:
https://github.com/huggingface/speech-to-speech/blob/v1.1.0/src/speech_to_speech/VAD/smart_turn.py
https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from .vad import VADEvent

RATE = 24000
MODEL_RATE = 16000
FRAME_SAMPLES = 768  # 32 ms at the client rate, 512 samples at 16 kHz
FRAME_BYTES = FRAME_SAMPLES * 2
SILENCE_MS = 64
MIN_SPEECH_MS = 384
PRE_ROLL_MS = 500
COMPLETE_GRACE_MS = 800
INCOMPLETE_GRACE_MS = 2000

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class Silero:
    """The official stateful ONNX interface, without PyTorch."""

    def __init__(self, path, convert):
        import numpy as np

        self.np = np
        self.session = _session(path)
        self.convert = convert
        self.reset()

    def reset(self):
        self.state = self.np.zeros((2, 1, 128), dtype=self.np.float32)
        self.context = self.np.zeros((1, 64), dtype=self.np.float32)

    def probability(self, pcm):
        np = self.np
        samples = np.frombuffer(self.convert(pcm), dtype="<i2").astype(np.float32) / 32768
        data = np.concatenate((self.context, samples.reshape(1, -1)), axis=1)
        probability, self.state = self.session.run(
            None,
            {
                "input": data,
                "state": self.state,
                "sr": np.array(MODEL_RATE, dtype=np.int64),
            },
        )
        self.context = data[:, -64:]
        return float(probability.reshape(-1)[0])


class SmartTurn:
    """Same Whisper feature extraction and CPU model as upstream v3.2."""

    def __init__(self, path, convert):
        import numpy as np
        from transformers import WhisperFeatureExtractor

        self.np = np
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.features = WhisperFeatureExtractor(chunk_length=8)
        self.convert = convert

    def complete(self, pcm):
        np = self.np
        # The model accepts the last eight seconds; left padding matches
        # its training and the upstream Speech-to-Speech analyzer.
        pcm = pcm[-8 * RATE * 2 :]
        audio = np.frombuffer(self.convert(pcm), dtype="<i2").astype(np.float32) / 32768
        length = MODEL_RATE * 8
        audio = np.pad(audio, (max(0, length - audio.size), 0))[-length:]
        features = self.features(
            audio,
            sampling_rate=MODEL_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=length,
            truncation=True,
            do_normalize=True,
        )
        result = self.session.run(None, {self.input_name: np.asarray(features.input_features, dtype=np.float32)})
        p = float(np.asarray(result[0]).reshape(-1)[0])
        if not np.isfinite(p):
            raise RuntimeError("Smart Turn returned a nonfinite probability")
        log.info("Smart Turn: completion probability %.3f", p)
        return p > 0.5


class SmartTurnVAD:
    """Accumulate one utterance across pauses; emit final only after grace."""

    def __init__(self, silero, smart):
        self.silero = silero
        self.smart = smart
        self.reset()

    def reset(self):
        self.silero.reset()
        self.pending = bytearray()
        self.pre = bytearray()
        self.audio = bytearray()
        self.started = False
        self.speech_samples = 0
        self.silence_samples = 0
        self.idle_samples = 0
        self.deadline = None
        self.elapsed = 0

    @staticmethod
    def _samples(ms):
        return ms * RATE // 1000

    def _remember(self, pcm):
        self.pre.extend(pcm)
        del self.pre[: max(0, len(self.pre) - self._samples(PRE_ROLL_MS) * 2)]

    def _next_turn(self):
        self.audio.clear()
        self.started = False
        self.speech_samples = 0
        self.silence_samples = 0
        self.deadline = None
        self.idle_samples = 0
        self.silero.reset()

    def utterance(self):
        return bytes(self.audio)

    def feed(self, pcm):
        self.pending.extend(pcm)
        events = []
        while len(self.pending) >= FRAME_BYTES:
            chunk = bytes(self.pending[:FRAME_BYTES])
            del self.pending[:FRAME_BYTES]
            self.elapsed += FRAME_SAMPLES
            events.extend(self._frame(chunk))
        return events

    def _frame(self, frame):
        t = self.elapsed / RATE
        p = self.silero.probability(frame)
        if not self.audio:
            if p < 0.6:
                self._remember(frame)
                self.idle_samples += FRAME_SAMPLES
                if self.idle_samples >= self._samples(PRE_ROLL_MS):
                    self.silero.reset()
                    self.idle_samples = 0
                return []
            self.audio.extend(self.pre)
            self.pre.clear()
        self.audio.extend(frame)
        if p >= 0.45:
            self.speech_samples += FRAME_SAMPLES
            self.silence_samples = 0
            self.deadline = None  # resumed speech: same utterance, not a new task
        else:
            self.silence_samples += FRAME_SAMPLES

        if not self.started:
            if self.speech_samples >= self._samples(MIN_SPEECH_MS):
                self.started = True
                return [VADEvent("start", bytes(self.audio), t)]
            if self.silence_samples >= self._samples(SILENCE_MS):
                self._remember(self.audio)
                self._next_turn()
            return []

        if self.deadline is None and self.silence_samples >= self._samples(SILENCE_MS):
            # The classifier is called at a speech-to-silence boundary,
            # never on every chunk. Even "complete" has the native reopen
            # window before this irreversible action pipeline can commit.
            try:
                complete = self.smart.complete(bytes(self.audio))
            except Exception:
                # Do not silently execute a fragment if the selected detector fails.
                log.exception("Smart Turn inference failed")
                self._next_turn()
                return [VADEvent("error", t=t)]
            grace = COMPLETE_GRACE_MS if complete else INCOMPLETE_GRACE_MS
            self.deadline = self.silence_samples + self._samples(grace)

        data = bytes(self.audio)
        if self.deadline is not None and self.silence_samples >= self.deadline:
            self._next_turn()
            return [VADEvent("end", data, t)]
        return [VADEvent("speech", data, t)]


def load_detector(model_dir, convert):
    root = Path(model_dir).expanduser()
    try:
        silero = Silero(root / "silero_vad.onnx", convert)
        smart = SmartTurn(root / "smart-turn-v3.2-cpu.onnx", convert)
        # Check both model/input contracts with one warmup, not guessed.
        silero.probability(bytes(FRAME_BYTES))
        silero.reset()
        smart.complete(bytes(RATE * 2))
    except Exception as exc:
        raise RuntimeError(
            "Cannot load Silero and Smart Turn: " + type(exc).__name__ + ". Check the installed turn models."
        ) from exc
    return SmartTurnVAD(silero, smart)
