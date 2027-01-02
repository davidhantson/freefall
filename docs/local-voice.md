# Local voice in the Ebison fork

The Ebi profile uses Freefall's microphone, local turn detection, shared
Whisper Turbo and VoiceIO through Open WebUI, and the configured Muse-Glimmer
planner. A partial transcript may start inference. Only a final transcript
can authorize planning for execution, subject to Freefall's action checks.

## Install or update the Mac app

Run `make install` once from this fork (and again for future updates). Quit
the previous Freefall app first. This builds the existing signed app and brain,
installs the local endpoint-detection models, and installs the app in
Applications. Open **Freefall** via Spotlight. The app starts its own brain;
no Terminal session, shell exports or separately launched brain are required.

The first Ebi install selects Ebi and automatic brain startup. It imports
missing endpoint settings from the user's TOML or shell. Updates keep existing
preferences. In **Settings > Models**, check the inference endpoint and the
HTTPS Open WebUI site address. Save the two credentials in the Keychain
using the API keys picker (`OPENAI_COMPATIBLE_API_KEY` and
`OPEN_WEBUI_API_KEY`). Use only endpoints you control.

Ebi streams PCM to the authenticated `/api/v1/audio/realtime/transcribe`
WebSocket. The server delivers provisional text and one final transcription
with VoiceIO corrections. The existing Memory preference controls whether
recent conversation and authorized vocabulary can be used. Ebi does not run
a second recognizer or a second transcript normalization pass. Glimmer uses
the local decider, norm1000 and Accessibility first, with `xhigh` for initial
planning and recovery and `low` for execution steps.

## Using Ebi

- Click Local voice or press the configured Talk shortcut once to listen and again to stop. The microphone button records one request. Other profiles retain the native hold-to-talk shortcut.
- The companion displays provisional text while listening. Continuous mode waits for turn detection before committing the request and remains on for the next turn.
- Audio is suppressed during task execution. A second command is not queued. Use double Escape for an emergency stop. Native approvals, Drive and takeover still apply.
- Build the app and brain together. Audio goes to the configured Open WebUI service. Keep credentials and installation-specific addresses out of the repository.

## Optional standalone recognizers (manual CLI clients only)

These settings apply to a separate CLI setup. They are unnecessary for Ebi.

Keep the existing working STT and planner settings. Add to the **owner-controlled** environment of the brain:

```sh
export FREEFALL_LOCAL_VOICE_ENABLED=1
```

With only that setting, interim transcripts use the configured STT on growing audio snapshots. This is not streaming ASR and may be slow. For a stateful streaming STT compatible with the native PCM WebSocket protocol (session.created, session.update, binary PCM16, transcription.delta and input_audio_buffer.commit), optionally set:

```sh
export FREEFALL_LOCAL_VOICE_STREAM_URL="wss://your-stt-host/v1/audio/transcriptions/realtime"
```

Provide its existing bearer credential through the process environment as `FREEFALL_LOCAL_VOICE_STREAM_API_KEY`; do not commit it. The existing brain cleartext opt-in applies for private HTTP/WS endpoints. Streaming receives 16 kHz PCM and only the new audio suffix after the first VAD pre-roll. The existing configured STT independently recognizes the final utterance. To combine both final hypotheses using the already configured OpenAI-compatible planner, set `FREEFALL_LOCAL_VOICE_NORMALIZE=1`. This uses a low-reasoning Glimmer transcript restoration request only when the hypotheses disagree; no extra inference model or service is required. Set `FREEFALL_STT_LANGUAGE=nl` for Dutch, and optionally `FREEFALL_LOCAL_VOICE_HOTWORDS` to a comma-separated list of terms. The final restored text is the only input to the action planner. This integrates the same STT endpoints and normalization approach, not the internally authenticated Open WebUI conversation transport.

## Verification

`python -m pytest tests/test_local_conversation.py` tests VAD turn boundaries, provisional vs final callbacks, cancellation and native binary suffix delivery using a fake recognizer and a loopback WebSocket. Test actual native STT and the macOS app with your own endpoints separately.

## Ebi-compatible endpoint detection

Run `bash scripts/install-turn-detection.sh` for the one-time model install and actual ONNX warmup. Then set `FREEFALL_LOCAL_VOICE_TURN_MODEL_DIR` to a directory containing the official
`silero_vad.onnx` and `smart-turn-v3.2-cpu.onnx`. Install Transformers (Whisper
feature extraction) into the same brain environment. NumPy and ONNX Runtime
are provided by the existing local speech installation. These models run on
CPU, not an external server. No audio is sent to a model download provider.

This selects the Silero/Smart Turn model pair and upstream Speech-to-Speech
v1.1.0 thresholds used by Ebi. A silence boundary starts an 800 ms grace for a
complete turn or 2000 ms for an incomplete turn. Resumed speech cancels that
boundary and extends the same audio and recognition stream. Unlike the OWUI
conversation backend, Freefall starts no desktop action until that grace ends.
A long continuous utterance is not force-split by the previous 20-second
energy-gate limit. The older EnergyVAD remains available when no directory is
configured. An explicitly configured but unusable detector reports an error.

Weights: https://github.com/snakers4/silero-vad and https://huggingface.co/pipecat-ai/smart-turn-v3.

## Glimmer anticipatory planning

With the configured `openai-compatible:muse-glimmer...` planner and
`open-webui:...` speech transport, Freefall starts native cache preparation at
microphone activation (first PCM for push-to-talk) or a new continuous voice
turn. It sends the ordinary planner context and available observation using
`cache_prompt: true`, `n_predict: 0` and a one-token bound for servers that
ignore the native parameter. This is a separate inference request, not
incremental modification of an already running llama-server stream.

New Whisper hypotheses are provisional until the final transcript. The latest
hypothesis can start the ordinary first-turn reasoning request while speech
continues; a superseded request is cancelled and closed before its replacement.
The Open WebUI partial protocol exposes a full provisional text, not a
separate stability flag or token cursor. The server reuses the common prompt
prefix whenever its native cache permits it. The model still receives the
full original context, including the image and accessibility data where
applicable. No slot is reserved and no server setting is changed.

No speculative output enters the action parser. On final transcription only
the identical full planner request (including observation, context and effort)
can adopt the buffered stream; otherwise the committed planner runs normally
with native prefix caching. Instant commands, stop, routines, permissions and
the existing action gate retain their normal behavior. Changes to screen
observations, speech and context can therefore invalidate a candidate.

Existing session telemetry records the voice start, first partial, speech end,
final transcript, speculative request lifecycle, reasoning/first-token times
and reported prompt/cached/output token counts. A missing server usage value
is unknown, not zero. Run `python -m pytest tests/test_glimmer_anticipation.py`
for offline transport, planner, transcript correction and cancellation tests.
Native zero-generation behavior, GPU cancellation, multimodal cache hit rates,
end-of-speech latency and quality must additionally be measured against the
deployed engine; disconnecting the HTTP stream alone does not prove that the
GPU has stopped.
