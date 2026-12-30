# Local voice in the Ebison fork

This is a continuous **turn-based** voice lane. It uses Freefall's existing microphone, energy VAD, configured STT, planner and command executor. It does not create a cloud Live model. No partial transcript triggers a computer action; only final recognition starts a task.

## Install or update the Mac app

Run `make install` once from this fork (and again for future updates). Quit
the previous Freefall app first. This builds the existing signed app and brain,
installs the local endpoint-detection models, and installs the app in
Applications. Open **Freefall** via Spotlight. The app starts its own brain;
no Terminal session, shell exports or separately launched brain are required.

The first `make install` selects **Ebi** and automatic brain startup. It
imports previously configured non-secret endpoints from the trusted user TOML
or the old shell, leaving saved native preferences alone. In **Settings >
Models**, enter the inference, NeLF and Nemotron URLs only if they were not
already configured. Save the Glimmer and Nemotron keys (and NeLF key if
required) using the existing API keys picker. Updates keep these settings.
Glimmer planning, the dual recognition chain and endpointing are integral to
Ebi, rather than user-facing experimental switches. Settings persist in UserDefaults, used
only by the app-owned brain; the keys remain in the login Keychain. Ebi is
for your trusted network and permits the existing private HTTP/WS endpoints.
Without configured endpoints the voice lane reports an error rather than
sending your audio to an unrelated service. Local decider, norm1000, AX-first,
high initial and recovery planning, low execution and low transcript
normalization are selected when using Glimmer. Use the existing Local voice
button or global talk shortcut.

## Manual brain (CLI clients only)

Keep the existing working STT and planner settings. Add to the **owner-controlled** environment of the brain:

```sh
export FREEFALL_LOCAL_VOICE_ENABLED=1
```

With only that setting, interim transcripts use the configured STT on growing audio snapshots. This is not streaming ASR and may be slow. For a stateful streaming STT compatible with the native PCM WebSocket protocol (session.created, session.update, binary PCM16, transcription.delta and input_audio_buffer.commit), optionally set:

```sh
export FREEFALL_LOCAL_VOICE_STREAM_URL="wss://your-stt-host/v1/audio/transcriptions/realtime"
```

Provide its existing bearer credential through the process environment as `FREEFALL_LOCAL_VOICE_STREAM_API_KEY`; do not commit it. The existing brain cleartext opt-in applies for private HTTP/WS endpoints. Streaming receives 16 kHz PCM and only the new audio suffix after the first VAD pre-roll. The existing configured STT independently recognizes the final utterance. To combine both final hypotheses using the already configured OpenAI-compatible planner, set `FREEFALL_LOCAL_VOICE_NORMALIZE=1`. This uses a low-reasoning Glimmer transcript restoration request only when the hypotheses disagree; no extra inference model or service is required. Set `FREEFALL_STT_LANGUAGE=nl` for Dutch, and optionally `FREEFALL_LOCAL_VOICE_HOTWORDS` to a comma-separated list of terms. The final restored text is the only input to the action planner. This integrates the same STT endpoints and normalization approach, not the internally authenticated Open WebUI conversation transport.

## Use it

- Click Local voice or press the existing global talk shortcut once to begin listening; press again to stop listening. The microphone button still records one request. The original cloud backend remains available in the protocol, but the Mac popover selects the local lane.
- While speaking, the companion shows provisional text; the popover keeps the full latest transcript and marks whether it is final.
- After the native VAD's end-of-speech pause, final recognition is sent to the existing planner. No release of the hotkey is needed. The microphone stays on for the next turn.
- Double Escape remains an emergency stop, including continuous listening. Drive and its takeover behavior are unchanged. Say stop to interrupt an active task. A new task during execution is not queued.
- The microphone is not a full-duplex conversational audio model. During one final recognition, new audio is not collected. There is no acoustic echo cancellation. Normalization is opt-in for both continuous mode and the single-request microphone path. In the latter, both recognizers process the captured utterance at release. Leave spoken replies disabled when using speakers near the microphone until tested.

The application and brain must be built from the same branch. Set the endpoint to a service you control: audio is sent to the configured STT service(s), not automatically confined to the Mac. No secrets or installation-specific addresses belong in this repository.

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
boundary and extends the same audio and same Nemotron stream. Unlike the OWUI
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
