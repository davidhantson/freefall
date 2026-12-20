# Local voice in the Ebison fork

This is an opt-in, continuous **turn-based** voice lane. It uses Freefall's existing microphone, energy VAD, configured STT, planner and command executor. It does not create a cloud Live model. No partial transcript triggers a computer action; only final recognition starts a task.

## Configure the brain

Keep the existing working STT and planner settings. Add to the **owner-controlled** environment of the brain:

```sh
export FREEFALL_LOCAL_VOICE_ENABLED=1
```

With only that setting, interim transcripts use the configured STT on growing audio snapshots. This is not streaming ASR and may be slow. For a stateful streaming STT compatible with the native PCM WebSocket protocol (session.created, session.update, binary PCM16, transcription.delta and input_audio_buffer.commit), optionally set:

```sh
export FREEFALL_LOCAL_VOICE_STREAM_URL="wss://your-stt-host/v1/audio/transcriptions/realtime"
```

Provide its existing bearer credential through the process environment as `FREEFALL_LOCAL_VOICE_STREAM_API_KEY`; do not commit it. The existing brain cleartext opt-in applies for private HTTP/WS endpoints. Streaming receives 16 kHz PCM and only the new audio suffix after the first VAD pre-roll. The existing configured STT independently recognizes the final utterance. To combine both final hypotheses using the already configured OpenAI-compatible Strata planner, set `FREEFALL_LOCAL_VOICE_NORMALIZE=1`. This uses a no-thinking transcript restoration request only when the hypotheses disagree; no extra inference model or service is required. Set `FREEFALL_STT_LANGUAGE=nl` for Dutch, and optionally `FREEFALL_LOCAL_VOICE_HOTWORDS` to a comma-separated list of terms. The final restored text is the only input to the action planner. This integrates the same STT endpoints and normalization approach, not the internally authenticated Open WebUI conversation transport.

## Use it

- Click Local voice or press the existing global talk shortcut once to begin listening; press again to stop listening. The microphone button still records one request. The original cloud backend remains available in the protocol, but the Mac popover selects the local lane.
- While speaking, the companion shows provisional text; the popover keeps the full latest transcript and marks whether it is final.
- After the native VAD's end-of-speech pause, final recognition is sent to the existing planner. No release of the hotkey is needed. The microphone stays on for the next turn.
- Double Escape remains an emergency stop, including continuous listening. Drive and its takeover behavior are unchanged. Say stop to interrupt an active task. A new task during execution is not queued.
- The microphone is not a full-duplex conversational audio model. During one final recognition, new audio is not collected. There is no acoustic echo cancellation. Normalization is opt-in for both continuous mode and the single-request microphone path. In the latter, both recognizers process the captured utterance at release. Leave spoken replies disabled when using speakers near the microphone until tested.

The application and brain must be built from the same branch. Set the endpoint to a service you control: audio is sent to the configured STT service(s), not automatically confined to the Mac. No secrets or installation-specific addresses belong in this repository.

## Verification

`python -m pytest tests/test_local_conversation.py` tests VAD turn boundaries, provisional vs final callbacks, cancellation and native binary suffix delivery using a fake recognizer and a loopback WebSocket. Test actual native STT and the macOS app with your own endpoints separately.
