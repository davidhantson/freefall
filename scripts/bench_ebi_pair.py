"""Owner-run paired replay of the installed OWUI STT handler and Freefall.

Run from the Mac with the existing Freefall venv. Read only the referenced WAVs
over SSH. A short-lived Python process in the running Voice container imports
its deployed handler. No chat, tools, capture, vocabulary learning or new model.
Both arms start at mono PCM16/16 kHz with the same explicit clip boundaries,
no prior conversation and no Mnemory. Browser and microphone/VAD are excluded.
"""

import argparse
import asyncio
import base64
import getpass
import inspect
import json
import os
import shlex
import statistics
import subprocess
from collections import Counter, defaultdict

from bench_ebi_voice import Config, make_stt, replay, score, words
from freefall.audio.utterance import clean_transcript


def read_corpus():
    """Runs on the corpus host. Send only confirmed cases over the SSH pipe."""
    import base64
    import json
    import sys
    import wave
    from pathlib import Path

    root = Path(sys.argv[1]).resolve()

    def local(folder, name):
        path = (folder / name).resolve()
        if path.parent != folder:
            raise ValueError("Unexpected corpus path")
        return path

    turns = local(root, "turns")
    refs = local(turns, "references.tsv").read_text(encoding="utf-8").splitlines()
    terms = local(root, "terms.txt").read_text(encoding="utf-8")
    clips = []
    for line in refs:
        if not line.strip():
            continue
        name, group, ref = line.split("\t", 2)
        if name != Path(name).name or not name or not group or not ref.strip():
            raise ValueError("Invalid reference")
        with wave.open(str(local(turns, name + ".wav")), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
                raise ValueError("Expected 16 kHz mono PCM16")
            pcm = wav.readframes(wav.getnframes())
            if not pcm or len(pcm) != 2 * wav.getnframes():
                raise ValueError("Missing or short clip")
        clips.append([group, ref, base64.b64encode(pcm).decode("ascii")])
    print("PAIR " + json.dumps([terms, clips]))


def native_voice():
    """Runs in the Voice container with its own configured upstream credentials."""
    import base64
    import inspect
    import json
    import os
    import sys
    import time
    import uuid
    from queue import Queue
    from threading import Event

    import numpy as np
    from speech_to_speech.STT import openai_compatible_handler as stt

    class Probe(stt.OpenAICompatibleSTTHandler):
        def warmup(self):
            pass  # The live service already warmed the resident model.

        def _publish_output(self, request, output):
            # End at the STT boundary, before chat publication or capture.
            if isinstance(output, stt.TranscriptionFailure):
                raise RuntimeError("Native recognition failed")
            if isinstance(output, stt.Transcription):
                self.final = output.text
            return False

    settings = dict(base_url=os.environ["EBI_VOICE_STT_BASE_URL"], model=os.environ["EBI_VOICE_STT_MODEL"])
    probe = Probe(Event(), Queue(), Queue(), setup_kwargs=settings)
    if not stt._ebi_turbo_enabled(probe) or 'getattr(self, "learn_usage", True)' not in inspect.getsource(
        stt._EbiNemotronTurn._open
    ):
        raise RuntimeError("Expected the deployed Turbo handler with usage opt-out")

    def send(data):
        print("PAIR " + json.dumps(data), flush=True)

    send({"ready": settings["model"]})
    for line in sys.stdin:
        pcm = base64.b64decode(line.strip(), validate=True)
        samples = np.frombuffer(pcm, dtype="<i2")
        turn_id = uuid.uuid4().hex
        probe.final = None
        # The installed OWUI VAD publishes cumulative snapshots every 320 ms.
        start = time.perf_counter()
        stream = None
        try:
            for offset in range(0, len(samples), 5120):
                end = min(offset + 5120, len(samples))
                final = end == len(samples)
                time.sleep(max(0, start + end / 16000 - time.perf_counter()))
                if final:
                    committed = time.perf_counter()
                source = stt.VADAudio(audio=samples[:end], turn_id=turn_id, turn_revision=0,
                                      mode="final" if final else "progressive")
                req = stt._TranscriptionRequest(source, probe._session_generation)
                if stream is None:
                    stream = stt._ebi_nemotron_turn(probe, req)
                    stream.learn_usage = False
                probe._run_request(req)
                if not final and getattr(req, "ebi_turbo_stream", None) is not stream:
                    raise RuntimeError("Native stream interrupted")
            elapsed = time.perf_counter() - committed
            if stream.bytes_sent != len(pcm) or stream.pcm != pcm or not probe.final:
                raise RuntimeError("Unpaired PCM or missing native final")
            evidence = req.ebi_whisper_evidence
            if evidence.get("model") != settings["model"]:
                raise RuntimeError("Unexpected resident speech model")
            meta = req.ebi_normalization
            if meta.get("error"):
                raise RuntimeError("Native normalization failed")
            send(dict(raw=evidence["raw_transcript"], corrected=req.ebi_raw, text=probe.final,
                      quality=evidence["voice_quality"], model=meta.get("model"),
                      normalization_calls=meta["calls"], normalization_seconds=meta["seconds"],
                      normalization_ttft=meta.get("ttft_seconds"), end_to_final=elapsed,
                      partial=stream.first_partial_s - start if stream.first_partial_s is not None else None))
        finally:
            stt._ebi_nemotron_clear(probe)
    probe.cleanup()


def command(host, function, args=(), prefix=(), python="python3"):
    # Only the fixed helper source travels on the command line. PCM and results
    # travel on stdin/stdout. The Open WebUI key stays with the Freefall client.
    source = inspect.getsource(function) + "\n" + function.__name__ + "()"
    remote = shlex.join([*prefix, python, "-B", "-u", "-c", source, *args])
    return ["ssh", "-T", "--", host, remote]


def receive(pipe):
    for line in pipe:
        if line.startswith("PAIR "):
            return json.loads(line[5:])
    raise RuntimeError("SSH helper stopped before sending a result")


def validate(event, pcm):
    q = event["quality"]
    if q.get("voiceio_enabled") is not True or q.get("audio_samples") != len(pcm) // 2:
        raise RuntimeError("VoiceIO inactive or PCM mismatch")
    if event.get("normalization_calls") != 1 or not event.get("model") or not event["text"].strip():
        raise RuntimeError("Missing normalization or final transcript")


def summary(pairs, terms):
    counts, times, speakers = defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    changes, equal, wins = Counter(), Counter(), Counter()
    for group, ref, pair in pairs:
        errors = {}
        for arm, event in pair.items():
            for stage in ("raw", "corrected", "text"):
                result = score(ref, event[stage], terms)
                counts["all", arm, stage].update(result)
                if stage == "text":
                    errors[arm] = result["errors"]
                    if group != "all":
                        counts[group, arm, stage].update(result)
            for name in ("partial", "end_to_final", "normalization_seconds", "normalization_ttft"):
                if event.get(name) is not None:
                    times[arm, name].append(event[name])
            quality = event["quality"]
            speakers[arm][quality.get("speaker", {}).get("status", "unreported")] += 1
            changes[arm, "VoiceIO"] += event["corrected"] != event["raw"]
            changes[arm, "Glimmer"] += event["text"] != event["corrected"]
        for stage in ("raw", "corrected", "text"):
            equal[stage] += words(pair["owui"][stage]) == words(pair["freefall"][stage])
        diff = errors["freefall"] - errors["owui"]
        wins["tie" if not diff else "owui" if diff > 0 else "freefall"] += 1

    print("Pairs", len(pairs), "model", pairs[0][2]["owui"]["model"])
    for (group, arm, stage), row in sorted(counts.items()):
        print(group, arm, stage, f"WER={row['errors']/row['words']:.2%}",
              f"errors={row['errors']}/{row['words']}", f"terms={row['hits']}/{row['terms']}")
    print("Same words", dict(equal), "lower final error count by clip", dict(wins))
    for arm in ("owui", "freefall"):
        print(arm, "speaker", dict(speakers[arm]), "VoiceIO changes", changes[arm, "VoiceIO"],
              "Glimmer changes", changes[arm, "Glimmer"])
    print("Latency in ms: OWUI handler vs Freefall client, excluding microphone and VAD")
    for (arm, name), values in sorted(times.items()):
        print(arm, name, "median", round(statistics.median(values) * 1000, 1), "n", len(values))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-host", required=True, help="SSH user@host with confirmed WAVs")
    parser.add_argument("--root", required=True, help="Remote parent of turns/ and terms.txt")
    parser.add_argument("--voice-host", required=True, help="SSH user@host running OWUI Voice")
    parser.add_argument("--container", required=True, help="Existing Voice container name")
    parser.add_argument("--url", required=True, help="HTTPS Open WebUI URL")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("OPEN_WEBUI_API_KEY", None)
    print("Reading confirmed corpus over SSH...", flush=True)
    with subprocess.Popen(command(args.corpus_host, read_corpus, [args.root]), env=env,
                          stdout=subprocess.PIPE, text=True) as reader:
        hints, clips = receive(reader.stdout)
        if reader.wait():
            raise RuntimeError("Corpus transfer failed")
    terms = [words(t) for t in hints.split(",") if t.strip()]
    if not clips or len({clip[2] for clip in clips}) != len(clips) or not all(words(r) for _, r, _ in clips):
        raise ValueError("Expected distinct clips with confirmed references")
    print("Opening the installed Voice handler over SSH...", flush=True)
    prefix = ["docker", "exec", "-i", args.container]
    cmd = command(args.voice_host, native_voice, prefix=prefix, python="python")
    pairs = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as voice:
        if receive(voice.stdout).get("ready") != "whisper-large-v3-turbo":
            raise RuntimeError("Unexpected Voice model")
        os.environ["FREEFALL_OPEN_WEBUI_BASE_URL"] = args.url
        if not os.getenv("OPEN_WEBUI_API_KEY"):
            os.environ["OPEN_WEBUI_API_KEY"] = getpass.getpass("Open WebUI API key: ")
        cfg = Config(stt="open-webui:whisper-large-v3-turbo")
        speech = make_stt(cfg.stt, cfg)
        model = None
        for index, (group, ref, encoded) in enumerate(clips):
            pcm = base64.b64decode(encoded, validate=True)
            pair = {}
            # Balance warm-cache order. Never run both decoders concurrently.
            order = ("freefall", "owui") if index % 2 == 0 else ("owui", "freefall")
            for arm in order:
                print(f"{index+1}/{len(clips)} {arm}", flush=True)
                if arm == "freefall":
                    event, first, elapsed = await replay(speech, pcm)
                    event.update(text=clean_transcript(event["text"]), partial=first, end_to_final=elapsed)
                else:
                    voice.stdin.write(encoded + "\n")
                    voice.stdin.flush()
                    event = receive(voice.stdout)
                validate(event, pcm)
                model = model or event["model"]
                if event["model"] != model:
                    raise RuntimeError("Different normalization models")
                pair[arm] = event
            pairs.append((group, ref, pair))
        voice.stdin.close()
        if voice.wait():
            raise RuntimeError("Native handler did not exit cleanly")
    summary(pairs, terms)


if __name__ == "__main__":
    asyncio.run(main())
