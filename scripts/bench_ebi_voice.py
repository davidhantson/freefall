"""Replay Voice Lab's confirmed 16 kHz turns through Freefall. No planner or desktop actions."""

import argparse
import asyncio
import getpass
import hashlib
import json
import os
import re
import statistics
import time
import unicodedata
import wave
from collections import Counter, defaultdict
from pathlib import Path

from freefall.audio.stt import make_stt
from freefall.config import Config


def words(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", unicodedata.normalize("NFC", text).casefold())


def score(ref, text, terms):
    a, b = words(ref), words(text)
    row = list(range(len(b) + 1))
    for i, source in enumerate(a, 1):
        next_row = [i]
        for j, target in enumerate(b, 1):
            next_row.append(min(row[j - 1] + (source != target), row[j] + 1, next_row[-1] + 1))
        row = next_row

    def contains(tokens, term):
        return bool(term) and any(tokens[i : i + len(term)] == term for i in range(len(tokens) - len(term) + 1))

    expected = [term for term in terms if contains(a, term)]
    return Counter(errors=row[-1], words=len(a), hits=sum(contains(b, t) for t in expected), terms=len(expected))


async def replay(speech, pcm):
    queue = asyncio.Queue()
    start = time.perf_counter()
    first = None

    async def partial(text):
        nonlocal first
        if first is None and text:
            first = time.perf_counter() - start

    task = asyncio.create_task(speech.stream(queue, partial, measure=True))
    try:
        for i in range(0, len(pcm), 1024):
            chunk = pcm[i : i + 1024]
            await asyncio.sleep(max(0, start + (i + len(chunk)) / 32000 - time.perf_counter()))
            if task.done():
                task.result()
                raise RuntimeError("Premature transcript")
            queue.put_nowait(chunk)
        end = time.perf_counter()
        queue.put_nowait(None)
        result = await task
        elapsed = time.perf_counter() - end
        if "quality" not in result:
            raise RuntimeError("Measurement requires an Open WebUI administrator account")
        quality = result["quality"]
        if not quality.get("voiceio_enabled") or quality.get("audio_samples") != len(pcm) // 2:
            raise RuntimeError("VoiceIO inactive or PCM mismatch")
        if result["normalization_calls"] != 1 or not result.get("model"):
            raise RuntimeError("Normalization was skipped or unavailable")
        return result, first, elapsed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path, help="directory with references.tsv and WAV files")
    parser.add_argument("--url", required=True, help="Open WebUI site URL")
    parser.add_argument("--baseline", type=Path, help="optional Voice Lab Turbo JSON report with cases and results")
    args = parser.parse_args()
    terms_file = args.turns.parent / "terms.txt"
    terms = [words(t) for t in terms_file.read_text().split(",") if t.strip()] if terms_file.exists() else []
    previous = {}
    if args.baseline:
        report = json.loads(args.baseline.read_text())
        previous = {(r["case_id"], r["variant"]): r["text"] for r in report["results"]}
    cases = []
    for line in (args.turns / "references.tsv").read_text().splitlines():
        if not line.strip():
            continue
        name, group, ref = line.split("\t", 2)
        if name != Path(name).name or not words(ref) or not group:
            raise ValueError("Invalid reference")
        path = args.turns / (name + ".wav")
        if path.resolve().parent != args.turns.resolve():
            raise ValueError("Clip outside corpus")
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (1, 2, 16000):
                raise ValueError("Expected mono PCM16 at 16 kHz")
        key = hashlib.sha256(path.read_bytes()).hexdigest() + ":" + hashlib.sha256(ref.encode()).hexdigest()
        case = hashlib.sha256(key.encode()).hexdigest()
        if args.baseline and (case, "turbo:voiceio") not in previous:
            raise ValueError("Baseline lacks this exact recording and reference")
        cases.append((path, group, ref, case))
    if not cases or len({c[3] for c in cases}) != len(cases):
        raise ValueError("Empty or duplicate cases")
    os.environ["FREEFALL_OPEN_WEBUI_BASE_URL"] = args.url
    if not os.getenv("OPEN_WEBUI_API_KEY"):
        os.environ["OPEN_WEBUI_API_KEY"] = getpass.getpass("Open WebUI API key: ")
    cfg = Config(stt="open-webui:whisper-large-v3-turbo")
    speech = make_stt(cfg.stt, cfg)
    totals, timings, models = defaultdict(Counter), defaultdict(list), Counter()
    for path, group, ref, case in cases:
        with wave.open(str(path)) as f:
            event, first, elapsed = await replay(speech, f.readframes(f.getnframes()))
        models[event["model"]] += 1
        for metric, value in (("partial", first), ("end_to_final", elapsed),
                              ("normalizer_ttft", event["normalization_ttft"]),
                              ("normalizer", event["normalization_seconds"])):
            if value is not None:
                timings[metric].append(value)
        texts = {k: event[k] for k in ("raw", "corrected", "text")}
        for name in ("turbo:context", "turbo:voiceio", "turbo:live-normalized"):
            if (case, name) in previous:
                texts[name] = previous[case, name]
        for key, text in texts.items():
            counts = score(ref, text, terms)
            for tag in {group, "all"}:
                totals[tag, key].update(counts)
    print("Clips", len(cases), "normalizer models", dict(models))
    for (group, stage), row in sorted(totals.items()):
        print(group, stage, f"WER={row['errors']/row['words']:.2%}", "words", row["words"],
              f"terms={row['hits']}/{row['terms']}")
    for name, samples in timings.items():
        print(name, "median ms", round(statistics.median(samples) * 1000, 1), "n", len(samples))


if __name__ == "__main__":
    asyncio.run(main())
