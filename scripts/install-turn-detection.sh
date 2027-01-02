#!/usr/bin/env bash
# Install only local endpointing models and their feature extractor.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
py="$root/.venv/bin/python"
target="${1:-$HOME/Library/Application Support/Freefall/turn-detection}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$py" 'transformers>=5.18,<6' numpy onnxruntime
else
  "$py" -m pip install 'transformers>=5.18,<6' numpy onnxruntime
fi
mkdir -p "$target"
if [ ! -s "$target/silero_vad.onnx" ]; then
curl -fL "https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.onnx" -o "$target/silero_vad.onnx.tmp"
mv "$target/silero_vad.onnx.tmp" "$target/silero_vad.onnx"
fi
if [ ! -s "$target/smart-turn-v3.2-cpu.onnx" ]; then
curl -fL "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx" -o "$target/smart-turn-v3.2-cpu.onnx.tmp"
mv "$target/smart-turn-v3.2-cpu.onnx.tmp" "$target/smart-turn-v3.2-cpu.onnx"
fi
"$py" - "$target" <<'PY'
import sys
from freefall.audio.local_conversation import pcm16_16k
from freefall.audio.turn_detection import load_detector
load_detector(sys.argv[1], pcm16_16k)
print("Silero and Smart Turn v3.2 CPU warmup passed.")
PY
