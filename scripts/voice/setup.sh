#!/usr/bin/env bash
# Idempotent setup for the local voice sidecar (STT + TTS). No sudo needed.
set -euo pipefail
ROOT="${FREEFALL_HOME:-$HOME/.local/share/freefall}"
VENV="$ROOT/voice-venv"
MODELS="$ROOT/models"
PY="$VENV/bin/python"
mkdir -p "$MODELS/kokoro"

[ -x "$PY" ] || uv venv --python 3.12 "$VENV"
if ! "$PY" -c "import faster_whisper, kokoro_onnx, espeakng_loader, soundfile" 2>/dev/null; then
  uv pip install -p "$PY" faster-whisper kokoro-onnx espeakng-loader soundfile numpy \
    nvidia-cublas-cu12 "nvidia-cudnn-cu12<9.11"
  # kokoro-onnx pulls the CPU onnxruntime, which shadows the GPU build.
  uv pip uninstall -p "$PY" onnxruntime onnxruntime-gpu || true
  uv pip install -p "$PY" onnxruntime-gpu
fi

B=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s "$MODELS/kokoro/$f" ] || curl -fL -o "$MODELS/kokoro/$f" "$B/$f"
done
HF_HOME="$MODELS/hf" "$PY" -c "from huggingface_hub import snapshot_download as s; s('mobiuslabsgmbh/faster-whisper-large-v3-turbo')"
echo "done. start: $PY $(dirname "$(readlink -f "$0")")/server.py"

# Silero VAD used by freefall for speech detection.
[ -s "$MODELS/silero_vad.onnx" ] || curl -fL -o "$MODELS/silero_vad.onnx" \
  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
