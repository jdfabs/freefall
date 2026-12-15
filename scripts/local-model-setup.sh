#!/usr/bin/env bash
# Install and serve a local vision model for `freefall --brain local`.
#
# usage: scripts/local-model-setup.sh <install|serve|stop|status>
#   MODEL=4b-q6 (default, fastest, least VRAM) | 9b-q4 (more accurate JSON) | 4b-q8
#
# Environment:
#   FREEFALL_LLAMA_DIR  llama.cpp checkout   (default ~/.local/share/freefall/llama.cpp)
#   FREEFALL_MODELS     model directory      (default ~/models)
#   CUDA_HOME           CUDA toolkit         (default /opt/cuda)
#   PORT                server port          (default 8091)
#   CTX                 context size         (default 8192)
set -euo pipefail

MODEL=${MODEL:-4b-q6}
LLAMA_DIR=${FREEFALL_LLAMA_DIR:-$HOME/.local/share/freefall/llama.cpp}
MODELS=${FREEFALL_MODELS:-$HOME/models}
CUDA_HOME=${CUDA_HOME:-/opt/cuda}
PORT=${PORT:-8091}
STATE=$HOME/.local/share/freefall
PIDF=$STATE/llama-server.pid
LOG=$STATE/llama-server.log
BIN=$LLAMA_DIR/build/bin/llama-server

case $MODEL in
  9b-q4) REPO=unsloth/Qwen3.5-9B-GGUF; DIR=$MODELS/qwen35-9b
         FILE=Qwen3.5-9B-Q4_K_M.gguf; NEED_GB=12 ;;
  4b-q6) REPO=unsloth/Qwen3.5-4B-GGUF; DIR=$MODELS/qwen35-4b
         FILE=Qwen3.5-4B-Q6_K.gguf; NEED_GB=8 ;;
  4b-q8) REPO=unsloth/Qwen3.5-4B-GGUF; DIR=$MODELS/qwen35-4b
         FILE=Qwen3.5-4B-Q8_0.gguf; NEED_GB=9 ;;
  *) echo "unknown MODEL=$MODEL (use 9b-q4, 4b-q6 or 4b-q8)" >&2; exit 2 ;;
esac
MMPROJ=mmproj-F16.gguf

free_gb() { df --output=avail -BG "$1" | tail -1 | tr -dc '0-9'; }

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

check_resources() {
  mkdir -p "$STATE" "$DIR"
  if [ ! -f "$DIR/$FILE" ] || [ ! -f "$DIR/$MMPROJ" ]; then
    local free; free=$(free_gb "$DIR")
    if [ "$free" -lt "$NEED_GB" ]; then
      echo "Only ${free} GB free under $DIR; need at least ${NEED_GB} GB for MODEL=$MODEL. Free some space and retry." >&2
      exit 1
    fi
  fi
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  else
    echo "nvidia-smi not found; a CUDA GPU is required." >&2; exit 1
  fi
}

build_llama() {
  [ -x "$BIN" ] && return
  [ -d "$LLAMA_DIR/.git" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  local arch=native
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-$arch}" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_BUILD_TYPE=Release \
    || cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA_DIR/build" --target llama-server -j "$(nproc)"
}

fetch() {
  local f=$1
  [ -f "$DIR/$f" ] && return
  if command -v uv >/dev/null; then
    [ -d "$STATE/hf-venv" ] || uv venv -q "$STATE/hf-venv"
    if [ ! -x "$STATE/hf-venv/bin/hf" ]; then
      uv pip install -q --python "$STATE/hf-venv/bin/python" -U huggingface_hub
    fi
    "$STATE/hf-venv/bin/hf" download "$REPO" "$f" --local-dir "$DIR"
  else
    curl -fL -C - -o "$DIR/$f.part" "https://huggingface.co/$REPO/resolve/main/$f"
    mv "$DIR/$f.part" "$DIR/$f"
  fi
}

cmd_install() {
  check_resources
  build_llama
  fetch "$FILE"
  fetch "$MMPROJ"
  echo "Installed MODEL=$MODEL in $DIR. Start it with: $0 serve"
}

cmd_serve() {
  running && { echo "Already running (pid $(cat "$PIDF"))."; return; }
  [ -x "$BIN" ] && [ -f "$DIR/$FILE" ] && [ -f "$DIR/$MMPROJ" ] \
    || { echo "Not installed; run: MODEL=$MODEL $0 install" >&2; exit 1; }
  mkdir -p "$STATE"
  # The lock serialises GPU use with other local jobs; it is held for the server's lifetime.
  nohup flock /tmp/af-gpu.lock "$BIN" -m "$DIR/$FILE" --mmproj "$DIR/$MMPROJ" \
    -ngl 99 -fa on -c "${CTX:-8192}" --jinja \
    --chat-template-kwargs '{"enable_thinking":false}' --cache-reuse 256 \
    --parallel 1 --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
  echo $! > "$PIDF"
  echo "Starting MODEL=$MODEL (pid $(cat "$PIDF"), log $LOG)"
  for _ in $(seq 300); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo "Ready on http://127.0.0.1:$PORT/v1"; return; }
    running || { echo "Server exited:" >&2; tail -20 "$LOG" >&2; exit 1; }
    sleep 1
  done
  echo "Timed out waiting for the server; see $LOG" >&2; exit 1
}

cmd_stop() {
  running || { echo "Not running."; rm -f "$PIDF"; return; }
  local pid; pid=$(cat "$PIDF")
  # flock execs nothing: it forks the server, so stop the whole group of children too.
  pkill -TERM -P "$pid" 2>/dev/null || true
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 30); do running || break; sleep 1; done
  rm -f "$PIDF"; echo "Stopped."
}

cmd_status() {
  if running; then echo "Running (pid $(cat "$PIDF")) on port $PORT"; else echo "Not running"; fi
  curl -sf "http://127.0.0.1:$PORT/health" || true; echo
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || true
  echo "Disk free under models: $(free_gb "$(dirname "$DIR")" 2>/dev/null || echo ?) GB"
}

case ${1:-} in
  install) cmd_install ;;
  serve) cmd_serve ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
