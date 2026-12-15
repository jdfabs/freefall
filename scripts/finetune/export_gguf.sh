#!/usr/bin/env bash
# usage: export_gguf.sh MERGED_DIR OUT_DIR NAME [OUTTYPE=q8_0]
# Produces OUT_DIR/NAME-<outtype>.gguf and OUT_DIR/mmproj-NAME-f16.gguf for llama-server --mmproj.
# OUTTYPE: f16 | bf16 | q8_0 (the converter quantises these natively). For Q4_K_M / Q6_K build llama-quantize:
#   cmake -S $LLAMA -B $LLAMA/build && cmake --build $LLAMA/build --target llama-quantize -j
#   $LLAMA/build/bin/llama-quantize NAME-bf16.gguf NAME-Q6_K.gguf Q6_K
set -euo pipefail
M=${1:?merged dir}; O=${2:?out dir}; N=${3:?name}; T=${4:-q8_0}
LLAMA=${LLAMA:-$HOME/.local/share/freefall/llama.cpp}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
export PYTHONPATH="$LLAMA/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
PY=(uv run --project "$HERE" python)
"${PY[@]}" "$LLAMA/convert_hf_to_gguf.py" "$M" --outfile "$O/$N-$T.gguf" --outtype "$T"
"${PY[@]}" "$LLAMA/convert_hf_to_gguf.py" "$M" --mmproj --outfile "$O/mmproj-$N-f16.gguf" --outtype f16
ls -la "$O"
