# freefall voice sidecar

Local STT (faster-whisper large-v3-turbo, CUDA int8_float16) and streaming TTS
(Kokoro-82M via onnxruntime) behind one HTTP server on 127.0.0.1:8765.

    scripts/voice/setup.sh                      # once; venv + models under ~/.local/share/freefall
    ~/.local/share/freefall/voice-venv/bin/python scripts/voice/server.py
    scripts/voice/stt-client.py utterance.wav   # prints transcript

API
- GET /health -> {"stt","tts","device"}
- POST /stt?lang=auto|en|pt (16 kHz mono WAV body) -> {"text","language","ms"}
- POST /tts {"text","voice","lang":"en-us|pt-br","speed"} -> chunked raw s16le mono
  24 kHz PCM, one chunk per sentence (header X-Sample-Rate: 24000). Dropping the
  connection stops synthesis.

Env: FREEFALL_VOICE_DEVICE=cuda|cpu (STT), FREEFALL_TTS_DEVICE=cuda|cpu (TTS),
FREEFALL_VOICE_PORT, FREEFALL_VOICE_URL and FREEFALL_VOICE_LANG (client).
Wrap GPU runs in `flock /tmp/af-gpu.lock` if the GPU is shared.
