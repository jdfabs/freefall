# Voice

Spoken interaction for freefall: talk naturally, hear the reply quickly, interrupt at any
time. Everything runs locally except the Claude brain.

```
mic -> VAD (Silero) -> utterance -> voice server /stt (faster-whisper, GPU)
    -> Claude brain -> `say` text -> voice server /tts (Kokoro) -> pacat
         ^                                                          |
         +-------- user speech start: stop playback, cancel -------+
```

## Components

| Part | Choice | Why |
| --- | --- | --- |
| STT | faster-whisper `large-v3-turbo`, CUDA `int8_float16`, loaded once in the voice server | Multilingual (English and Portuguese), about 1 GB of VRAM, 170-500 ms warm per utterance. [turbo decoder has 4 layers](https://catalog.ngc.nvidia.com/orgs/nvidia/riva/models/whisper_large_turbo/3.0), [VRAM and speed figures](https://github.com/SYSTRAN/faster-whisper/issues/1030). |
| VAD | Silero VAD v5 (ONNX, CPU, via `tract`) with hysteresis | Far better than an energy gate in noise; sub-millisecond per 32 ms window. |
| TTS | Kokoro-82M (`kokoro-onnx`, CUDA), streamed per sentence | Natural voice, English and Brazilian Portuguese voices, 70-120 ms to first audio on GPU. Piper is the CPU fallback idea but sounds more robotic. |
| Playback | `pacat` raw PCM stdin, 60 ms latency | Killing the process silences output immediately. |
| Barge-in | Speech start from the VAD stops playback | See below. |

Alternatives considered:

- NVIDIA Parakeet TDT 0.6B v3 (multilingual, includes Portuguese, [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)) is a good option through `onnx-asr`; faster-whisper was chosen because it was proven on this GPU first and its Portuguese quality is well known.
- Moonshine has no Portuguese model ([docs](https://www.mintlify.com/moonshine-ai/moonshine/models/available-models)).
- Smart Turn v3 ([Pipecat](https://github.com/pipecat-ai/smart-turn)) can shorten the end-of-turn wait; Portuguese behaviour is unproven, so it is left out for now. The silence timeout is the endpoint.
- A small local LLM for spoken acknowledgements was rejected: it competes for VRAM with the other models and adds wrong-ack failure modes. Pre-synthesised short acknowledgements cost nothing and are enough.

## Voice server

`scripts/voice/server.py` is one HTTP process on `127.0.0.1:8765` holding both models.
Setup and the API are described in `scripts/voice/README.md`. `scripts/voice/stt-client.py`
implements the existing `--stt-command` contract against it, so no model is reloaded per
utterance:

```sh
scripts/voice/setup.sh
~/.local/share/freefall/voice-venv/bin/python scripts/voice/server.py
freefall --stt-test --stt-command scripts/voice/stt-client.py
```

The server uses about 1.6 GB of VRAM. Set `FREEFALL_VOICE_DEVICE=cpu` or
`FREEFALL_TTS_DEVICE=cpu` to move a model to the CPU.

## Speaking

`--voice-out` speaks each `say` text. `--voice-url`, `--voice-name`, `--voice-lang`
(`en-us` or `pt-br`, guessed per reply by default) and `--voice-speed` select the voice;
`--voice-debug` prints time to first audio. The `Speaker` in `src/voice/` streams the
server's PCM into the player as it arrives; `stop()` kills the player and discards queued
speech.

## Barge-in

With `--brain claude --mic --voice-out` the microphone stays open while a reply is spoken.
When the VAD confirms the start of speech (about 100 ms), playback stops at once. The finished
utterance becomes the next request; if Claude is still working on the previous one, that
request is cancelled (the Claude child is restarted, so the abandoned exchange is dropped).
A lone "stop" or "cancel" cancels the running request without starting a new one and is
ignored when idle. Utterances closer than 350 ms are merged.

The speaker's own voice must not trigger this:

- With a headset there is no echo; this is the intended setup.
- On speakers, either load PipeWire's echo canceller
  (`pactl load-module module-echo-cancel aec_method=webrtc`, then select its source and sink),
  or pass `--no-barge-in` to mute the microphone while replies are spoken.

## Running

```sh
scripts/voice/setup.sh                       # once
python scripts/voice/server.py &             # from the voice venv, keep it running
mkdir -p ~/.local/share/freefall/models      # silero_vad.onnx goes here (see setup.sh)
freefall --brain claude --mic --voice-out --stt-command scripts/voice/stt-client.py \
  --stt-silence-ms 600
```

## Measured latency

On an RTX 5060 Ti with the voice server warm (the machine was under heavy unrelated load):

| Step | Time |
| --- | --- |
| End of speech to text (`stt-client.py`, 6 s utterance, English and Portuguese) | 320-340 ms, plus the silence timeout |
| Text to first Claude `say` | about 1 s per step (Haiku) |
| `say` to first audio (Kokoro on CUDA) | 95-105 ms server side, then about 60 ms player buffer |
| Speech start to playback stopped | about 100 ms of VAD confirmation plus the player kill |

Silero adds about one 32 ms window of delay and costs about 1 ms per window in release builds;
debug builds are far slower, so use `--release` for live use.
