#!/usr/bin/env python3
"""Local STT/TTS sidecar for freefall. See README.md."""
import glob
import io
import json
import os
import re
import site
import sys
import time

# ctranslate2 needs the cuBLAS/cuDNN wheels' libs on LD_LIBRARY_PATH before import.
if os.environ.get("_FF_VOICE_REEXEC") != "1":
    dirs = []
    for sp in site.getsitepackages():
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    if dirs:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + ([cur] if cur else []))
    os.environ["_FF_VOICE_REEXEC"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import urlparse, parse_qs  # noqa: E402
import threading  # noqa: E402

MODELS = os.environ.get("FREEFALL_MODELS", os.path.expanduser("~/.local/share/freefall/models"))
os.environ.setdefault("HF_HOME", os.path.join(MODELS, "hf"))
STT_REPO = os.environ.get("FREEFALL_STT_MODEL", "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
STT_DEVICE = os.environ.get("FREEFALL_VOICE_DEVICE", "cuda")
TTS_DEVICE = os.environ.get("FREEFALL_TTS_DEVICE", "cuda")
STT_COMPUTE = os.environ.get("FREEFALL_STT_COMPUTE", "int8_float16" if STT_DEVICE == "cuda" else "int8")
PORT = int(os.environ.get("FREEFALL_VOICE_PORT", "8765"))
DEFAULT_VOICE = {"en-us": "af_heart", "pt-br": "pf_dora"}

stt = None
tts = None
stt_lock = threading.Lock()
tts_lock = threading.Lock()


def load():
    global stt, tts
    from faster_whisper import WhisperModel
    from kokoro_onnx import Kokoro
    import onnxruntime as ort

    t = time.time()
    stt = WhisperModel(STT_REPO, device=STT_DEVICE, compute_type=STT_COMPUTE)
    dummy = np.zeros(16000 * 2, dtype=np.float32) + np.random.randn(32000).astype(np.float32) * 0.01
    for _ in range(2):
        list(stt.transcribe(dummy, language="en", beam_size=1, vad_filter=False)[0])
    print(f"stt loaded+warm {time.time()-t:.2f}s", flush=True)

    t = time.time()
    kdir = os.path.join(MODELS, "kokoro")
    provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if TTS_DEVICE == "cuda" else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    if TTS_DEVICE != "cuda":
        so.intra_op_num_threads = max(2, (os.cpu_count() or 4) // 2)
    sess = ort.InferenceSession(os.path.join(kdir, "kokoro-v1.0.onnx"), sess_options=so, providers=provs)
    tts = Kokoro.from_session(sess, os.path.join(kdir, "voices-v1.0.bin"))
    for lg in ("en-us", "pt-br"):
        tts.create("Hello there.", voice=DEFAULT_VOICE[lg], speed=1.0, lang=lg)
    print(f"tts loaded+warm {time.time()-t:.2f}s", flush=True)


def transcribe(audio, lang):
    kw = dict(beam_size=1, vad_filter=False, condition_on_previous_text=False,
              without_timestamps=True, temperature=0.0)
    with stt_lock:
        if lang in ("en", "pt"):
            segs, info = stt.transcribe(audio, language=lang, **kw)
        else:
            segs, info = stt.transcribe(audio, language=None, **kw)
            if info.language not in ("en", "pt"):
                probs = dict(info.all_language_probs or [])
                lang = "pt" if probs.get("pt", 0) > probs.get("en", 0) else "en"
                segs, info = stt.transcribe(audio, language=lang, **kw)
        text = "".join(s.text for s in segs).strip()
    return text, info.language


SPLIT = re.compile(r"(?<=[.!?;:…])\s+|\n+")


def sentences(text):
    out, cur = [], ""
    for p in SPLIT.split(text):
        p = p.strip()
        if not p:
            continue
        cur = (cur + " " + p).strip()
        if len(cur) >= 12:
            out.append(cur)
            cur = ""
    if cur:
        if out and len(cur) < 12:
            out[-1] += " " + cur
        else:
            out.append(cur)
    return out


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            self._json({"stt": STT_REPO.split("/")[-1], "tts": "kokoro-82m",
                        "device": STT_DEVICE, "tts_device": TTS_DEVICE})
        else:
            self._json({"error": "not found"}, 404)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if u.path == "/stt":
                self.stt(parse_qs(u.query))
            elif u.path == "/tts":
                self.tts()
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            try:
                self._json({"error": str(e)}, 500)
            except Exception:  # noqa: BLE001
                pass

    def stt(self, q):
        t0 = time.time()
        data, sr = sf.read(io.BytesIO(self._body()), dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
        if sr != 16000:
            audio = np.interp(np.arange(0, len(audio), sr / 16000), np.arange(len(audio)), audio).astype(np.float32)
        text, language = transcribe(audio, q.get("lang", ["auto"])[0])
        self._json({"text": text, "language": language, "ms": int((time.time() - t0) * 1000)})

    def tts(self):
        req = json.loads(self._body() or b"{}")
        text = (req.get("text") or "").strip()
        lang = (req.get("lang") or "en-us").lower().replace("_", "-")
        if lang in ("en", "en-gb"):
            lang = "en-us"
        if lang == "pt":
            lang = "pt-br"
        voice = req.get("voice") or DEFAULT_VOICE.get(lang, "af_heart")
        if lang == "pt-br" and req.get("voice") is None:
            voice = DEFAULT_VOICE["pt-br"]
        speed = float(req.get("speed") or 1.0)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Sample-Rate", "24000")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for s in sentences(text):
                with tts_lock:
                    samples, _ = tts.create(s, voice=voice, speed=speed, lang=lang)
                pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
                self.wfile.write(b"%x\r\n" % len(pcm) + pcm + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


if __name__ == "__main__":
    load()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.daemon_threads = True
    print("ready", flush=True)
    srv.serve_forever()
