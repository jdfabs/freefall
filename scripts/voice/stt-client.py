#!/usr/bin/env python3
"""stt-client.py <wav>: POST a 16 kHz mono WAV to the voice server, print the transcript."""
import json
import os
import sys
import urllib.request

if len(sys.argv) != 2:
    sys.exit("usage: stt-client.py <wav>")
base = os.environ.get("FREEFALL_VOICE_URL", "http://127.0.0.1:8765").rstrip("/")
lang = os.environ.get("FREEFALL_VOICE_LANG", "auto")
try:
    with open(sys.argv[1], "rb") as f:
        body = f.read()
    req = urllib.request.Request(f"{base}/stt?lang={lang}", data=body,
                                 headers={"Content-Type": "audio/wav"})
    with urllib.request.urlopen(req, timeout=30) as r:
        print(json.load(r)["text"])
except Exception as e:
    print(f"stt-client: {e}", file=sys.stderr)
    sys.exit(1)
