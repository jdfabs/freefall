#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10"]
# ///
"""Generate synthetic episodes (docs/episode-format.md, schema 1) into OUTDIR.

Usage: uv run scripts/dataset/make_fixtures.py OUTDIR
Deterministic. Includes good/bad/reasked/cancelled outcomes, an escalated jev
step, a redacted step, a claude-brain episode (must be excluded by the builder)
and audio with a correction.
"""
import json
import math
import struct
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw

SENT = (640, 400)
SCREEN = (1920, 1200)
BUTTONS = [("ok", "OK", (40, 40, 100, 40)), ("cancel", "Cancel", (200, 40, 100, 40)),
           ("save", "Save", (40, 140, 100, 40)), ("menu", "Menu", (400, 300, 120, 40))]


def shot(path: Path, seed: int, changed: bool = False):
    img = Image.new("RGB", SENT, (30 + seed * 17 % 120, 40 + seed * 31 % 100, 60 + seed * 7 % 150))
    d = ImageDraw.Draw(img)
    for i, (_, label, (x, y, w, h)) in enumerate(BUTTONS):
        d.rectangle([x, y, x + w, y + h], fill=(220, 220, 220), outline=(0, 0, 0))
        d.text((x + 8, y + 12), label, fill=(0, 0, 0))
    d.ellipse([300 + seed * 11 % 200, 200, 340 + seed * 11 % 200, 240], fill=(250, 200, 0))
    if changed:
        d.rectangle([0, 360, 640, 400], fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=85)


def cands():
    return [{"id": f"c{i}", "label": l, "role": "button", "bbox": list(b), "source": "atspi"}
            for i, (_, l, b) in enumerate(BUTTONS)]


def center(i):
    x, y, w, h = BUTTONS[i][2]
    return x + w // 2, y + h // 2


def click(i):
    x, y = center(i)
    return {"type": "computer.click", "x": x, "y": y}


def write_session(root: Path, sid: str, brain: str, steps: list, outcomes: list, audio=None, t0=1_700_000_000_000):
    d = root / sid
    (d / "shots").mkdir(parents=True, exist_ok=True)
    meta = {"schema": 1, "session_id": sid, "started_unix_ms": t0, "freefall_version": "0.0.0-fixture",
            "brain": brain, "model": "fixture-model", "prompt_version": "p1",
            "record_audio": audio is not None, "screen": {"w": SCREEN[0], "h": SCREEN[1]}}
    (d / "meta.json").write_text(json.dumps(meta))
    lines = []
    for n, s in enumerate(steps):
        k = s["k"]
        seed = hash_seed(sid, n)
        redacted = s.get("privacy") == "redacted"
        skipped = s.get("privacy") == "skipped_shot"
        rel = None if (redacted or skipped) else f"shots/{n}.jpg"
        nxt = None
        if rel:
            shot(d / rel, seed)
            nxt = f"shots/{n}_next.jpg"
            shot(d / nxt, seed, changed=True)
        cmds = s.get("commands", [click(k)] if k is not None else [])
        esc = s.get("escalated", False)
        brain_s = s.get("brain", brain)
        label = "none" if esc else s.get("label", "jev-chooser" if brain == "jev" else "local-model")
        chooser = None
        if brain == "jev":
            chosen = None if esc else f"c{k}"
            chooser = {"chosen": chosen, "probs": {f"c{i}": (0.7 if i == k else 0.1) for i in range(4)},
                       "confidence": 0.3 if esc else 0.7, "none_fits": esc}
        rec = {"kind": "step", "schema": 1, "session_id": sid, "step": n, "request_id": s["req"],
               "t_unix_ms": t0 + n * 1000,
               "request": {"text": None if redacted else s["text"], "source": "typed", "utterance": s.get("utt")},
               "brain": brain_s, "model": "fixture-model", "prompt_version": "p1",
               "screen": {"w": SCREEN[0], "h": SCREEN[1]}, "sent": {"w": SENT[0], "h": SENT[1]},
               "screenshot": rel, "next_screenshot": nxt,
               "window": {"app_class": "app", "title": None if redacted else "Window"},
               "privacy": s.get("privacy", "ok"),
               "candidates": cands() if brain == "jev" else None,
               "reply_raw": None if esc else json.dumps(cmds), "commands": [] if esc else cmds,
               "validation": s.get("validation", {"ok": True, "rejections": []}),
               "chooser": chooser,
               "escalation": {"reason": "low_confidence", "to_brain": "claude"} if esc else None,
               "executed": [] if esc else [{"command": c, "ok": True, "error": None} for c in cmds],
               "timings_ms": {"capture": 5, "prompt": 1, "model": 100, "execute": 10, "total": 120},
               "label_source": label, "escalated_no_label": esc}
        lines.append(rec)
    for o in outcomes:
        o = dict(o)
        o.update({"kind": "outcome", "schema": 1, "session_id": sid, "t_unix_ms": t0 + 99_000})
        o.setdefault("step", None)
        o.setdefault("detail", None)
        lines.append(o)
    (d / "steps.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    if audio:
        (d / "audio").mkdir()
        for utt, info in audio.items():
            with wave.open(str(d / "audio" / f"{utt}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 20))) for i in range(3200)))
            (d / "audio" / f"{utt}.json").write_text(json.dumps(info))


def hash_seed(sid, n):
    return (sum(map(ord, sid)) * 7 + n * 13) % 1000


def sc(step, req, ok=True):
    return {"type": "screen_changed", "value": ok, "step": step, "request_id": req}


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    # Local sessions: 6 sessions so a session-level split has material.
    for i in range(6):
        sid = f"sess-local-{i}"
        steps = [
            {"req": 0, "text": f"click ok {i}", "k": 0},                         # good, rated
            {"req": 1, "text": f"press cancel {i}", "k": 1},                     # done + screen_changed
            {"req": 2, "text": f"save the file {i}", "k": 2},                    # bad
            {"req": 3, "text": f"open menu {i}", "k": 3},                        # reasked
            {"req": 4, "text": f"press ok please {i}", "k": 0},                  # cancelled
            {"req": 5, "text": f"press cancel again {i}", "k": 1},               # done but no screen change (neutral)
        ]
        outs = [
            {"type": "rated", "value": "good", "request_id": 0},
            sc(0, 0), {"type": "done", "value": True, "request_id": 0},
            sc(1, 1), {"type": "done", "value": True, "request_id": 1},
            {"type": "rated", "value": "bad", "request_id": 2},
            {"type": "reasked", "value": 12.5, "request_id": 3, "detail": f"open the menu now {i}"},
            {"type": "cancelled", "value": True, "request_id": 4},
            sc(5, 5, False), {"type": "done", "value": True, "request_id": 5},
        ]
        write_session(root=out, sid=sid, brain="local", steps=steps, outcomes=outs,
                      t0=1_700_000_000_000 + i * 100_000)
    # Jev sessions
    for i in range(3):
        sid = f"sess-jev-{i}"
        steps = [
            {"req": 0, "text": f"click save {i}", "k": 2},
            {"req": 1, "text": f"click menu {i}", "k": 2},                      # wrong pick, rated bad
            {"req": 2, "text": f"hard request {i}", "k": None, "escalated": True},   # escalated_no_label
            {"req": 3, "text": "my password hunter2", "k": 0, "privacy": "redacted"},
            {"req": 4, "text": f"press ok {i}", "k": 0, "privacy": "skipped_shot"},
            {"req": 5, "text": f"bad validation {i}", "k": 0, "validation": {"ok": False, "rejections": ["off-screen"]}},
            {"req": 6, "text": f"empty {i}", "k": None, "commands": []},
            {"req": 7, "text": f"click menu {i}", "k": 3, "label": "user"},   # user redo of req 1
        ]
        outs = [
            {"type": "rated", "value": "good", "request_id": 0},
            sc(0, 0),
            {"type": "rated", "value": "bad", "request_id": 1},
            {"type": "rated", "value": "good", "request_id": 7},
            {"type": "correction", "value": "utt1", "request_id": 1, "detail": f"click menu {i}"},
        ]
        write_session(root=out, sid=sid, brain="jev", steps=steps, outcomes=outs,
                      audio={"utt1": {"utterance": "utt1", "transcript": "click men you", "correction": f"click menu {i}", "flagged": False},
                             "utt2": {"utterance": "utt2", "transcript": "press ok", "correction": None, "flagged": True},
                             "utt3": {"utterance": "utt3", "transcript": "unreviewed", "correction": None, "flagged": False}},
                      t0=1_700_001_000_000 + i * 100_000)
    # Must-be-excluded claude episode
    write_session(root=out, sid="sess-claude-0", brain="claude",
                  steps=[{"req": 0, "text": "claude did this", "k": 0, "label": "claude"}],
                  outcomes=[{"type": "rated", "value": "good", "request_id": 0}], t0=1_700_002_000_000)
    print(f"wrote fixtures to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: make_fixtures.py OUTDIR")
    main(Path(sys.argv[1]))
