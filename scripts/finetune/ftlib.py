"""Pure helpers shared by train/merge/eval: dataset loading, splitting, masking.

No torch import at module level so the tests stay light.

Row format (written by scripts/dataset):
  {"messages": [system, user, assistant], "meta": {...}}
  user content is a string or a list of {"type":"image","image":relpath} / {"type":"text","text":..}
  image paths are relative to the dataset directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

IGNORE = -100


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: bad json: {e}") from e
    return rows


def validate_row(row):
    """Return list of problems (empty = ok)."""
    errs = []
    m = row.get("messages")
    if not isinstance(m, list) or len(m) < 2:
        return ["messages missing or too short"]
    if m[-1].get("role") != "assistant":
        errs.append("last message is not assistant")
    if not any(x.get("role") == "user" for x in m):
        errs.append("no user message")
    if not _assistant_text(m[-1]).strip():
        errs.append("empty assistant text")
    return errs


def _assistant_text(msg):
    c = msg.get("content")
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c or [] if p.get("type") == "text")


def assistant_text(row):
    return _assistant_text(row["messages"][-1])


def episode_key(row):
    """Group key so frames of one episode never straddle train/held-out."""
    meta = row.get("meta") or {}
    for k in ("session_id", "episode", "episode_id", "session"):
        if meta.get(k):
            return str(meta[k])
    return json.dumps(row["messages"][:-1], sort_keys=True)[:4000]


def split_rows(rows, holdout=0.1, seed=0):
    """Deterministic split by episode key hash. Returns (train, heldout)."""
    train, held = [], []
    for r in rows:
        h = hashlib.sha256(f"{seed}:{episode_key(r)}".encode()).digest()
        frac = int.from_bytes(h[:8], "big") / 2**64
        (held if frac < holdout else train).append(r)
    if holdout > 0 and not held and len(train) > 1:  # tiny sets: keep at least one
        held.append(train.pop())
    return train, held


def split_messages(row):
    """(prompt_messages, answer_text)."""
    return row["messages"][:-1], assistant_text(row)


def collect_images(messages, base):
    """Resolve image refs to absolute paths (in order of appearance)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") == "image":
                    ref = p.get("image") or p.get("path")
                    out.append(str(Path(base) / ref) if not os.path.isabs(ref) else ref)
    return out


def to_template_messages(messages, base):
    """Make image refs absolute so processors can open them."""
    res = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = [dict(p, image=str(Path(base) / p["image"])) if p.get("type") == "image" and not os.path.isabs(p["image"]) else p for p in c]
        res.append({"role": m["role"], "content": c})
    return res


def mask_labels(input_ids, prompt_len):
    """Loss on assistant tokens only: everything before prompt_len is IGNORE."""
    return [IGNORE] * prompt_len + list(input_ids[prompt_len:])


def end_turn_suffix():
    return "<|im_end|>\n"


def pad_batch(seqs, pad_id, ignore=IGNORE):
    """seqs: list of (ids, labels). Right-pad; returns dict of lists."""
    n = max(len(i) for i, _ in seqs)
    ids = [i + [pad_id] * (n - len(i)) for i, _ in seqs]
    lab = [l + [ignore] * (n - len(l)) for _, l in seqs]
    att = [[1] * len(i) + [0] * (n - len(i)) for i, _ in seqs]
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def parse_decision(text):
    """Parse a model reply into {"commands": [...]} ; accepts a bare command array
    (dataset format) or the bench object {"say","commands","done"}. None if invalid."""
    text = text.strip()
    if "```" in text and text.count("```") >= 2:
        text = text.replace("```json", "```").split("```")[1].strip()
    for opener in ("{", "["):
        s = text.find(opener)
        if s < 0:
            continue
        try:
            o, _ = json.JSONDecoder().raw_decode(text[s:])
        except Exception:
            continue
        if isinstance(o, list):
            return {"commands": o}
        if isinstance(o, dict) and isinstance(o.get("commands"), list):
            return o
    return None


def first_click(o):
    for c in o.get("commands", []):
        if isinstance(c, dict) and c.get("type") in ("computer.click", "computer.move"):
            x, y = c.get("x"), c.get("y")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                return float(x), float(y)
            return None
    return None


def score_pair(pred_text, gold_text, tol=0.03):
    """Compare a model reply to the gold assistant reply.
    Returns dict: valid, type_match (first command type), click_ok (within tol of
    normalised/pixel-equal coordinates, or both have no click)."""
    p, g = parse_decision(pred_text), parse_decision(gold_text)
    r = {"valid": p is not None, "type_match": False, "click_ok": False}
    if p is None or g is None:
        return r
    pt = [c.get("type") for c in p["commands"] if isinstance(c, dict)]
    gt = [c.get("type") for c in g["commands"] if isinstance(c, dict)]
    r["type_match"] = bool(pt[:1] == gt[:1])
    pc, gc = first_click(p), first_click(g)
    if pc is None and gc is None:
        r["click_ok"] = True
    elif pc and gc:
        scale = max(abs(gc[0]), abs(gc[1]), 1.0)
        r["click_ok"] = abs(pc[0] - gc[0]) <= tol * scale and abs(pc[1] - gc[1]) <= tol * scale
    return r


def summarise(scores):
    n = max(len(scores), 1)
    return {k: sum(s[k] for s in scores) / n for k in ("valid", "type_match", "click_ok")} | {"n": len(scores)}


CHOOSER_SYSTEM = "Pick the screen element that best fits the request. Reply with the id of one candidate, or none."


def chooser_to_messages(row):
    """chooser_sft row -> same {"messages","meta"} shape as vlm_sft."""
    cands = "\n".join(
        f'{c["id"]}: {c.get("role", "")} "{c.get("label", "")}" bbox={c.get("bbox")}' for c in row["candidates"]
    )
    text = f"Request: {row['request']}\nCandidates:\n{cands}"
    return {
        "messages": [
            {"role": "system", "content": row.get("system") or CHOOSER_SYSTEM},
            {"role": "user", "content": [{"type": "image", "image": row["image"]}, {"type": "text", "text": text}]},
            {"role": "assistant", "content": str(row["chosen"])},
        ],
        "meta": row.get("meta", {}),
    }


def load_dataset_dir(ds, kind="vlm_sft"):
    """Return (train, heldout) from a dataset dir. Uses the builder's per-session
    <kind>.train/.val/.test files when present, else splits <kind>.jsonl here.
    Heldout = test if non-empty else val."""
    ds = Path(ds)
    conv = chooser_to_messages if kind.startswith("chooser") else (lambda r: r)

    def ld(name):
        p = ds / name
        return [conv(r) for r in load_jsonl(p)] if p.exists() else []

    train, val, test = ld(f"{kind}.train.jsonl"), ld(f"{kind}.val.jsonl"), ld(f"{kind}.test.jsonl")
    if not train:
        return split_rows(ld(f"{kind}.jsonl"), 0.1)
    return train, (test or val)
