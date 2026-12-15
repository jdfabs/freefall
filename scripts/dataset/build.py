#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10"]
# ///
"""Build fine-tuning datasets from local freefall usage episodes.

Input:  episodes dir (docs/episode-format.md, schema 1)
Output: <out>/{chooser_sft,chooser_dpo,vlm_sft,stt}.jsonl (+ per-split copies),
        images/, audio/, stats.json, splits.json, DATASET_CARD.md
Only local-model data exists: episodes with brain=claude or label_source=claude
are refused. Source episodes are never modified.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

TRUST = {"unverified": 1, "verified": 2, "user": 3}
ALLOWED_BRAINS = {"local", "jev"}
ALLOWED_SOURCES = {"local-model", "jev-chooser", "user", "none"}
NEG_TYPES = {"cancelled", "stopped", "barge_in"}

COORDS_NOTE = ("Give every x and y as a number from 0 to 1000 across the screenshot "
               "(0,0 top-left; 1000,1000 bottom-right), not pixels.")
VLM_SYSTEM = ("You control a desktop by replying with computer commands as JSON only. "
              "Look at the screenshot and the user's request and reply with the commands to run. " + COORDS_NOTE)
CHOOSER_SYSTEM = ("Pick the screen element that best fits the request. "
                  "Reply with the id of one candidate, or none.")


# ---------------------------------------------------------------- coordinates
def _rround(x):  # Rust f64::round: half away from zero
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def _to_norm(v, extent):
    """Inverse of Rust `norm` (src/brain/local.rs): px -> 0..1000."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    return int(min(1000, max(0, _rround(v * 1000.0 / extent))))


def _to_px(v, extent):
    """Mirror of Rust `norm`: 0..1000 -> px, round, clamp to [0, extent-1]."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    return float(min(extent - 1.0, max(0.0, _rround(v * extent / 1000.0))))


def _map_point(p, w, h, f):
    if isinstance(p, dict):
        if "x" in p:
            p["x"] = f(p["x"], w)
        if "y" in p:
            p["y"] = f(p["y"], h)
    elif isinstance(p, list) and len(p) >= 2:
        p[0], p[1] = f(p[0], w), f(p[1], h)
    elif isinstance(p, str) and "," in p:
        a, b = p.split(",", 1)
        try:
            x, y = f(float(a), w), f(float(b), h)
        except ValueError:
            return p
        return f"{x},{y}"
    return p


def _map_command(cmd, w, h, f):
    cmd = json.loads(json.dumps(cmd))
    t = cmd.get("type", "")
    if t in ("computer.click", "computer.move"):
        r = _map_point(cmd, w, h, f)
    elif t == "computer.drag":
        for end in ("from", "to"):
            if end in cmd:
                cmd[end] = _map_point(cmd[end], w, h, f)
    elif t == "computer.ink":
        cmd["points"] = [_map_point(p, w, h, f) for p in cmd.get("points", [])]
    return cmd


def normalise_command(cmd, sent_w, sent_h):
    """Sent-image pixels -> Qwen 0-1000."""
    return _map_command(cmd, sent_w, sent_h, _to_norm)


def denormalise_command(cmd, sent_w, sent_h):
    """Python mirror of Rust `denormalise_command` (used by the round-trip test)."""
    return _map_command(cmd, sent_w, sent_h, _to_px)


def reply_text(step, norm_cmds):
    """Assistant reply in the same JSON shape the model originally emitted."""
    shape = None
    try:
        shape = json.loads(step.get("reply_raw") or "")
    except (ValueError, TypeError):
        pass
    if isinstance(shape, dict) and "commands" in shape:
        shape["commands"] = norm_cmds
        return json.dumps(shape)
    if isinstance(shape, dict) and "type" in shape and len(norm_cmds) == 1:
        return json.dumps(norm_cmds[0])
    return json.dumps(norm_cmds)


# --------------------------------------------------------------------- loading
class Refused(Exception):
    pass


def load_episode(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("brain") not in ALLOWED_BRAINS:
        raise Refused(f"brain={meta.get('brain')!r}")
    steps, outcomes = [], []
    for line in (d / "steps.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "claude" in (r.get("brain"), r.get("label_source")):
            raise Refused("claude brain/label_source in steps")
        if r.get("label_source") not in ALLOWED_SOURCES and r.get("kind", "step") == "step":
            raise Refused(f"unknown label_source {r.get('label_source')!r}")
        (outcomes if r.get("kind") == "outcome" else steps).append(r)
    return meta, steps, outcomes


# -------------------------------------------------------------------- outcomes
def classify(steps, outcomes):
    """Return {step_idx: (label, trust, outcome_str)} with label in pos/neg/neutral.

    Rules (precise):
    - Request-level negatives (rated bad, reasked, cancelled/stopped/barge_in) blame the
      LAST step of that request; step-level negatives blame that step. Earlier steps of
      the request are neutral (excluded).
    - Positive/user: rated good (request-level: every step of the request; step-level: that step),
      or label_source == "user".
    - Positive/verified: request has a `done` outcome AND the step has screen_changed=true,
      and the request has no negative outcome.
    - Everything else is neutral (unverified; positive only if --min-trust unverified and
      there is no negative evidence and the step executed ok).
    """
    by_req = defaultdict(list)
    for s in steps:
        by_req[s["request_id"]].append(s["step"])
    req_o, step_o = defaultdict(list), defaultdict(list)
    for o in outcomes:
        if o.get("step") is not None:
            step_o[o["step"]].append(o)
        else:
            req_o[o["request_id"]].append(o)
    res = {}
    for s in steps:
        n, rid = s["step"], s["request_id"]
        last = by_req[rid][-1] == n
        ro = req_o.get(rid, [])
        so = step_o.get(n, [])
        allo = ro + so
        tag = lambda o: o["type"] + (f":{o['value']}" if o["type"] == "rated" else "")
        neg = [o for o in so if _is_neg(o)] + ([o for o in ro if _is_neg(o)] if last else [])
        req_neg = any(_is_neg(o) for o in ro)
        good = [o for o in allo if o["type"] == "rated" and o.get("value") == "good"]
        if neg:
            res[n] = ("neg", 0, ",".join(sorted({tag(o) for o in neg})))
        elif req_neg:
            res[n] = ("neutral", 0, "earlier_step_of_failed_request")
        elif s.get("label_source") == "user":
            res[n] = ("pos", 3, "user_label")
        elif good:
            res[n] = ("pos", 3, "rated:good")
        elif any(o["type"] == "done" for o in ro) and any(
                o["type"] == "screen_changed" and o.get("value") is True for o in so):
            res[n] = ("pos", 2, "done+screen_changed")
        else:
            res[n] = ("neutral", 1, "unconfirmed")
    return res


def _is_neg(o):
    return o["type"] in NEG_TYPES or o["type"] == "reasked" or (
        o["type"] == "rated" and o.get("value") == "bad")


# ---------------------------------------------------------------------- helpers
def dhash(path: Path):
    im = Image.open(path).convert("L").resize((9, 8))
    px = im.tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def split_sessions(sids, val_frac, test_frac, seed):
    order = sorted(sids, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    n = len(order)
    nt = round(n * test_frac) if n >= 3 else 0
    nv = round(n * val_frac) if n >= 3 else 0
    if n >= 3:
        nt, nv = max(nt, 1) if test_frac > 0 else 0, max(nv, 1) if val_frac > 0 else 0
    out = {}
    for i, s in enumerate(order):
        out[s] = "test" if i < nt else "val" if i < nt + nv else "train"
    return out


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def candidate_for_command(step):
    """Candidate id whose bbox contains the first click-like point of the step's commands."""
    for c in step.get("commands") or []:
        if c.get("type") in ("computer.click", "computer.move") and isinstance(c.get("x"), (int, float)):
            for cand in step.get("candidates") or []:
                x, y, w, h = cand["bbox"]
                if x <= c["x"] <= x + w and y <= c["y"] <= y + h:
                    return cand["id"]
    return None


def chosen_id(step):
    if step.get("label_source") == "jev-chooser" and step.get("chooser"):
        return step["chooser"].get("chosen")
    return candidate_for_command(step)


# ------------------------------------------------------------------------ build
def build(episodes: Path, out: Path, min_trust="verified", val_frac=0.1, test_frac=0.1, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    refused, sessions = {}, {}
    for d in sorted(p for p in episodes.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        try:
            meta, steps, outcomes = load_episode(d)
        except Refused as e:
            refused[d.name] = str(e)
            continue
        sessions[meta["session_id"]] = (d, meta, steps, outcomes)
    splits = split_sessions(list(sessions), val_frac, test_frac, seed)
    min_t = TRUST[min_trust]

    pos, neg = [], []  # (session, step, info)
    for sid, (d, meta, steps, outcomes) in sessions.items():
        cls = classify(steps, outcomes)
        for s in steps:
            stats["steps_total"] += 1
            reason = None
            if s.get("privacy") != "ok":
                reason = "privacy_" + str(s.get("privacy"))
            elif s.get("escalated_no_label"):
                reason = "escalated_no_label"
            elif not (s.get("validation") or {}).get("ok", False):
                reason = "validation_failed"
            elif not s.get("commands"):
                reason = "empty_commands"
            elif not s.get("screenshot") or not (d / s["screenshot"]).exists():
                reason = "no_screenshot"
            elif not (s.get("request") or {}).get("text"):
                reason = "no_request_text"
            elif any(not e.get("ok") for e in s.get("executed") or []):
                reason = "execution_failed"
            if reason:
                stats["filtered_" + reason] += 1
                continue
            label, trust, oc = cls[s["step"]]
            if label in ("pos", "neutral") and trust >= min_t:
                pos.append((sid, s, trust, oc))
            elif label == "neg":
                neg.append((sid, s, trust, oc))
            else:
                stats["excluded_neutral_or_below_min_trust"] += 1

    img_dir = out / "images"

    def image(sid, s):
        d = sessions[sid][0]
        rel = f"images/{sid}_{s['step']}.jpg"
        link_or_copy(d / s["screenshot"], out / rel)
        return rel

    def meta_of(sid, s, trust, oc):
        return {"session_id": sid, "step": s["step"], "request_id": s["request_id"],
                "label_source": s["label_source"], "outcome": oc, "trust": trust,
                "brain": s.get("brain"), "split": splits[sid]}

    # dedup: near-identical screenshot + same request + same label
    def dedup(items, labelfn):
        kept, seen = [], defaultdict(list)
        for it in items:
            sid, s = it[0], it[1]
            h = dhash(sessions[sid][0] / s["screenshot"])
            key = (s["request"]["text"], labelfn(s))
            if any(bin(h ^ o).count("1") <= 4 for o in seen[key]):
                stats["deduped"] += 1
                continue
            seen[key].append(h)
            kept.append(it)
        return kept

    # (b) VLM SFT
    vlm = []
    for sid, s, trust, oc in dedup(pos, lambda s: json.dumps(s["commands"], sort_keys=True)):
        w, h = s["sent"]["w"], s["sent"]["h"]
        cmds = [normalise_command(c, w, h) for c in s["commands"]]
        vlm.append({"messages": [
            {"role": "system", "content": VLM_SYSTEM},
            {"role": "user", "content": [{"type": "image", "image": image(sid, s)},
                                         {"type": "text", "text": f"Request: {s['request']['text']}"}]},
            {"role": "assistant", "content": reply_text(s, cmds)}],
            "meta": {**meta_of(sid, s, trust, oc), "sent": {"w": w, "h": h}}})

    # (a) chooser SFT / DPO (jev steps with candidates)
    def cands_view(s):
        return [{"id": c["id"], "label": c["label"], "role": c.get("role"), "bbox": c["bbox"]}
                for c in s["candidates"]]

    chooser_pos = [(sid, s, t, o) for sid, s, t, o in pos if s.get("candidates") and chosen_id(s)]
    csft = []
    for sid, s, trust, oc in dedup(chooser_pos, chosen_id):
        csft.append({"system": CHOOSER_SYSTEM, "image": image(sid, s), "request": s["request"]["text"],
                     "candidates": cands_view(s), "chosen": chosen_id(s),
                     "meta": meta_of(sid, s, trust, oc)})

    label_of = lambda s, cid: next((c["label"] for c in s["candidates"] if c["id"] == cid), None)
    cdpo = []
    for sid, s, trust, oc in neg:
        if not s.get("candidates"):
            continue
        rej = chosen_id(s)
        if not rej:
            continue
        detail = {o.get("detail") for o in sessions[sid][3]
                  if o["type"] == "reasked" and o["request_id"] == s["request_id"]}
        texts = {s["request"]["text"]} | {x for x in detail if x}
        best = None
        for sid2, p, t2, o2 in pos:
            if sid2 != sid or p["step"] <= s["step"] or not p.get("candidates"):
                continue
            same_req = p["request"]["text"] in texts or (
                p["request_id"] == s["request_id"] and p["label_source"] == "user")
            pc = chosen_id(p)
            if not same_req or not pc:
                continue
            lab = label_of(p, pc)
            target = next((c["id"] for c in s["candidates"] if c["label"] == lab), None)
            if target and target != rej:
                best = (p, t2, o2, target)
                break
        if best:
            p, t2, o2, target = best
            cdpo.append({"system": CHOOSER_SYSTEM, "image": image(sid, s), "request": s["request"]["text"],
                         "candidates": cands_view(s), "chosen": target, "rejected": rej,
                         "meta": {**meta_of(sid, s, 0, oc), "chosen_from_step": p["step"],
                                  "chosen_outcome": o2, "chosen_trust": t2,
                                  "label_source": p["label_source"], "rejected_label_source": s["label_source"]}})
    stats["negative_steps"] = len(neg)

    # (c) STT
    stt = []
    for sid, (d, meta, steps, outcomes) in sessions.items():
        corr = {str(o["value"]): o.get("detail") for o in outcomes if o["type"] == "correction"}
        for j in sorted((d / "audio").glob("*.json")) if (d / "audio").exists() else []:
            info = json.loads(j.read_text())
            wav = j.with_suffix(".wav")
            utt = info.get("utterance", j.stem)
            text = corr.get(utt) or info.get("correction")
            src = "corrected"
            if not text:
                if info.get("flagged") and info.get("transcript"):
                    text, src = info["transcript"], "original_flagged"
                else:
                    stats["stt_dropped_unreviewed"] += 1
                    continue
            if not wav.exists():
                continue
            rel = f"audio/{sid}_{wav.name}"
            link_or_copy(wav, out / rel)
            stt.append({"audio": rel, "text": text, "text_source": src,
                        "meta": {"session_id": sid, "utterance": utt, "label_source": "user",
                                 "split": splits[sid]}})

    sets = {"chooser_sft": csft, "chooser_dpo": cdpo, "vlm_sft": vlm, "stt": stt}
    for name, rows in sets.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        for sp in ("train", "val", "test"):
            with open(out / f"{name}.{sp}.jsonl", "w") as f:
                for r in rows:
                    if r["meta"]["split"] == sp:
                        f.write(json.dumps(r) + "\n")
    (out / "splits.json").write_text(json.dumps(splits, indent=1, sort_keys=True))
    st = {"min_trust": min_trust, "seed": seed, "val_frac": val_frac, "test_frac": test_frac,
          "sessions": len(sessions), "refused_episodes": refused,
          "sessions_per_split": dict(Counter(splits.values())),
          "rows": {k: len(v) for k, v in sets.items()},
          "rows_per_split": {k: dict(Counter(r["meta"]["split"] for r in v)) for k, v in sets.items()},
          "label_source": {k: dict(Counter(r["meta"]["label_source"] for r in v)) for k, v in sets.items()},
          "counters": dict(stats)}
    (out / "stats.json").write_text(json.dumps(st, indent=1))
    write_card(out, st)
    return st


def write_card(out: Path, st):
    (out / "DATASET_CARD.md").write_text(f"""# Dataset card

Built from local freefall usage episodes (local models only: `local`, `jev`).
Nothing from Claude is present; episodes with brain/label_source `claude` are refused.
Local only, never upload.

- min trust: `{st['min_trust']}` (user > verified > unverified); seed {st['seed']}
- sessions: {st['sessions']} split by session: {st['sessions_per_split']}
- refused episodes: {st['refused_episodes'] or 'none'}
- rows: {st['rows']}
- rows per split: {st['rows_per_split']}
- label sources: {st['label_source']}
- filters / counters: {st['counters']}

Files: `chooser_sft.jsonl`, `chooser_dpo.jsonl`, `vlm_sft.jsonl` (Qwen chat/image format,
coordinates 0-1000 normalised over the sent image), `stt.jsonl`; per-split copies
`<name>.{{train,val,test}}.jsonl`; `images/`, `audio/`, `splits.json`, `stats.json`.
See docs/usage-data.md for label semantics.
""")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=Path,
                    default=Path.home() / ".local/share/freefall/episodes")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-trust", choices=list(TRUST), default="verified")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.out.resolve() == a.episodes.resolve() or a.episodes.resolve() in a.out.resolve().parents:
        sys.exit("refusing to write output inside the episodes directory")
    st = build(a.episodes, a.out, a.min_trust, a.val_frac, a.test_frac, a.seed)
    print(json.dumps({"rows": st["rows"], "sessions_per_split": st["sessions_per_split"],
                      "refused": list(st["refused_episodes"])}))


if __name__ == "__main__":
    main()
