#!/usr/bin/env python3
"""System-1 (--brain jev) decider benchmark.

usage (wrap the GPU job in the shared lock):
  flock /tmp/af-gpu.lock scripts/bench-jev.py --serve qwen35-4b-q6 [--port 8092] [--items items2.json]
  scripts/bench-jev.py --url http://127.0.0.1:8092/v1          # against a running server

Measures, per bench item, one System-1 decision (screenshot + request + labelled candidates,
max_tokens=1, logprobs renormalised over the offered labels) with two candidate lists:
  gt   target box always present (recall 100%) plus distractors: every element of the page
       for the generated web pages, OCR boxes elsewhere. Upper bound for the decider.
  ocr  Tesseract boxes only (no AT-SPI for static images). Realistic fallback extraction.
The request text, option list and body mirror src/brain/jev.rs (Decider::body).
Reports latency p50/p95, accuracy, accuracy by confidence bucket and a suggested threshold.
Bench data defaults to ~/.local/share/freefall/bench.
"""
import argparse, base64, io, json, os, signal, statistics as st, subprocess, sys, time
import requests
from PIL import Image

B = os.path.expanduser("~/.local/share/freefall/bench")
M = os.path.expanduser("~/models")
LLAMA = os.path.expanduser("~/.local/share/freefall/llama.cpp/build/bin/llama-server")
MODELS = {
    "qwen35-4b-q6": ("qwen35-4b/Qwen3.5-4B-Q6_K.gguf", "qwen35-4b/mmproj-F16.gguf"),
    "qwen35-4b-q8": ("qwen35-4b/Qwen3.5-4B-Q8_0.gguf", "qwen35-4b/mmproj-F16.gguf"),
    "qwen35-9b-q4": ("qwen35-9b/Qwen3.5-9B-Q4_K_M.gguf", "qwen35-9b/mmproj-F16.gguf"),
    "holo31-4b": ("holo31-4b/Holo-3.1-4B.Q6_K.gguf", "holo31-4b/Holo-3.1-4B.mmproj-f16.gguf"),
}
LABELS = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]
SYSTEM = ("You choose the one on-screen element to act on next for the user's request. "
          "Reply with exactly one option label.")
WEB_Y = 87  # chromium viewport top inside the window (see make_items2.py)
ROLE = {"menu": "menu item", "tb": "push button", "tab": "page tab", "chk": "check box",
        "rad": "radio button", "sel": "combo box", "btn": "push button", "lnk": "link",
        "txt": "text", "nav": "link", "tag": "link", "w": "text", "rel": "link", "ft": "link"}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0


def ocr_boxes(img):
    """Tesseract TSV, words on a line grouped when closer than 1.2 line heights (as in candidates.rs)."""
    buf = io.BytesIO(); img.save(buf, "PNG")
    t0 = time.time()
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"], input=buf.getvalue(),
                         capture_output=True, check=True).stdout.decode()
    dt = time.time() - t0
    words = []
    for row in out.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip() or float(f[10]) < 40: continue
        l, t, w, h = map(float, f[6:10])
        words.append(((f[2], f[3], f[4]), f[11].strip(), [l, t, l + w, t + h]))
    res, cur = [], None
    for line, text, b in words:
        if cur and cur[0] == line and b[0] - cur[2][2] <= 1.2 * (cur[2][3] - cur[2][1]):
            cur[1] += " " + text; cur[2] = [cur[2][0], min(cur[2][1], b[1]), b[2], max(cur[2][3], b[3])]
        else:
            if cur: res.append(cur)
            cur = [line, text, b]
    if cur: res.append(cur)
    return [{"role": "text", "name": " ".join(c[1].split())[:60], "bbox": c[2]} for c in res], dt


def merge(els, cap=52):
    """Dedupe by IoU, cap, reading order, label (mirrors candidates::merge for one source)."""
    kept = []
    for e in sorted(els, key=lambda e: -((e["bbox"][2]-e["bbox"][0]) * (e["bbox"][3]-e["bbox"][1]))):
        b = e["bbox"]
        if (b[2]-b[0]) * (b[3]-b[1]) < 4 or any(iou(k["bbox"], b) >= 0.5 for k in kept): continue
        kept.append(e)
    kept = kept[:cap]
    kept.sort(key=lambda e: (int(e["bbox"][1] // 8), e["bbox"][0], e["bbox"][1], e["role"], e["name"]))
    return [dict(e, label=LABELS[i]) for i, e in enumerate(kept)]


def page_rects(item):
    f = {"web_prefs": "rects_app.json", "web_article": "rects_article.json"}.get(item["id"].split(":")[0])
    if not f: return []
    out = []
    for key, (l, t, r, b) in json.load(open(f"{B}/web/{f}"))["r"].items():
        pre, _, rest = key.partition("_")
        out.append({"role": ROLE.get(pre, "text"), "name": rest.replace("_", " "), "bbox": [l, t + WEB_Y, r, b + WEB_Y]})
    return out


def centre_in(c, box):
    x, y = (c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def body(model, uri, request, cands):
    opts = [(c["label"], f'{c["role"]}: {c["name"]}' if c["name"] else c["role"]) for c in cands]
    opts += [("-", "none of these fits"), ("?", "needs planning, typing text or a question"),
             ("!", "the request is already complete")]
    text = f"Request: {request}\nWhich element should be acted on next? Options:\n"
    text += "".join(f"{l}: {d}\n" for l, d in opts) + "Answer with the single label only."
    return {"model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": text}]}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 40, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}}, [l for l, _ in opts]


def decide(url, bd, valid):
    t0 = time.time()
    r = requests.post(url + "/chat/completions", json=bd, timeout=120); r.raise_for_status()
    dt = time.time() - t0
    top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    mass = {}
    import math
    for t in top:
        tok = t["token"].strip()
        if len(tok) == 1 and tok in valid: mass[tok] = mass.get(tok, 0) + math.exp(t["logprob"])
    tot = sum(mass.values())
    if tot <= 0: return None, {}, 0.0, dt, r.json().get("usage", {})
    p = {k: v / tot for k, v in mass.items()}
    best = max(p, key=lambda k: (p[k], -ord(k)))
    return best, p, p[best], dt, r.json().get("usage", {})


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def summarise(rows, label):
    lat = [r["dt"] for r in rows]; warm = lat[1:] or lat
    acc = sum(r["correct"] for r in rows) / len(rows)
    out = {"variant": label, "n": len(rows), "accuracy": round(acc, 3),
           "recall": round(sum(r["present"] for r in rows) / len(rows), 3),
           "acc_when_present": round(sum(r["correct"] for r in rows if r["present"]) / max(1, sum(r["present"] for r in rows)), 3),
           "latency_p50": round(st.median(warm), 3), "latency_p95": round(pct(warm, .95), 3),
           "avg_prompt_tokens": round(st.mean(r["pt"] for r in rows)), "avg_candidates": round(st.mean(r["ncand"] for r in rows), 1)}
    buckets = [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]
    cal = []
    for lo, hi in buckets:
        sel = [r for r in rows if lo <= r["conf"] < hi]
        cal.append({"conf": f"{lo:.1f}-{min(hi, 1):.1f}", "n": len(sel),
                    "accuracy": round(sum(r["correct"] for r in sel) / len(sel), 3) if sel else None})
    out["calibration"] = cal
    # Threshold sweep: accepted = confident, not '-'/'?'; accepted accuracy and coverage.
    sweep = []
    for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        acc_rows = [r for r in rows if r["conf"] >= th and r["choice"] not in "-?"]
        sweep.append({"threshold": th, "coverage": round(len(acc_rows) / len(rows), 3),
                      "accepted_accuracy": round(sum(r["correct"] for r in acc_rows) / len(acc_rows), 3) if acc_rows else None})
    out["sweep"] = sweep
    good = [s for s in sweep if s["accepted_accuracy"] is not None and s["accepted_accuracy"] >= 0.95]
    out["suggested_threshold"] = max(good, key=lambda s: s["coverage"])["threshold"] if good else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", choices=MODELS, help="start (and stop) my own llama-server for this model")
    ap.add_argument("--port", type=int, default=8092); ap.add_argument("--url")
    ap.add_argument("--model", default="jev"); ap.add_argument("--items", default="items2.json")
    ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--out")
    ap.add_argument("--ctx", type=int, default=6144)
    a = ap.parse_args()
    url = a.url or f"http://127.0.0.1:{a.port}/v1"
    proc = None
    if a.serve:
        m, mp = MODELS[a.serve]
        proc = subprocess.Popen([LLAMA, "-m", f"{M}/{m}", "--mmproj", f"{M}/{mp}", "-ngl", "99", "-fa", "on",
                                 "-c", str(a.ctx), "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
                                 "--parallel", "1", "--host", "127.0.0.1", "--port", str(a.port)],
                                stdout=open(f"{B}/jev_llama_{a.port}.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(180):
            try:
                if requests.get(url.replace("/v1", "/health"), timeout=1).ok: break
            except Exception: pass
            if proc.poll() is not None: sys.exit("server died; see log")
            time.sleep(1)
    try:
        items = json.load(open(f"{B}/{a.items}"))
        data = []
        for it in items:
            img = Image.open(it["image"]).convert("RGB")
            if img.size != (1280, 720): img = img.resize((1280, 720))
            buf = io.BytesIO(); img.save(buf, "JPEG", quality=85)
            uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            ocr, ocr_dt = ocr_boxes(img)
            box = it["targets"][0]["box"] if it["expect_click"] else None
            gt = page_rects(it)
            if box:
                tgt = {"role": "text", "name": it["targets"][0]["label"], "bbox": box}
                if not gt:
                    gt = [o for o in ocr if iou(o["bbox"], box) < 0.3] + [tgt]
                elif not any(iou(g["bbox"], box) > 0.5 for g in gt):
                    gt.append(tgt)
            data.append((it, uri, merge(gt), merge(ocr), ocr_dt, box))
        # warm-up (not counted)
        it, uri, g, o, _, _ = data[0]
        bd, v = body(a.model, uri, it["user_request"].removeprefix("User request: "), g); decide(url, bd, v)
        rows = {"gt": [], "ocr": []}
        for rep in range(a.repeats):
            for it, uri, g, o, ocr_dt, box in data:
                req = it["user_request"].removeprefix("User request: ")
                for name, cands in (("gt", g), ("ocr", o)):
                    bd, v = body(a.model, uri, req, cands)
                    choice, p, conf, dt, usage = decide(url, bd, v)
                    pick = next((c for c in cands if c["label"] == choice), None)
                    if box is None:
                        present, correct = True, choice == "!"
                    else:
                        present = any(centre_in(c, box) for c in cands)
                        correct = bool(pick and centre_in(pick, box))
                        if not present and choice in ("-", "?"): correct = False
                    rows[name].append({"id": it["id"], "choice": choice or "", "conf": conf, "dt": dt, "correct": correct,
                                       "present": present, "ncand": len(cands), "pt": usage.get("prompt_tokens", 0),
                                       "ocr_ms": round(ocr_dt * 1000)})
        summ = {"key": a.serve or a.url, "items": a.items, "n_items": len(items),
                "ocr_ms_p50": round(st.median(r["ocr_ms"] for r in rows["ocr"])),
                "variants": [summarise(rows[k], k) for k in ("gt", "ocr")]}
        out = a.out or f"{B}/results_jev_{a.serve or 'server'}.json"
        json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1)
        print(json.dumps(summ, indent=1)); print("wrote", out)
    finally:
        if proc:
            proc.send_signal(signal.SIGTERM)
            try: proc.wait(20)
            except Exception: proc.kill()


if __name__ == "__main__":
    main()
