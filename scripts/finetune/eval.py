#!/usr/bin/env python3
"""Evaluate a served model (llama-server, OpenAI API) before/after fine-tuning.

  eval.py serve   --model X.gguf --mmproj mmproj.gguf [--port 8092]   # start llama-server (prints pid); stop with `kill PID`
  eval.py bench   --tag base  --url http://127.0.0.1:8091/v1          # runs the existing bench2.py (items2.json), saves results
  eval.py heldout --tag base  --url ... --dataset DS [--kind vlm_sft] # scores held-out dataset rows against gold replies
  eval.py compare base tuned                                          # side-by-side table of two tags (bench + heldout)

Results go to <results dir>/{bench,heldout}_<tag>.json (default scripts/finetune/out/eval).
Always compare runs made with the same protocol (same items, same decoding, same dataset split).
Wrap `serve`/`bench`/`heldout` in `flock /tmp/af-gpu.lock` when the GPU is shared.
"""
import argparse, base64, io, json, os, statistics as st, subprocess, sys, time
from pathlib import Path

import ftlib

BENCH = Path(os.path.expanduser("~/.local/share/freefall/bench"))
LLAMA_SERVER = Path(os.path.expanduser("~/.local/share/freefall/llama.cpp/build/bin/llama-server"))
RES = Path(os.environ.get("FINETUNE_EVAL_DIR", Path(__file__).parent / "out" / "eval"))


def cmd_serve(a):
    log = open(RES / f"serve_{a.port}.log", "w")
    p = subprocess.Popen([str(LLAMA_SERVER), "-m", a.model, "--mmproj", a.mmproj, "-ngl", "99", "-fa", "on", "-c", str(a.ctx),
                          "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}', "--host", "127.0.0.1", "--port", str(a.port)],
                         stdout=log, stderr=subprocess.STDOUT)
    import requests
    for _ in range(180):
        try:
            if requests.get(f"http://127.0.0.1:{a.port}/health", timeout=2).ok:
                print(f"ready pid {p.pid} url http://127.0.0.1:{a.port}/v1"); return
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit(f"llama-server died, see {log.name}")
        time.sleep(1)
    p.kill(); sys.exit("llama-server not ready in 180 s")


def bench_summary(path):
    d = json.load(open(path)); rows = d["rows"]
    clicks = [r for r in rows if "hit_norm" in r]
    return {"n": len(rows), "json_valid": sum(bool(r.get("json_valid")) for r in rows) / max(len(rows), 1),
            "hit_norm": sum(bool(r.get("hit_norm")) for r in clicks) / max(len(clicks), 1),
            "hit_raw": sum(bool(r.get("hit_raw")) for r in clicks) / max(len(clicks), 1), "n_click": len(clicks),
            "total_s_median": st.median(r["total"] for r in rows) if rows else None, "vram_peak_mib": d.get("vram_peak")}


def cmd_bench(a):
    out = RES / f"bench_{a.tag}.json"
    subprocess.check_call([sys.executable, str(BENCH / "bench2.py"), a.tag, "--url", a.url, "--passes", str(a.passes), "--out", str(out)])
    print(json.dumps(bench_summary(out), indent=1))


def img_uri(path, max_px=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def to_api_messages(prompt_msgs, base):
    out = []
    for m in prompt_msgs:
        c = m["content"]
        if isinstance(c, list):
            c = [{"type": "image_url", "image_url": {"url": img_uri(Path(base) / p["image"])}} if p["type"] == "image" else p for p in c]
        out.append({"role": m["role"], "content": c})
    return out


def cmd_heldout(a):
    import requests
    ds = Path(a.dataset)
    _, held = ftlib.load_dataset_dir(ds, a.kind)
    if a.limit: held = held[: a.limit]
    scores, rows = [], []
    for r in held:
        prompt, gold = ftlib.split_messages(r)
        body = {"model": "local", "temperature": 0.0, "max_tokens": 400, "messages": to_api_messages(prompt, ds),
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        reply = requests.post(a.url + "/chat/completions", json=body, timeout=300).json()["choices"][0]["message"]["content"]
        if a.kind.startswith("chooser"):
            s = {"valid": bool(reply.strip()), "type_match": True, "click_ok": reply.strip().strip('"') == gold.strip()}
        else:
            s = ftlib.score_pair(reply, gold)
        scores.append(s); rows.append({"reply": reply, "gold": gold, "latency": time.time() - t0, **s})
    summ = ftlib.summarise(scores) | {"latency_median": st.median(x["latency"] for x in rows) if rows else None, "kind": a.kind}
    json.dump({"summary": summ, "rows": rows, "dataset": str(ds)}, open(RES / f"heldout_{a.tag}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - h) / d, (c + h) / d)


def fmt(p, n):
    lo, hi = wilson(round(p * n), n)
    return f"{p*100:5.1f}% [{lo*100:.0f}-{hi*100:.0f}] n={n}"


def cmd_compare(a):
    print(f"{'metric':<22}{a.before:<32}{a.after:<32}")
    for kind, summ in (("bench", bench_summary), ("heldout", lambda p: json.load(open(p))["summary"])):
        pb, pa = RES / f"{kind}_{a.before}.json", RES / f"{kind}_{a.after}.json"
        if not (pb.exists() and pa.exists()): continue
        sb, sa = summ(pb), summ(pa)
        keys = ("json_valid", "hit_norm") if kind == "bench" else ("valid", "type_match", "click_ok")
        nb, na = (sb.get("n_click"), sa.get("n_click")) if kind == "bench" else (sb["n"], sa["n"])
        for k in keys:
            n1 = sb["n"] if k == "json_valid" else nb; n2 = sa["n"] if k == "json_valid" else na
            print(f"{kind+':'+k:<22}{fmt(sb[k], n1):<32}{fmt(sa[k], n2):<32}")
    print("(95% Wilson intervals; overlapping intervals mean no demonstrated difference)")


def main():
    RES.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="c", required=True)
    s = sub.add_parser("serve"); s.add_argument("--model", required=True); s.add_argument("--mmproj", required=True)
    s.add_argument("--port", type=int, default=8092); s.add_argument("--ctx", type=int, default=8192); s.set_defaults(f=cmd_serve)
    b = sub.add_parser("bench"); b.add_argument("--tag", required=True); b.add_argument("--url", default="http://127.0.0.1:8092/v1")
    b.add_argument("--passes", type=int, default=2); b.set_defaults(f=cmd_bench)
    h = sub.add_parser("heldout"); h.add_argument("--tag", required=True); h.add_argument("--url", default="http://127.0.0.1:8092/v1")
    h.add_argument("--dataset", required=True); h.add_argument("--kind", default="vlm_sft"); h.add_argument("--limit", type=int); h.set_defaults(f=cmd_heldout)
    c = sub.add_parser("compare"); c.add_argument("before"); c.add_argument("after"); c.set_defaults(f=cmd_compare)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
