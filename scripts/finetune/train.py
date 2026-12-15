#!/usr/bin/env python3
"""QLoRA SFT for Qwen3.5 VLMs (4B / 9B / 0.8B smoke) on the freefall dataset.

  uv run train.py configs/smoke_0p8b.yaml [--set key=value ...]

Loss is computed on assistant tokens only. 4-bit NF4 base, bf16 LoRA adapters on the
language model, vision tower frozen and unquantised. Writes <out_dir>/adapter, run.json
(config, commit, data hash, seed, metrics) and train_log.jsonl.
"""
import argparse, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

import yaml

import ftlib

LORA_TARGET_REGEX = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)


def load_cfg(path, overrides):
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        k, v = o.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def build_example(processor, row, base, cfg):
    """Tokenise one row. Returns dict of tensors with labels masked to the assistant reply."""
    import torch
    from PIL import Image

    prompt_msgs, answer = ftlib.split_messages(row)
    tmsgs = ftlib.to_template_messages(prompt_msgs, base)
    prompt_text = processor.apply_chat_template(tmsgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    images = []
    for p in ftlib.collect_images(prompt_msgs, base):
        im = Image.open(p).convert("RGB")
        mp = cfg["image_max_pixels"]
        if im.width * im.height > mp:
            s = math.sqrt(mp / (im.width * im.height))
            im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))))
        images.append(im)
    enc = processor(text=[prompt_text], images=images or None, return_tensors="pt")
    ans_ids = processor.tokenizer(answer + ftlib.end_turn_suffix(), add_special_tokens=False, return_tensors="pt")["input_ids"]
    ids = torch.cat([enc["input_ids"], ans_ids], dim=1)[0].tolist()
    if len(ids) > cfg["max_seq_len"]:
        return None
    ex = {"ids": ids, "labels": ftlib.mask_labels(ids, enc["input_ids"].shape[1])}
    for k in ("pixel_values", "image_grid_thw"):
        if k in enc:
            ex[k] = enc[k]
    if "mm_token_type_ids" in enc:  # per-token modality ids (0 text, 1 image); answer tokens are text
        ex["mm_token_type_ids"] = enc["mm_token_type_ids"][0].tolist() + [0] * ans_ids.shape[1]
    return ex


def collate(exs, pad_id, device):
    import torch

    b = ftlib.pad_batch([(e["ids"], e["labels"]) for e in exs], pad_id)
    out = {k: torch.tensor(v, device=device) for k, v in b.items()}
    for k in ("pixel_values", "image_grid_thw"):
        if k in exs[0]:
            out[k] = torch.cat([e[k] for e in exs], 0).to(device)
    if "mm_token_type_ids" in exs[0]:
        n = out["input_ids"].shape[1]
        out["mm_token_type_ids"] = torch.tensor([e["mm_token_type_ids"] + [0] * (n - len(e["mm_token_type_ids"])) for e in exs], device=device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. max_steps=3")
    ap.add_argument("--dry", action="store_true", help="tokenise + print stats only, no model")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    random.seed(cfg["seed"])

    import torch
    from transformers import AutoProcessor

    torch.manual_seed(cfg["seed"])
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    ds = Path(cfg["dataset"])
    train_rows, held_rows = ftlib.load_dataset_dir(ds, cfg["kind"])
    bad = [e for r in train_rows for e in ftlib.validate_row(r)]
    if bad:
        sys.exit(f"invalid training rows: {bad[:3]}")
    print(f"train rows {len(train_rows)} heldout {len(held_rows)}", flush=True)

    processor = AutoProcessor.from_pretrained(cfg["model"])
    train = [e for e in (build_example(processor, r, ds, cfg) for r in train_rows) if e]
    held = [e for e in (build_example(processor, r, ds, cfg) for r in held_rows) if e]
    n_ans = [sum(1 for x in e["labels"] if x != ftlib.IGNORE) for e in train]
    print(f"examples train {len(train)} held {len(held)}; seq len max {max(len(e['ids']) for e in train)}; answer tokens mean {sum(n_ans)/len(n_ans):.1f}", flush=True)
    e0 = train[0]
    print("supervised text:", repr(processor.tokenizer.decode([t for t in e0["labels"] if t != ftlib.IGNORE])), flush=True)
    if a.dry:
        return
    pad_id = processor.tokenizer.pad_token_id or 0

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    dev = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.98, cfg["vram_cap_gb"] * 2**30 / total))
    qc = None
    if cfg.get("quant4", True):
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0})
    print(f"loaded in {time.time()-t0:.1f}s, vram {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=LORA_TARGET_REGEX, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    bs, ga = cfg["batch_size"], cfg["grad_accum"]
    per_epoch = max(1, len(train) // (bs * ga))
    total_steps = cfg.get("max_steps") or per_epoch * cfg.get("epochs", 1)
    warm = cfg.get("warmup_steps", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (warm + 1)) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / max(total_steps, 1)))) if total_steps > 1 else 1.0)

    def run_loss(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch).loss

    def heldout_loss():
        if not held:
            return None
        model.eval(); tot = 0.0
        with torch.no_grad():
            for e in held:
                tot += run_loss(collate([e], pad_id, dev)).item()
        model.train(); return tot / len(held)

    log = open(out / "train_log.jsonl", "w")
    held0 = heldout_loss()
    print(f"heldout loss before: {held0}", flush=True)
    model.train(); order = []; step = 0; losses = []; t_train = time.time()
    while step < total_steps:
        tot = 0.0
        for _ in range(ga):
            if len(order) < bs:
                order = random.sample(range(len(train)), len(train)) + order
            batch = collate([train[order.pop()] for _ in range(bs)], pad_id, dev)
            loss = run_loss(batch) / ga
            loss.backward(); tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        losses.append(tot)
        rec = {"step": step, "loss": tot, "grad_norm": gn, "lr": sched.get_last_lr()[0],
               "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30, "elapsed_s": time.time() - t_train}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
    held1 = heldout_loss()
    print(f"heldout loss after: {held1}", flush=True)
    model.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    meta = {"config": cfg, "commit": git_commit(), "seed": cfg["seed"], "model": cfg["model"],
            "data": {"dir": str(ds), "kind": cfg["kind"], "train_sha": file_sha(ds / f"{cfg['kind']}.train.jsonl") if (ds / f"{cfg['kind']}.train.jsonl").exists() else None,
                     "n_train": len(train), "n_held": len(held)},
            "steps": step, "loss_first": losses[0], "loss_last": losses[-1], "heldout_before": held0, "heldout_after": held1,
            "peak_vram_alloc_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "train_seconds": time.time() - t_train,
            "versions": {"torch": torch.__version__, **{m: __import__(m).__version__ for m in ("transformers", "peft", "bitsandbytes")}}}
    json.dump(meta, open(out / "run.json", "w"), indent=1)
    print("saved adapter to", out / "adapter", flush=True)


if __name__ == "__main__":
    main()
