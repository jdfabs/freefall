#!/usr/bin/env python3
"""Merge a LoRA adapter into the bf16 base model and save a plain HF checkpoint.

  uv run merge.py --base Qwen/Qwen3.5-4B --adapter OUT/adapter --out OUT/merged

Runs on CPU by default (no VRAM needed; 9B needs ~20 GB free RAM). The merged
checkpoint is what llama.cpp convert_hf_to_gguf.py consumes (see export_gguf.sh).
The base is loaded UNquantised: merging into a 4-bit base would bake in quantisation error.
"""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu", help="cpu or cuda (cuda only if VRAM is free)")
a = ap.parse_args()

model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": a.device})
model = PeftModel.from_pretrained(model, a.adapter)
model = model.merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoProcessor.from_pretrained(a.base).save_pretrained(a.out)
print("merged model saved to", a.out)
