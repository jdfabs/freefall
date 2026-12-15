# freefall local-model fine-tuning (QLoRA)

LoRA/QLoRA fine-tuning of the Qwen3.5 vision-language models used by the local brain
(`--brain local`) and the System-1 chooser (`--brain jev`), then merge, GGUF + mmproj export for
llama.cpp, and a before/after eval against the existing bench.

Stack: plain `transformers` + `peft` + `bitsandbytes` (own small training loop in `train.py`).
Unsloth was not used: it patches model classes per architecture and lags new ones such as the
Qwen3.5 hybrid (gated delta-net + attention) VLM; plain HF classes load Qwen3.5 natively.
Nothing here needs root.

## Layout

| file | purpose |
|---|---|
| `train.py CONFIG` | 4-bit NF4 QLoRA SFT, loss on assistant tokens only, grad checkpointing, writes `adapter/`, `run.json`, `train_log.jsonl` |
| `configs/*.yaml` | `smoke_0p8b` (0.8B smoke), `qwen35_4b`, `qwen35_9b`, `qwen35_4b_chooser` |
| `merge.py` | merge adapter into the bf16 base (CPU) -> HF checkpoint |
| `export_gguf.sh` | llama.cpp `convert_hf_to_gguf.py` -> model GGUF + `mmproj` GGUF |
| `eval.py` | `serve` / `bench` / `heldout` / `compare` against a llama-server |
| `ftlib.py` | pure helpers (loading, splits, masking, scoring); unit tested in `tests/` |

## Setup (this machine: root disk is full, so everything lives on /Drives/M2_Data)

```bash
export UV_CACHE_DIR=/Drives/M2_Data/finetune/uvcache
export UV_PROJECT_ENVIRONMENT=/Drives/M2_Data/finetune/venv   # keeps the 6+ GB venv off /home
export HF_HOME=/Drives/M2_Data/finetune/hf                    # base-model downloads
cd scripts/finetune && uv sync && uv run pytest -q
```

Needs the NVIDIA driver (CUDA 13 wheels are pulled by uv; sm_120 / RTX 5060 Ti works). No root-only
installs are required. Optional, for Q4_K_M / Q6_K GGUFs: build `llama-quantize` (cmake, no root).

## Data

Input is the output of `scripts/dataset/build.py` (a dir with `vlm_sft.{train,val,test}.jsonl`,
`chooser_sft.*.jsonl`, `images/`). Rows: `{"messages":[system,user[image,text],assistant],"meta":{}}`,
image paths relative to that dir. Chooser rows (`system,image,request,candidates,chosen`) are converted to
the same shape. The builder's per-session splits are used; the held-out set is `test`, else `val`.
Synthetic data for smoke tests:

```bash
uv run scripts/dataset/make_fixtures.py /Drives/M2_Data/finetune/data/eps
uv run scripts/dataset/build.py --episodes /Drives/M2_Data/finetune/data/eps --out /Drives/M2_Data/finetune/data/ds
```

## Train

```bash
# GPU is shared: take the lock, check nvidia-smi and free -g first
flock /tmp/af-gpu.lock uv run train.py configs/qwen35_4b.yaml --set dataset=/path/to/ds
uv run train.py configs/smoke_0p8b.yaml --dry     # tokenise only, prints the supervised text of row 0
```

`--set key=value` overrides any config key. `vram_cap_gb` is enforced with
`torch.cuda.set_per_process_memory_fraction`. Every run writes `run.json` with config, git commit,
seed, data hash, versions, losses (before/after on the held-out split) and peak VRAM.
Levers if VRAM is tight: lower `image_max_pixels` (visual tokens dominate), `max_seq_len`, LoRA `r`.

## Merge and export

```bash
uv run merge.py --base Qwen/Qwen3.5-4B --adapter OUT/adapter --out OUT/merged   # CPU; 9B needs ~20 GB free RAM
./export_gguf.sh OUT/merged OUT/gguf my-4b q8_0   # -> my-4b-q8_0.gguf + mmproj-my-4b-f16.gguf
```

Needs llama.cpp at `~/.local/share/freefall/llama.cpp` (override with `LLAMA=`); it already has
`convert_hf_to_gguf.py`. Serve with the same flags as the bench (`serve_llama.sh`) or `eval.py serve`.

## Eval (before vs after, same protocol)

```bash
flock /tmp/af-gpu.lock bash -c '
  uv run eval.py serve --model ~/models/qwen35-4b/Qwen3.5-4B-Q8_0.gguf --mmproj ~/models/qwen35-4b/mmproj-F16.gguf  # prints pid
  uv run eval.py bench   --tag base        # bench2.py over items2.json
  uv run eval.py heldout --tag base --dataset DS
  kill PID  # then serve the tuned GGUF and repeat with --tag tuned
'
uv run eval.py compare base tuned          # Wilson 95% intervals
```

Caveat: the dataset replies are a bare JSON command array with coordinates 0-1000, whereas the
bench prompt asks for `{say,commands,done}` in pixels. Train on the format you serve, and judge
`bench` results only if the training data uses the bench prompt format; `heldout` is the matching test.
