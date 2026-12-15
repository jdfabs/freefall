# Local brain

`freefall --brain local` drives the desktop with a vision-language model served
on this machine through an OpenAI-compatible endpoint. It uses the same
observe/act loop as `--brain claude`: each step sends a screenshot and the
conversation to the model, which replies with a JSON object
`{"say", "commands", "done"}`. A missing `done` is treated as false. No audio
is involved, and nothing leaves the machine.

## Run

```sh
scripts/local-model-setup.sh install    # build llama.cpp, download the model
scripts/local-model-setup.sh serve      # http://127.0.0.1:8091/v1
freefall --brain local                  # sandbox task
scripts/local-model-setup.sh status
scripts/local-model-setup.sh stop
```

`MODEL=4b-q6 scripts/local-model-setup.sh install serve` selects the smaller,
faster variant (default is `9b-q4`). The script reuses models already present
under `${FREEFALL_MODELS:-~/models}` and needs at least 12 GB free for the 9B
download (8 GB for 4B). It serves with `-ngl 99 -fa on -c 8192 --jinja`,
thinking disabled, `--cache-reuse 256` and `--parallel 1`, under
`flock /tmp/af-gpu.lock`. Other variables: `FREEFALL_LLAMA_DIR`, `CUDA_HOME`
(default `/opt/cuda`), `CUDA_ARCH`, `PORT`, `CTX`.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--local-url` | `http://127.0.0.1:8091/v1` | Base URL of the server |
| `--local-model` | `local` | Model name sent in requests |
| `--local-coords` | `norm1000` | `norm1000` (0-1000 scaled to the screen) or `pixels` |
| `--local-max-tokens` | 400 | Reply token cap |
| `--claude-max-steps` | see `--help` | Step cap, shared with `--brain claude` |

Qwen3.5 answers click positions in 0-1000 normalised coordinates even when
told to use pixels, hence the default. Replies with out-of-range coordinates
are rejected by the normal command validation.

## Benchmark

8 screenshot items x 3 repeats, temperature 0, the exact freefall system
prompt, 1280x720 JPEG, thinking disabled. "Warm" is repeats 2-3. Net VRAM is
peak GPU memory minus the 2.08 GB desktop baseline. Strict JSON needs `say`,
`commands` and `done`; lenient needs `say` and `commands` (what freefall
requires). A hit is a first click inside the target box.

| Model (engine) | Net VRAM | Warm TTFT | Warm s/step, median (range) | tok/s | JSON strict / lenient | Click hits | Coordinates | Sandbox |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B Q4_K_M (llama.cpp) | 6.7 GB | 0.33 s | 0.99 (0.58-1.22) | 67 | 100% / 100% | 18/21 | norm 0-1000 | 3/3 |
| Qwen3.5-4B Q6_K (llama.cpp) | 4.9 GB | 0.25 s | 0.67 (0.34-0.94) | 92 | 75% / 100% | 15/15 | norm 0-1000 | 3/3 |
| Qwen3.5-4B Q8_0 (llama.cpp) | 5.8 GB | 0.24 s | 0.75 (0.41-1.04) | 76 | 75% / 100% | 15/15 | norm 0-1000 | 3/3 |
| Holo3.1-4B Q6_K (llama.cpp) | 4.9 GB | 0.25 s | 0.61 (0.31-0.81) | 93 | 12% / 100% | not scored | n/a | 3/3 |
| Claude Haiku (`claude` CLI) | n/a | n/a | 1.95 (1.0-3.8) | n/a | 8/8 | 7/7 | pixels | n/a |

Raw-pixel scoring gave 0 hits for every Qwen variant. The 4B models omit
`done` in about a quarter of replies, which freefall accepts. The 9B was
chosen as the default for accuracy; the 4B Q6 is the speed option. Cold first
requests take 1.0-1.5 s. Average prompt is about 1650 tokens (system ~700,
image ~900); larger image-token budgets gave no gain.

Caveats:

- The sample is small (8 items x 3 repeats); treat hit rates as indicative.
- The Haiku figure includes about 1 s of `claude` CLI start-up and counts only
  8 items; it is not a like-for-like model latency.
- Ollama and vLLM were not benchmarked: only about 2 GB of disk was free, and
  the Ollama store shares that filesystem. vLLM's environment and weights do
  not fit either.
- colibri was not benchmarked: it lists only 35B-class MoE and large models
  with VRAM floors of 6-8 GB or more (Qwen4-35B needs 12.7-14 GB), and no
  vision model under 9 GB.
- Holo3.1-4B was ruled out: it emits `{"type":"click"}` instead of the schema.

## VRAM budget

The 9B Q4 server holds about 6.7 GB beyond the desktop, the 4B Q6 about 4.9 GB.
On a 16 GB card with a desktop using about 2 GB, either fits alongside light
work but not alongside a 35B-class model; the GPU lock lets jobs queue
instead of colliding. Stop the server when finished to release the memory.

## Sandbox end-to-end

With the 9B server, `freefall --brain local` clicked both sandbox buttons at
their centres in 3 of 3 runs. Model time per step was 0.65-1.5 s (first step
of a cold run about 1.5 s, later steps 0.65-0.8 s). After the second click the
model spends two further steps confirming completion before finishing.
