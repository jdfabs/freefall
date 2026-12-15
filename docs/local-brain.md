# Local brain

`freefall --brain local` drives the desktop with a vision-language model served
on this machine through an OpenAI-compatible endpoint. It uses the same
observe/act loop as `--brain claude`: each step sends a screenshot and the
conversation to the model, which replies with a JSON object
`{"say", "commands", "done", "plan"?}`. `done` is required by the schema, and a
reply with no commands (or only ink) also finishes the request. Each step sends
only the current screenshot plus a text progress log (request, plan, earlier
actions with results and whether the screen changed); a repeated action or two
unchanged screens triggers a warning, and ignoring it ends the request with
"I'm stuck on that". On Hyprland the system prompt also lists the compact
shortcut set (honouring `--no-hyprland-bindings`). No audio
is involved, and nothing leaves the machine.

## Run

```sh
scripts/local-model-setup.sh install    # build llama.cpp, download the model
scripts/local-model-setup.sh serve      # http://127.0.0.1:8091/v1
freefall --brain local                  # sandbox task
scripts/local-model-setup.sh status
scripts/local-model-setup.sh stop
```

`MODEL=9b-q4 scripts/local-model-setup.sh install serve` selects the larger
9B model (default is `4b-q6`). The script reuses models already present
under `${FREEFALL_MODELS:-~/models}` and needs at least 8 GB free for the 4B
download (12 GB for the 9B). It serves with `-ngl 99 -fa on -c 8192 --jinja`,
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
| `--local-plan-thinking` | off | Let the model think on the first step (about 2.5 s slower) |
| `--no-local-json-schema` | off | Do not send a `json_schema` response format |
| `--claude-max-steps` | see `--help` | Step cap, shared with `--brain claude` |

By default each request carries a strict `json_schema` response format (the
server compiles it to a grammar) listing the real command types; `done` is
optional. If the server answers HTTP 400 the client retries once without it.

Qwen3.5 answers click positions in 0-1000 normalised coordinates even when
told to use pixels, hence the default. Other models may use pixels (use
`--local-coords pixels`); Holo3.1 has not been re-checked for this.

## Benchmark

Second run: 48 screenshots (47 click targets, 1 no-click) from real windows
(Chromium pages, terminal, Neovim, file manager, btop), 2 passes, temperature
0, 1280x720 JPEG, thinking disabled, strict `json_schema` enforced. Requests
are ordered so consecutive requests never share an image, so latency is for
a fresh screenshot every step (only the system prompt is cached). A hit is a
first click inside the target box. Net VRAM is peak minus the desktop baseline.

| Model (engine) | Hits /47 [95% CI] | Fresh latency median / p90 | Net VRAM | Strict JSON | `done` omitted | Coordinates |
|---|---|---|---|---|---|---|
| Qwen3.5-4B Q6_K (llama.cpp) | 35 (74%) [60-85%] | 0.84 / 0.92 s | 5.0 GB | 100% | 40% | norm 0-1000 |
| Qwen3.5-4B Q8_0 (llama.cpp) | 35 (74%) [60-85%] | 0.90 / 0.97 s | 5.9 GB | 100% | 65% | norm 0-1000 |
| Qwen3.5-9B Q4_K_M (llama.cpp) | 35 (74%) [60-85%] | 1.44 / 1.92 s (see below) | 6.7 GB | 98% | 4% | norm 0-1000 |
| Claude Haiku (`claude` CLI) | 46 (98%) [89-100%] | 0.57 / 0.75 s | n/a | 100% | 0% | pixels |

All three Qwen models score the same, and the same targets are missed:
terminal words, editor words and btop controls (small text). Haiku hits
almost all of them. Raw-pixel scoring gave 0 hits for every Qwen model. All
passed the no-click sandbox item. In the first run (7 items, with the first
prompt) the 9B measured 0.99 s warm and the 4B Q6 0.67 s; those used repeated
images and flatter the prefix cache, so use the fresh-image numbers above.

The 4B Q6 is the default: it matches the 9B on accuracy here and is faster
and smaller. The 9B has the most reliable `done` field, which freefall does
not need.

Caveats:

- The sample is small (47 targets); intervals are wide.
- The 9B latency was measured while the GPU was shared with other jobs
  (0.99 s when uncontended in the first run); treat 1.44 s as an upper bound.
- The Haiku time comes from a persistent process and excludes CLI start-up
  (about 1 s extra when the CLI is started per step), so it is roughly
  comparable to the local models rather than clearly faster. It is far more
  accurate on small text.
- Holo3.1-4B was ruled out in the first run: it emits `{"type":"click"}`
  instead of the schema. It was not re-run with schema enforcement.
- Ollama and vLLM were not benchmarked: only about 2 GB of disk was free, and
  the Ollama store shares that filesystem. vLLM's environment and weights do
  not fit either.
- colibri was not benchmarked: it lists only 35B-class MoE and large models
  with VRAM floors of 6-8 GB or more (Qwen4-35B needs 12.7-14 GB), and no
  vision model under 9 GB.

## VRAM budget

The 4B Q6 server holds about 5.0 GB beyond the desktop, the 9B Q4 about 6.7 GB.
On a 16 GB card with a desktop using about 2 GB, either fits alongside light
work but not alongside a 35B-class model; the GPU lock lets jobs queue
instead of colliding. Stop the server when finished to release the memory.

## Sandbox end-to-end

With the 9B server (before schema enforcement was added), `freefall --brain local`
clicked both sandbox buttons at their centres in 3 of 3 runs. Model time per
step was 0.65-1.5 s (about 1.5 s for the first step of a cold run, 0.65-0.8 s
later). After the second click the model spends two further steps confirming
completion before finishing.
