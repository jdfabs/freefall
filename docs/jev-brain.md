# A Jev-style (System-1 / System-2) brain for freefall

Date: 2026-12-15. Hardware: RTX 5060 Ti 16 GB (about 9-10 GB for the model), 31 GB RAM.
Items marked UNVERIFIED come from search snippets, memory or vendor claims and have not been measured here.

## Summary

| Question | Answer |
|---|---|
| Does a System-1/System-2 split fit freefall? | Yes, for the common case (click the right thing on a screen with a known set of controls). Choosing among extracted candidates removes the two main failure modes of the current design (small-target pixel error, free-form JSON). It does not help planning. |
| Latency | Current local VLM: about 0.67-0.99 s warm, most of it generating about 40 JSON tokens (measured, bench results). A one-token choice over about 1650 prompt tokens should cost the prefill only, about 0.25-0.35 s (estimate from measured TTFT 0.25 s). |
| Accuracy | Choosing among candidates cannot miss a target that is in the candidate list; accuracy then depends on extraction recall, not on pixel regression. Not yet measured. |
| Is there an open Jev-like image model? | No. Jev and Elephant-style decision heads are text-only. The closest open options are small GUI VLMs used as a single-token chooser. |
| Models to benchmark next | 1. Qwen3.5-4B Q6/Q8 as a letter-choice decider (already serving, 100% normalised hits on its 15 clicks). 2. Holo2-4B as the coordinate fallback and as a second chooser. MAI-UI-2B as the speed floor. |
| Escalate to | Existing brain (Claude Haiku via CLI, or the local 9B VLM) when confidence is low, "none fits" wins, or the request needs planning. |

## 1. What "Jev-style" means here

Sources: jev_tools `docs/reference/typesafe-api.md`, `docs/GLOSSARY.md`; jev-rsbot `docs/research/RESULTS-2.md`, `docs/decider-llamacpp.md`, `brain/spikes/system1/README.md`.

- Contract: `POST /v1/systemone` takes `{model, state, questions}`. A question is `choice` (option to description map, up to 255 options), `noul` (yes/no), `score` (2-10 ordered levels) or `box`. The reply for a choice is `{choice, probabilities, confidence}`. The model does not generate text: it reads a distribution in one prefill.
- Convention: every choice carries an explicit "none/other" option (GLOSSARY). There is no written escalation rule in the files; escalation is the caller's job, driven by `confidence` and "none".
- Latency: vendor figures are about 20-70 ms on datacentre GPUs (not measured locally). Locally, the jev-rsbot bake-off on this GPU measured p50 0.06-0.12 s and p95 0.08-0.29 s for 4-9B text decision models (RESULTS-2.md, 2026-11-09, samples of 10-40 questions). The local pass bar was at or above 85% choice accuracy and p95 at or below 3 s.
- Option sets: the local shim uses single-character labels A-Z then a-z, so 52 options, and reads probabilities from the first-token logits (no grammar).
- Calibration matters: few-shot 4B deciders reported 0.94 mean confidence at 75% accuracy (ECE 0.19), so a threshold must be tuned on data, not assumed.

Practical meaning for freefall: input = state (screen description plus candidate list) plus an instruction; output = one option, a probability for it, and a "none fits" escape; the caller escalates when the top probability is below a threshold or "none" wins.

## 2. Fit analysis

Current design: one VLM looks at a screenshot and emits `{say, commands[], done}` with pixel or normalised coordinates.

Measured on the existing benchmark (`~/.local/share/freefall/bench/results_*.json`):

| Config | Warm total median | Warm TTFT | JSON valid | Click hits (normalised) |
|---|---|---|---|---|
| Haiku via CLI | 1.95 s (mean 1.89) | n/a | 100% | 8/8 |
| Qwen3.5-9B Q4, 1200 px | 0.98 s | 0.32 s | 100% | 18/21 |
| Qwen3.5-9B Q4, 600 px | 1.02 s | 0.38 s | 100% | 15/21 |
| Qwen3.5-4B Q6 | 0.67 s | 0.25 s | 75% | 15/15 |
| Qwen3.5-4B Q8 | 0.75 s | 0.24 s | 75% | 15/15 |
| Holo3.1-4B | 0.61 s | 0.25 s | 12.5% (prompt/format mismatch, not a grounding score) | n/a |

Observations: every local model needs the coordinate convention declared as 0-1000 normalised (raw pixel hits are 0/n), time is dominated by decoding about 40 tokens (TTFT is only 0.25-0.4 s), and the misses are small targets.

Where System-1 helps:
- Latency: replace about 40 generated tokens with 1-3. Prefill stays. Expected 0.3-0.4 s, versus 0.7-1.0 s.
- Small targets: the model picks a labelled candidate; the click lands at the centre of the element's box, so pixel precision comes from the extractor, not from the VLM.
- Robustness: an index plus a probability is trivially valid; there is no JSON repair, and the confidence is a usable escalation signal (the VLM currently gives none).

Where it does not help or hurts:
- Planning and multi-step intent ("set up my email"): System-2 still needed.
- Surfaces with no extractable candidates (canvas apps, games, terminals, unflagged Electron): fall back to the coordinate VLM.
- Extraction latency is added to every step (see section 4), and extraction recall becomes the new ceiling.
- Text entry, drags and ink are not choices; the decider picks the target element and an action verb, and arguments (text to type) come from the System-2 plan or a short generation.

Honest uncertainty: no controlled set-of-marks versus raw-coordinate comparison for sub-10B models was found (a Gemini Flash result went from 5.5% to 72.1% on ScreenSpot-v2 with a grid overlay, arXiv 2509.11548, but that is a large model with a different scaffold). Treat the gain as a hypothesis the benchmark must confirm.

## 3. Candidate local image-accepting models

Status of sources: unmarked = fetched model card or abstract; (M) memory; (S) snippet or third-party leaderboard. VRAM is an estimate. None of this was run here.

| Model | Size | VRAM Q4 / Q8 | Output | Serving | Licence | ScreenSpot-v2 / Pro | OSWorld / AndroidWorld |
|---|---|---|---|---|---|---|---|
| Holo2-4B (Qwen3-VL-4B-Thinking base) | 4B | 3.5 / 5.5 GB | coordinates | vLLM; GGUF unconfirmed | Apache-2.0 | 93.2 / 57.2 | OSWorld 37.7 (wording unclear) |
| MAI-UI-2B | 2B | 2 / 3.5 GB | coordinates, optional zoom | HF, community GGUF | Apache-2.0 | n/a / 57.4 (62.8 zoom) | AndroidWorld 49.1 |
| MAI-UI-8B | 8B | 5.5 / 9.5 GB | coordinates | same | Apache-2.0 | n/a / 65.8 (70.9 zoom) | AndroidWorld 70.7 |
| GUI-Owl-1.5 2B/4B/8B | 2-8B | 2.5-6 GB | coordinates, tool calls | HF; GGUF unverified | unverified | per-size not found | headline numbers are the largest model |
| UI-Venus-1.5 2B/8B | 2-8B | 2.5-6 GB | coordinates | HF; GGUF unverified | unverified | per-size not found | headline numbers are the best size |
| Qwen3-VL-4B-Instruct | 4B | 3.5 / 5.5 GB | native 0-1000 coordinates | llama.cpp, vLLM, Ollama | Apache-2.0 | n/a / 59.5 (S) | n/a |
| Qwen3.5 0.8/2/4/9B (current bench) | 0.8-9B | 4B 3.5; 9B 6.5 GB | general VLM; works with normalised coordinates in bench | llama.cpp GGUF plus mmproj (not Ollama), vLLM | Apache-2.0 | no GUI numbers | n/a |
| UI-TARS-1.5-7B | 7B | 5 / 8.5 GB | coordinates | HF, vLLM, community GGUF | Apache-2.0 | about 89-94 (M) / 49.6 | OSWorld 27.5 |
| Fara1.5-4B / Fara-7B | 4B / 7B | 2.5-5 GB | CoT then JSON tool call, web-focused | vLLM; community GGUF | MIT (7B); 1.5 unverified | none found | WebVoyager 73.5 (7B) |
| GUI-Actor-2B | 2B | 2 / 3.5 GB | attention head, no coordinate text | transformers only | MIT | 88.6 / 36.7 | n/a |
| Gemma 4 E2B/E4B | 2-4B | 2-4 GB | card mentions UI understanding and pointing | llama.cpp likely | Gemma terms | none found | n/a |
| AnyS1 (dual-system, Nov 2026) | 4B pointer | about 3.5 GB | pointer plus calibrated confidence, defers to System-2 | release unconfirmed | unknown | none visible | reports 75-91% cost cut |

Sources: https://huggingface.co/Hcompany/Holo2-4B, https://arxiv.org/abs/2512.22047 (MAI-UI), https://arxiv.org/abs/2602.16855 (GUI-Owl-1.5), https://arxiv.org/abs/2602.09082 (UI-Venus-1.5), https://github.com/bytedance/UI-TARS, https://huggingface.co/microsoft/GUI-Actor-2B-Qwen2-VL, https://huggingface.co/microsoft/Fara1.5-4B, https://arxiv.org/abs/2611.23751 (AnyS1), https://www.sota2.com/research/sota/gui-grounding-on-screenspot-pro (third party).

Not checked: InternVL3/3.5, MiniCPM-V 4.x, SmolVLM, Moondream, OpenCUA, Mano, GUI-G1/G2, InfiGUI-G1. Old grounders (ShowUI, OS-Atlas, UGround, Aguvis) are clearly outclassed (ScreenSpot-Pro under 25 versus 55-65) and were skipped.

Notes:
- Nobody ships an open Jev-like image decision head. The practical equivalent is a VLM used as a chooser: ask for exactly one label token, read the top-token log-probabilities from llama.cpp (`logprobs`, `max_tokens=1`), and normalise over the option labels. This mirrors the jev-rsbot letter-logprob shim. Calibration is uncorrected, so tune the threshold on data.
- Under 0.5 s per decision on this GPU is realistic for 2-4B models at Q4-Q8 with the image capped near 1-1.5 MP and one output token (measured TTFT is 0.25 s for 4B at about 1650 prompt tokens). The 9B is borderline (TTFT 0.32-0.39 s).
- Holo2-4B is a Thinking-base fine-tune; check that it can answer without a reasoning preamble, otherwise it will not meet the budget. Holo3.1-4B in the existing bench failed on format, so its grounding quality is unmeasured, not poor.
- Domain gap: ScreenSpot measures web, desktop and mobile; treat scores as ranking only.
- GUI-Actor's attention head is the most "Jev-like" mechanism (no coordinate generation) but needs transformers and has weaker scores; not recommended first.

## 4. Option extraction on Linux/Wayland (Hyprland)

| Source | What it gives | Coverage and caveats | Latency |
|---|---|---|---|
| AT-SPI tree | role, name, state, bounding box, actions | GTK3/4 and Qt (with `QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1`) are good. Chromium/Electron need `--force-renderer-accessibility` (the `UiaProvider` flag was not found in any source). Terminals, canvas apps and games expose little. Toolkits report unlaid-out widgets, so filter to visible/showing and inside the window rectangle. GTK popover and some GTK4 extents are (0,0) (gtk issues 5148, 5149, 6343). | UNVERIFIED; deep walks of large apps may take hundreds of ms, so restrict to the focused window, cap depth and element count. Measure. |
| OCR boxes | text lines with boxes | Covers any app that renders text. Misses icons. | PP-OCRv5 server about 0.6 s/image (vendor, V100/GPU, size unstated); EasyOCR about 0.07 s on GPU for small images; Tesseract about 0.45 s CPU on web screenshots (arXiv 2603.17357, 2308.00801). Screen-size GPU latency unverified; crop to the active window. |
| UI element detector | icon and widget boxes | OmniParser v2 detector is AGPL-3.0 (icon_detect_v3 listed as MIT, unverified); skip its caption model for speed. UI-DETR-1 has open weights. OmniParser misses small icons in one independent study. | OmniParser v2 card: 0.6 s A100 / 0.8 s 4090 including captions (vendor). Detector-only is faster, unmeasured. |

Key technical point: on Wayland, clients do not know their global position, so screen-relative AT-SPI extents are unreliable. Query extents with window-relative coordinates and add the window origin from `hyprctl clients -j` (approach used by the `hypruse` project, https://pypi.org/project/hypruse/; background in https://gitlab.gnome.org/GNOME/mutter/-/issues/2074 and https://gitlab.gnome.org/GNOME/at-spi2-core/-/issues/72). Account for monitor scale when converting to screenshot pixels.

Sources: https://chromium.googlesource.com/chromium/src/+/HEAD/docs/accessibility/overview.md, https://huggingface.co/microsoft/omniparser-v2.0, https://huggingface.co/blog/paulml/ui-detr-1, https://arxiv.org/pdf/2505.12632.

## 5. Recommended design

Pipeline per step:

1. Capture screenshot (existing) and the focused window geometry (`hyprctl activewindow -j`).
2. Extract candidates: AT-SPI for the focused window (primary). If fewer than N useful elements (suggest 5), add OCR boxes. Optional later: icon detector. Merge by IoU, deduplicate, sort top-to-bottom then left-to-right, assign labels A-Z then a-z (cap 52), keep name, role, box.
3. System-1 decider (local VLM, small): input = screenshot (capped about 1.2 MP), the user request, last actions, and the candidate list as text (label, role, name). Output = one label token. Special labels: `-` for "none fits" and `?` for "need planning/ask". Read top-token probabilities for the full option set; confidence = top probability after renormalising over valid labels. A second cheap call (or constrained second token) picks the verb among click / double-click / right-click / type / scroll when needed, using the same Jev option style.
4. Mapping: the chosen label becomes a Skydive command at the box centre (screenshot-pixel space), so System-1 never regresses coordinates.
5. Escalation to the existing brain (Claude Haiku, or the local 9B coordinate VLM) when any of these holds: confidence below threshold (start 0.6, tune), "none fits" or "need planning" chosen, extraction returned too few candidates, the previous System-1 step did not change the screen, or the request contains multi-step markers. The escalated brain receives the candidate list too and may return coordinates or labels.
6. Verification: if the screenshot is unchanged after an action (perceptual hash), escalate on the next step.

Contract between layers (mirrors /v1/systemone choice):

```
request:  {state: {request, history[], window}, options: {"A": "button: Save", ..., "-": "none fits", "?": "needs planning"}}
response: {choice: "A", probabilities: {"A": 0.81, ...}, confidence: 0.81, action: "click"}
```

Config: `--brain jev`, decider model and URL (OpenAI-compatible llama.cpp server), confidence threshold, escalation brain (`claude` or `local`).

Expected gains (hypotheses to confirm):
- Decider latency: 0.3-0.4 s versus 0.7-1.0 s (local VLM) and 1.9 s (Haiku). Extraction adds an unmeasured amount (AT-SPI tens to hundreds of ms; OCR 0.1-0.6 s), so end-to-end gain is uncertain on screens that need OCR.
- Accuracy: small-target misses should largely disappear where the target is in the candidate list; new failures come from missing candidates, which escalation (not accuracy) must catch.
- Robustness: no JSON failures from the decider (the 4B emitted valid JSON only 75% of the time).

Risks: AT-SPI coordinate bugs on Wayland; Electron/Chromium need launch flags; uncalibrated confidence from log-probs; a VLM chooser's accuracy with 30-50 labelled options is unmeasured (the jev-rsbot text deciders reached 73-93% on 40-question sets, so do not assume more).

## 6. Models to benchmark next

1. Qwen3.5-4B (Q6/Q8) as the label chooser: already served, fast, valid output via single-token readout, and its normalised clicks hit 15/15 in the existing bench. Compare against Qwen3.5-9B Q4 for accuracy.
2. Holo2-4B as chooser and as the fallback grounder (strongest published ScreenSpot-v2/Pro among the checked sizes); verify it skips thinking.
3. Optional speed floor: MAI-UI-2B.

Measure per stage (AT-SPI, OCR, decider prefill, decode), decider accuracy on the existing bench items with candidate lists derived from ground-truth boxes (upper bound) and from real extraction (realistic), and calibration (accuracy versus confidence) to set the threshold.

## 7. Implementation (`--brain jev`)

Files: `src/brain/candidates.rs` (extraction and merge), `src/brain/jev.rs` (decider, escalation rules, command mapping, per-session state), the step loop in `src/brain/claude.rs`, options in `src/options.rs`, `scripts/bench-jev.py`.

Per step: capture, extract candidates, one System-1 call, then either run the command or hand the step to the escalation brain.

- Extraction: AT-SPI of the focused window (only with `--mode linux`; a short `python3` + PyGObject `Atspi` script, window-relative extents, window origin and monitor scale from `hyprctl activewindow -j` and `hyprctl monitors -j`, showing/inside-window filter, depth and node caps, 3 s budget). OCR (Tesseract through its command line, behind the `Ocr` trait) is added when AT-SPI yields fewer than 5 elements, and is the only source in sandbox mode. Both degrade to "no candidates" when a tool is missing. Merge drops duplicates by IoU 0.5, caps at 52, orders top-to-bottom then left-to-right, labels A-Z then a-z.
- Decider: one chat request to an OpenAI-compatible llama.cpp server with the screenshot, request, last four actions and the option list; `max_tokens` 1, `logprobs` with 40 alternatives, renormalised over the offered labels. Special labels: `-` none fits, `?` needs planning, `!` request complete. Output `{choice, probabilities, confidence, action}`. The verb is a rule on the request wording (click, double, right); type and scroll need arguments and escalate.
- Mapping: the chosen box centre becomes `computer.click` in screen pixels (clamped to the screen), with `count` 2 or `button` right for the other verbs.
- Escalation when: fewer than 2 candidates, the screen is unchanged after the last System-1 action (frame fingerprint), confidence below the threshold, `-` or `?` chosen, the action needs arguments, or the decider fails. The escalation brain (`claude` or `local`) receives the same screenshot plus the candidate list with boxes.

Flags: `--brain jev`, `--jev-url` (default `http://127.0.0.1:8092/v1`), `--jev-model`, `--jev-threshold` (0.6), `--jev-escalate claude|local`.

Serve a decider, for example:

```sh
flock /tmp/af-gpu.lock llama-server -m ~/models/qwen35-4b/Qwen3.5-4B-Q6_K.gguf \
  --mmproj ~/models/qwen35-4b/mmproj-F16.gguf -ngl 99 -fa on -c 6144 --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' --parallel 1 --port 8092
freefall --brain jev --jev-escalate claude
```

## 8. Benchmark

`scripts/bench-jev.py` runs the decider over the 48 items of `items2.json` (2 passes, temperature 0, 1280x720 JPEG) with two candidate lists. `gt`: the target box is always present plus distractors (every element of the generated web pages; Tesseract boxes elsewhere), an upper bound. `ocr`: Tesseract boxes only, which is what a sandbox or terminal session would get (no AT-SPI exists for static images). Latency is the decider request only (prefill of about 1250 tokens plus one token); OCR time is listed apart. Accuracy: the chosen box centre lies in the target box (the one non-click item expects `!`).

| Decider (llama.cpp) | Candidates | Acc. (48 items) | Acc. when target present | Decision p50 / p95 | Avg candidates |
|---|---|---|---|---|---|
| Qwen3.5-4B Q6_K | gt | 91.7% | 95.7% | 0.45 / 0.65 s | 32 |
| Qwen3.5-4B Q6_K | ocr | 43.8% | 84.0% | 0.43 / 0.58 s | 34 |
| Qwen3.5-9B Q4_K_M | gt | 91.7% | 95.7% | 0.58 / 0.72 s | 32 |
| Qwen3.5-9B Q4_K_M | ocr | 47.9% | 92.0% | 0.59 / 0.71 s | 34 |

OCR recall of the target box is 52%; Tesseract p50 is 0.3-0.5 s on CPU and is added to every `ocr` decision.

Against the earlier direct-coordinate numbers (the 8 items of `items.json`, the only set those runs used):

| Approach | Accuracy on the 8 items | Median per step |
|---|---|---|
| Qwen3.5-9B Q4 direct coordinates (0-1000) | 18/21 clicks (86%) | 0.99 s |
| Qwen3.5-4B Q6 direct coordinates | 15/15 valid replies (75% valid JSON) | 0.67 s |
| Haiku via CLI | 7/7 clicks | 1.95 s |
| System-1 4B Q6, gt candidates | 100% (16/16 decisions) | 0.51 s |
| System-1 9B Q4, gt candidates | 100% (16/16) | 0.64 s |
| System-1 either model, ocr candidates | 50% | 0.51-0.64 s plus OCR |

Calibration (all 96 decisions per cell; confidence is the renormalised top probability):

| Confidence | 4B gt | 9B gt | 4B ocr | 9B ocr |
|---|---|---|---|---|
| 0.0-0.5 | 6, 33% | 0 | 14, 0% | 12, 0% |
| 0.5-0.7 | 2, 0% | 6, 33% | 10, 0% | 10, 20% |
| 0.7-0.9 | 12, 100% | 6, 33% | 16, 25% | 10, 20% |
| 0.9-1.0 | 76, 97% | 84, 100% | 56, 68% | 64, 66% |

(each cell: decisions, accuracy)

Reading:

- With a candidate list that contains the target the decider is both faster than the direct VLM (0.45-0.6 s against 0.67-1.0 s) and more accurate; the misses are small-target pixel errors that no longer occur.
- Threshold: for complete candidate lists, 0.7 gives about 94% coverage at 96-98% accepted accuracy for either model; 0.9 gives 100% accepted accuracy for the 9B (88% coverage). The default of 0.6 is slightly low; 0.7 is suggested.
- Incomplete lists are the weak point. When the target is missing the model still picks a confident wrong label (about two thirds accuracy even above 0.9), so confidence cannot catch missing candidates. Escalation must therefore also rest on extraction coverage; OCR-only extraction, as Tesseract provides it here, is not good enough to trust unattended. AT-SPI recall on real applications was not measured.
- Not benchmarked: AT-SPI extraction latency and recall (no GTK or Qt window was available for read-only querying; Firefox and foot exposed no tree), Holo2-4B (about 1.3 GB of disk was free, too little for another model), and an end-to-end run through the desktop.
