# Usage data pipeline

Turns recorded usage episodes into fine-tuning datasets for the local models: the VLM behind `--brain local` and the System-1 chooser behind `--brain jev`, plus speech-to-text.

```
freefall --record (local|jev)  ->  ~/.local/share/freefall/episodes/<session>/   (docs/episode-format.md)
scripts/dataset/build.py       ->  ~/.local/share/freefall/datasets/<name>/
```

## Scope and privacy
- Local models only. `--brain claude` is never recorded. A jev step escalated to Claude keeps only the local chooser decision (`escalated_no_label`) and is dropped from every dataset.
- Only three label sources exist: `user`, `local-model`, `jev-chooser`. The builder refuses (skips and lists in `stats.json`) any episode with `brain=claude` or `label_source=claude`. There is no flag to include such data.
- Everything stays on this machine. Episodes and datasets are never committed or uploaded. Steps with privacy `redacted` or `skipped_shot` are dropped. The builder only reads the episodes directory (it refuses an output directory inside it) and hard-links or copies images and audio into the dataset.

## Label trust
Per step, from outcome records:
- `user` (3): the request or step was rated `good`, or the step's commands came from the user (`label_source=user`).
- `verified` (2): the request has a `done` outcome and the step has `screen_changed=true`, with no negative outcome on the request.
- `unverified` (1): none of the above, but no negative evidence.
- Negative: rated `bad`, `reasked`, `cancelled`, `stopped` or `barge_in`. Request-level negatives blame the last step of the request; earlier steps of that request are excluded. Step-level outcomes blame that step.

`--min-trust` (default `verified`) sets the lowest trust used for positives. Negatives are always used, but only for DPO pairs.

## Outputs
- `vlm_sft.jsonl`: Qwen chat rows (`system`, `user` with image and text, `assistant` reply). Coordinates are converted from sent-image pixels to 0-1000, the inverse of `denormalise_command` in `src/brain/local.rs` (`round(n * extent / 1000)`, clamped to extent-1); the system prompt carries the same `coords_note` text. The reply keeps the JSON shape of the original `reply_raw`.
- `chooser_sft.jsonl`: image, request, candidates and the chosen candidate id (jev steps; the id is the chooser's choice, or for user labels the candidate containing the click).
- `chooser_dpo.jsonl`: a negative step (rejected = the id it chose) paired with a later positive step in the same session that answered the same request or the `reasked` rephrasing; chosen is the candidate with the same label on the rejected step's screen.
- `stt.jsonl`: audio plus corrected transcript (outcome `correction` or the audio json `correction`); the original transcript is used only if the audio json has `flagged: true`. Unreviewed utterances are dropped.
- Every row has `meta` (`session_id`, `step`, `label_source`, `outcome`, `trust`, `split`). Per-split copies `<name>.{train,val,test}.jsonl`, `splits.json`, `stats.json`, `DATASET_CARD.md` are written on each build.

Splits are by session (seeded hash, no session in two splits). Dedup drops rows with a near-identical screenshot (dHash distance <= 4), same request and same label. Filters: privacy, validation failure, escalated_no_label, empty commands, missing screenshot, failed execution.

## Commands
```
uv run scripts/dataset/make_fixtures.py OUTDIR        # synthetic episodes
uv run scripts/dataset/build.py --episodes OUTDIR --out ~/.local/share/freefall/datasets/v1 \
    [--min-trust user|verified|unverified] [--val-frac 0.1] [--test-frac 0.1] [--seed 0]
uv run --project scripts/dataset pytest -q scripts/dataset
```
