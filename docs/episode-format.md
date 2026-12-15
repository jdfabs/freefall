# Episode format (schema version 1)

Local only, local models only (`--brain local`, `--brain jev`). Recording is refused with `--brain claude`: nothing from Claude (replies, commands, reasoning) is ever stored. One directory per session: `~/.local/share/freefall/episodes/<session-id>/` (dir mode 0700, files 0600).
Never uploaded, never committed.

```
<session-id>/
  meta.json          session header (below)
  steps.jsonl        one JSON object per line, one line per decision step
  shots/<step>.jpg   screenshot sent to the model (JPEG), omitted when redacted
  shots/<step>_next.jpg   frame captured after the action (optional)
  audio/<utt>.wav + audio/<utt>.json   only with --record-audio (transcript, correction)
```

## meta.json
`{"schema":1,"session_id":str,"started_unix_ms":int,"freefall_version":str,"brain":"local|jev","model":str|null,"prompt_version":str,"record_audio":bool,"screen":{"w":int,"h":int}}`

## steps.jsonl record
Fields (all present; null when unknown):
- `schema` 1, `session_id`, `step` (int, 0-based within session), `request_id` (int, increments per user request), `t_unix_ms`
- `request`: `{"text":str,"source":"typed|voice","utterance":str|null}` (text null when redacted)
- `brain`, `model`, `prompt_version`
- `screen`: `{"w","h"}` real screen px; `sent`: `{"w","h"}` size of image sent to the model
- `screenshot`: relative path or null; `next_screenshot`: relative path or null
- `window`: `{"app_class":str|null,"title":str|null}` focused window at capture (title null if redacted)
- `privacy`: `"ok" | "redacted" | "skipped_shot"` (denylist outcome; redacted = no text/screenshot stored)
- `candidates`: null or list of `{"id":str,"label":str,"role":str|null,"bbox":[x,y,w,h] (sent-image px),"source":"atspi|ocr"}`
- `reply_raw`: str; `commands`: list of parsed command objects in sent-image pixel coordinates exactly as the model emitted them after parse (before scaling to screen)
- `validation`: `{"ok":bool,"rejections":[str]}`
- `chooser`: null or `{"chosen":str|null,"probs":{id:float},"confidence":float,"none_fits":bool}`
- `escalation`: null or `{"reason":str,"to_brain":"claude|local"}`
- `executed`: list of `{"command":object,"ok":bool,"error":str|null}` (screen-pixel commands)
- `timings_ms`: `{"capture","prompt","model","execute","total"}` (ints, nullable)
- `label_source`: `"local-model" | "jev-chooser" | "user" | "none"` – who produced `commands`; `none` for escalated-to-Claude steps
- `escalated_no_label`: bool; true when a jev step escalated to Claude. Such a step stores ONLY the local chooser decision (candidates, chooser, escalation reason); `reply_raw` null, `commands` [] and `executed` [] are never filled from Claude output. Escalation to the local VLM is recorded as a normal local-model step.
- `outcome`: filled at end of request by an `outcome` line (below), not inline

## outcome records (same file, `"kind":"outcome"`)
Step records have `"kind":"step"`. Outcome records are appended when known:
`{"kind":"outcome","schema":1,"session_id","request_id","t_unix_ms","type":"done|cancelled|stopped|barge_in|reasked|rated|screen_changed","value":str|float|bool|null,"step":int|null,"detail":str|null}`
- `done`: request finished with the model signalling done (value true)
- `cancelled`/`stopped`/`barge_in`: user interrupted (Esc, stop button, speech over TTS)
- `reasked`: the next request within N s (default 60) rephrases/repeats; `request_id` is the earlier one, `detail` = new request text, value = seconds elapsed
- `rated`: explicit `good` or `bad` (value), from `/good` `/bad`, bar button or voice; applies to `request_id` (step null) or a specific step
- `screen_changed`: value bool, for `step`, whether next frame differs from the sent frame (mean abs diff over downscaled grayscale above threshold)
- `correction`: (type) user-corrected transcript for an utterance: `detail` = corrected text, `step` null, `value` = utterance id
