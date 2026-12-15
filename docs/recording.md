# Recording usage episodes

freefall can record how the local models behave on your own desktop, as training data for the local models only. Recording is **off by default**, **local only** (nothing is uploaded) and **never records Claude**: `--record` is refused with `--brain claude`, and a Jev step escalated to Claude keeps only the local chooser's decision (`escalated_no_label`). The schema is in `docs/episode-format.md`.

## Turning it on

```sh
freefall --brain local --record [--record-audio] [--record-privacy redacted|skip] [--record-reask-secs 60]
```

Or in `session.json` (command-line flags win):

```json
{"record": {"enabled": true, "audio": false, "privacy": "redacted", "reask_secs": 60,
            "denylist": ["my-private-app", "taxes"]}}
```

`--record-audio` also keeps each utterance's WAV (when a voice front end supplies one), a transcript JSON and your corrections. `--record` needs `--brain local` (and `--brain jev` once it lands); with any other brain it is refused. A `session.json` that enables recording is ignored for those brains.

## Where it goes

`$FREEFALL_EPISODES_DIR`, else `~/.local/share/freefall/episodes/<session-id>/` with directories 0700 and files 0600: `meta.json`, `steps.jsonl`, `shots/<step>.jpg` and the frame after each action `shots/<step>_next.jpg`. The path is in `.gitignore` (`episodes/`); never commit episode data.

## Outcomes

Appended to `steps.jsonl` as `"kind":"outcome"` lines: `done`, `cancelled`/`stopped`/`barge_in`, `reasked` (a new request within the re-ask window, default 60 s, of an earlier one that was not rated good), `rated` (`/good`, `/bad`), `screen_changed` (the next frame differs from the sent one by more than 0.3% mean grayscale difference) and `correction`.

In `--interactive` mode type `/good` or `/bad` to rate the latest request and, with `--record-audio`, `/correct <text>` to fix its transcript. These lines never reach the model. There is no bar button yet; `recorder::parse_rating` maps a spoken "good"/"wrong" for a voice front end to call.

## Privacy

Before each step the focused window (`hyprctl activewindow -j`, skipped when `hyprctl` is absent) is matched against a denylist: Discord, Signal, Telegram, Slack, mail clients (Thunderbird, Evolution, Geary, Mailspring, KMail), password managers (1Password, Bitwarden, KeePassXC and similar), banking-like titles, and private, incognito or InPrivate browser windows. Add your own case-insensitive substrings under `record.denylist`.

On a match, `--record-privacy redacted` (default) stores the step with `privacy:"redacted"`: no screenshot, request text, window title, reply, commands or candidates. `skip` writes nothing for the request. Matching is best-effort on window class and title only. It cannot see sensitive content inside an unlisted window, so review episodes before using them.

## Managing data

```sh
freefall-data list                # episodes, oldest first
freefall-data review <id>         # requests, steps, outcomes, screenshot directory
freefall-data show <id>           # metadata and every record
freefall-data delete <id>
freefall-data purge --yes         # delete everything
freefall-data path
```

Deletion never follows symlinks out of the episodes directory (`--dir` overrides it).

## Sample episodes

`cargo run --example make_episodes -- <output-dir>` runs the real local-brain loop on the sandbox against a scripted stub server and writes three episodes (success rated good, a miss followed by a rephrase, a miss rated bad). It needs no model, display or credentials.
