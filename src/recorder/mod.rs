//! Opt-in usage recorder for local models. See docs/recording.md and docs/episode-format.md.
//!
//! Nothing here runs unless `--record` (or `record.enabled` in session.json) is set together
//! with `--brain local`. A disabled [`Recorder`] holds no state and every method returns at
//! once. Content produced by Claude is never stored: a step escalated to Claude keeps only the
//! local chooser's decision ([`StepInput::escalated_to_claude`]).
mod config;
mod outcome;
mod privacy;
pub mod store;

use std::{
    collections::HashSet,
    fs::File,
    io::Write,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub use config::{DEFAULT_REASK_SECS, PrivacyMode, RecordConfig, RecordSettings};
pub use outcome::{CHANGE_THRESHOLD, Reask, ReaskTracker, parse_rating};
pub use privacy::{Denylist, WindowInfo, hyprland_window, parse_hyprctl};

use crate::options::{Brain, Options};

pub const SCHEMA: u32 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Size {
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Typed,
    Voice,
}

impl Source {
    fn as_str(self) -> &'static str {
        match self {
            Self::Typed => "typed",
            Self::Voice => "voice",
        }
    }
}

/// How a request ended without the model signalling done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Done,
    Cancelled,
    Stopped,
    BargeIn,
}

impl Finish {
    fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Stopped => "stopped",
            Self::BargeIn => "barge_in",
        }
    }
}

/// Who produced the commands of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LabelSource {
    #[default]
    #[serde(rename = "local-model")]
    LocalModel,
    #[serde(rename = "jev-chooser")]
    JevChooser,
    #[serde(rename = "user")]
    User,
    #[serde(rename = "none")]
    None,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    pub label: String,
    pub role: Option<String>,
    pub bbox: [f64; 4],
    pub source: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Chooser {
    pub chosen: Option<String>,
    pub probs: std::collections::BTreeMap<String, f64>,
    pub confidence: f64,
    pub none_fits: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Escalation {
    pub reason: String,
    pub to_brain: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Validation {
    pub ok: bool,
    pub rejections: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Executed {
    pub command: Value,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timings {
    pub capture: Option<u64>,
    pub prompt: Option<u64>,
    pub model: Option<u64>,
    pub execute: Option<u64>,
    pub total: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestInfo {
    pub text: Option<String>,
    pub source: String,
    pub utterance: Option<String>,
}

/// One line of steps.jsonl with `"kind":"step"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    pub kind: String,
    pub schema: u32,
    pub session_id: String,
    pub step: u32,
    pub request_id: u64,
    pub t_unix_ms: u64,
    pub request: RequestInfo,
    pub brain: String,
    pub model: Option<String>,
    pub prompt_version: String,
    pub screen: Size,
    pub sent: Size,
    pub screenshot: Option<String>,
    pub next_screenshot: Option<String>,
    pub window: WindowInfo,
    pub privacy: String,
    pub candidates: Option<Vec<Candidate>>,
    pub reply_raw: Option<String>,
    pub commands: Vec<Value>,
    pub validation: Validation,
    pub chooser: Option<Chooser>,
    pub escalation: Option<Escalation>,
    pub executed: Vec<Executed>,
    pub timings_ms: Timings,
    pub label_source: LabelSource,
    pub escalated_no_label: bool,
}

/// What the decision loop reports for one step. Jev fills `candidates`, `chooser` and
/// `escalation`; plain local steps leave them empty.
#[derive(Clone, Debug, Default)]
pub struct StepInput {
    pub reply_raw: Option<String>,
    /// Parsed commands in sent-image pixels, before scaling to the screen.
    pub commands: Vec<Value>,
    pub validation: Validation,
    pub executed: Vec<Executed>,
    pub timings: Timings,
    pub candidates: Option<Vec<Candidate>>,
    pub chooser: Option<Chooser>,
    pub escalation: Option<Escalation>,
    pub label_source: LabelSource,
    pub escalated_no_label: bool,
}

impl StepInput {
    /// A step the System-1 chooser handed to Claude. Only the chooser's decision survives:
    /// nothing Claude replied, ran or reasoned is accepted by the recorder.
    pub fn escalated_to_claude(
        candidates: Option<Vec<Candidate>>,
        chooser: Option<Chooser>,
        reason: &str,
    ) -> Self {
        Self {
            candidates,
            chooser,
            escalation: Some(Escalation {
                reason: reason.to_owned(),
                to_brain: "claude".to_owned(),
            }),
            label_source: LabelSource::None,
            escalated_no_label: true,
            ..Self::default()
        }
    }

    fn sanitise(&mut self) {
        let to_claude = self
            .escalation
            .as_ref()
            .is_some_and(|e| e.to_brain == "claude");
        if self.escalated_no_label || to_claude {
            self.escalated_no_label = true;
            self.label_source = LabelSource::None;
            self.reply_raw = None;
            self.commands.clear();
            self.executed.clear();
            self.validation = Validation::default();
        }
    }
}

/// Facts about the session fixed when recording starts.
#[derive(Clone, Debug)]
pub struct OpenInfo {
    pub prompt_version: String,
    pub screen: Size,
    pub sent: Size,
    /// The sandbox renders its own screen: the host's focused window is not what was captured.
    pub sandbox: bool,
}

struct Current {
    id: u64,
    text: String,
    source: Source,
    wav: Option<Vec<u8>>,
    utterance: Option<String>,
    skipped: bool,
    last_step: Option<u32>,
    first_step_done: bool,
}

struct Pending {
    record: StepRecord,
    thumb: Option<Vec<u8>>,
}

struct Active {
    dir: PathBuf,
    meta_session: String,
    brain: String,
    model: Option<String>,
    info: OpenInfo,
    privacy: PrivacyMode,
    deny: Denylist,
    audio: bool,
    steps: File,
    tracker: ReaskTracker,
    next_step: u32,
    next_request: u64,
    cur: Option<Current>,
    pending: Option<Pending>,
    pending_reask: Option<Reask>,
    skipped_requests: HashSet<u64>,
    next_utterance: u32,
}

/// Handle used by the decision loop. Cheap to hold when recording is off.
#[derive(Default)]
pub struct Recorder {
    active: Option<Box<Active>>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn to_jpeg(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return Ok(bytes.to_vec());
    }
    let rgb = image::load_from_memory(bytes)?.to_rgb8();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80).encode_image(&rgb)?;
    Ok(out)
}

impl Recorder {
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Opens a recorder per the options. Returns a disabled one when recording is off and an
    /// error when it was requested for a brain that must not be recorded.
    pub fn open(opts: &Options, info: OpenInfo) -> Result<Self> {
        let settings = opts.record_settings();
        if !settings.enabled {
            ensure!(
                !(opts.record || opts.record_audio) || opts.brain == Brain::Local,
                "Recording is refused with this brain: only --brain local is recorded"
            );
            return Ok(Self::disabled());
        }
        let model = (opts.brain == Brain::Local).then(|| opts.local_model.clone());
        Self::open_in(&store::episodes_dir(), &settings, "local", model, info)
    }

    /// Opens a recorder under `root` regardless of any options (used by the fixture generator).
    pub fn open_in(
        root: &std::path::Path,
        settings: &RecordSettings,
        brain: &str,
        model: Option<String>,
        info: OpenInfo,
    ) -> Result<Self> {
        ensure!(
            brain == "local" || brain == "jev",
            "Only local models are recorded, not {brain}"
        );
        store::create_private_dir(root)?;
        let started = now_ms();
        let id = format!(
            "{started}-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let dir = root.join(&id);
        store::create_private_dir(&dir)?;
        store::create_private_dir(&dir.join("shots"))?;
        if settings.audio {
            store::create_private_dir(&dir.join("audio"))?;
        }
        let meta = json!({
            "schema": SCHEMA,
            "session_id": id,
            "started_unix_ms": started,
            "freefall_version": env!("CARGO_PKG_VERSION"),
            "brain": brain,
            "model": model,
            "prompt_version": info.prompt_version,
            "record_audio": settings.audio,
            "screen": {"w": info.screen.w, "h": info.screen.h},
        });
        store::write_private(&dir.join("meta.json"), &serde_json::to_vec_pretty(&meta)?)?;
        let steps = store::open_private(&dir.join("steps.jsonl"), true)?;
        Ok(Self {
            active: Some(Box::new(Active {
                dir,
                meta_session: id,
                brain: brain.to_owned(),
                model,
                info,
                privacy: settings.privacy,
                deny: Denylist::new(&settings.extra_deny),
                audio: settings.audio,
                steps,
                tracker: ReaskTracker::new(settings.reask_secs),
                next_step: 0,
                next_request: 0,
                cur: None,
                pending: None,
                pending_reask: None,
                skipped_requests: HashSet::new(),
                next_utterance: 0,
            })),
        })
    }

    pub fn enabled(&self) -> bool {
        self.active.is_some()
    }

    pub fn session_id(&self) -> Option<&str> {
        self.active.as_ref().map(|a| a.meta_session.as_str())
    }

    pub fn dir(&self) -> Option<&std::path::Path> {
        self.active.as_ref().map(|a| a.dir.as_path())
    }

    /// The focused window. Does nothing (and spawns nothing) when recording is off.
    pub async fn window(&self) -> WindowInfo {
        let Some(active) = &self.active else {
            return WindowInfo::default();
        };
        if active.info.sandbox {
            return WindowInfo {
                app_class: Some("freefall-sandbox".into()),
                title: Some("sandbox".into()),
            };
        }
        hyprland_window().await.unwrap_or_default()
    }

    /// Starts a request; flags the previous one as re-asked when this one follows it closely.
    pub fn begin_request(&mut self, text: &str, source: Source) {
        self.begin_request_at(text, source, now_ms());
    }

    pub fn begin_request_at(&mut self, text: &str, source: Source, now_ms: u64) {
        let Some(a) = self.active.as_deref_mut() else {
            return;
        };
        a.flush();
        let id = a.next_request;
        a.next_request += 1;
        a.pending_reask = a.tracker.new_request(id, now_ms);
        a.cur = Some(Current {
            id,
            text: text.to_owned(),
            source,
            wav: None,
            utterance: None,
            skipped: false,
            last_step: None,
            first_step_done: false,
        });
    }

    /// Attaches the raw utterance audio to the current request (kept only with `--record-audio`).
    pub fn attach_audio(&mut self, wav: &[u8]) {
        if let Some(a) = self.active.as_deref_mut().filter(|a| a.audio)
            && let Some(cur) = a.cur.as_mut()
        {
            cur.wav = Some(wav.to_vec());
        }
    }

    /// Records one decision step. `frame` is the screenshot the model was shown. Returns the
    /// step index, or `None` when nothing was stored (disabled, skipped by privacy, or error).
    pub fn record_step(
        &mut self,
        frame: &[u8],
        window: &WindowInfo,
        input: StepInput,
    ) -> Option<u32> {
        let a = self.active.as_deref_mut()?;
        a.flush();
        let denied = a.deny.matches(window);
        let cur = a.cur.as_mut()?;
        if denied && a.privacy == PrivacyMode::Skip {
            cur.skipped = true;
            a.skipped_requests.insert(cur.id);
            a.pending_reask = None;
            return None;
        }
        if cur.skipped {
            return None;
        }
        let mut input = input;
        input.sanitise();
        let step = a.next_step;
        a.next_step += 1;
        let redacted = denied;
        let mut shot = None;
        let mut thumb = None;
        if !redacted && let Ok(jpeg) = to_jpeg(frame) {
            let rel = format!("shots/{step}.jpg");
            if store::write_private(&a.dir.join(&rel), &jpeg).is_ok() {
                shot = Some(rel);
                thumb = outcome::thumb(&jpeg).ok();
            }
        }
        // Utterance files are written with the first stored step of a request, never for
        // redacted or skipped ones.
        if !redacted && !cur.first_step_done && a.audio && cur.utterance.is_none() {
            let utt = format!("u{}", a.next_utterance);
            a.next_utterance += 1;
            let wav = cur.wav.take();
            let wav_rel = wav.as_ref().map(|_| format!("audio/{utt}.wav"));
            if let (Some(bytes), Some(rel)) = (&wav, &wav_rel) {
                let _ = store::write_private(&a.dir.join(rel), bytes);
            }
            let meta = json!({"utterance": utt, "request_id": cur.id, "source": cur.source.as_str(),
                "transcript": cur.text, "correction": null, "wav": wav_rel});
            let _ = store::write_private(
                &a.dir.join(format!("audio/{utt}.json")),
                &serde_json::to_vec_pretty(&meta).unwrap_or_default(),
            );
            cur.utterance = Some(utt);
        }
        let record = StepRecord {
            kind: "step".into(),
            schema: SCHEMA,
            session_id: a.meta_session.clone(),
            step,
            request_id: cur.id,
            t_unix_ms: now_ms(),
            request: RequestInfo {
                text: (!redacted).then(|| cur.text.clone()),
                source: cur.source.as_str().into(),
                utterance: cur.utterance.clone(),
            },
            brain: a.brain.clone(),
            model: a.model.clone(),
            prompt_version: a.info.prompt_version.clone(),
            screen: a.info.screen,
            sent: a.info.sent,
            screenshot: shot,
            next_screenshot: None,
            window: WindowInfo {
                app_class: window.app_class.clone(),
                title: if redacted { None } else { window.title.clone() },
            },
            privacy: if redacted { "redacted" } else { "ok" }.into(),
            candidates: if redacted { None } else { input.candidates },
            reply_raw: if redacted { None } else { input.reply_raw },
            commands: if redacted { Vec::new() } else { input.commands },
            validation: input.validation,
            chooser: if redacted { None } else { input.chooser },
            escalation: input.escalation,
            executed: if redacted { Vec::new() } else { input.executed },
            timings_ms: input.timings,
            label_source: input.label_source,
            escalated_no_label: input.escalated_no_label,
        };
        cur.last_step = Some(step);
        let first = !cur.first_step_done;
        cur.first_step_done = true;
        if first && let Some(reask) = a.pending_reask.take() {
            let detail = record.request.text.clone();
            a.outcome(reask.earlier, "reasked", json!(reask.secs), None, detail);
        }
        a.pending = Some(Pending { record, thumb });
        Some(step)
    }

    /// Stores the frame captured after the last step's action and labels `screen_changed`.
    pub fn attach_next_frame(&mut self, frame: &[u8]) {
        let Some(a) = self.active.as_deref_mut() else {
            return;
        };
        let Some(mut pending) = a.pending.take() else {
            return;
        };
        let mut changed = None;
        if pending.record.screenshot.is_some()
            && let Ok(jpeg) = to_jpeg(frame)
        {
            let rel = format!("shots/{}_next.jpg", pending.record.step);
            if store::write_private(&a.dir.join(&rel), &jpeg).is_ok() {
                pending.record.next_screenshot = Some(rel);
                if let (Some(before), Ok(after)) = (&pending.thumb, outcome::thumb(&jpeg)) {
                    changed = Some(outcome::thumb_diff(before, &after));
                }
            }
        }
        let (request_id, step) = (pending.record.request_id, pending.record.step);
        a.write_line(&pending.record);
        if let Some(diff) = changed {
            a.outcome(
                request_id,
                "screen_changed",
                json!(diff > CHANGE_THRESHOLD),
                Some(step),
                Some(format!("diff={diff:.4}")),
            );
        }
    }

    /// Ends the current request with an outcome and flushes the pending step.
    pub fn finish_request(&mut self, finish: Finish) {
        let Some(a) = self.active.as_deref_mut() else {
            return;
        };
        a.flush();
        if let Some(cur) = a.cur.as_ref().filter(|c| !c.skipped) {
            let (id, step) = (cur.id, cur.last_step);
            let value = if finish == Finish::Done {
                json!(true)
            } else {
                Value::Null
            };
            a.outcome(id, finish.as_str(), value, step, None);
        }
    }

    /// Explicit rating of the latest request. Returns false when there is nothing to rate.
    pub fn rate(&mut self, good: bool) -> bool {
        let Some(a) = self.active.as_deref_mut() else {
            return false;
        };
        a.flush();
        let Some(cur) = a.cur.as_ref().filter(|c| !c.skipped) else {
            return false;
        };
        let id = cur.id;
        a.tracker.rate(id, good);
        a.outcome(
            id,
            "rated",
            json!(if good { "good" } else { "bad" }),
            None,
            None,
        );
        true
    }

    /// Records the user's corrected transcript for the latest utterance (`--record-audio`).
    pub fn correct(&mut self, text: &str) -> bool {
        let Some(a) = self.active.as_deref_mut().filter(|a| a.audio) else {
            return false;
        };
        a.flush();
        let Some(cur) = a.cur.as_ref() else {
            return false;
        };
        let (Some(utt), id) = (cur.utterance.clone(), cur.id) else {
            return false;
        };
        let path = a.dir.join(format!("audio/{utt}.json"));
        let Some(mut meta) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        else {
            return false;
        };
        meta["correction"] = json!(text);
        let _ = store::write_private(&path, &serde_json::to_vec_pretty(&meta).unwrap_or_default());
        a.outcome(id, "correction", json!(utt), None, Some(text.to_owned()));
        true
    }

    /// Handles `/good`, `/bad` and `/correct <text>`. Returns the message to show, or `None`
    /// when the line is not a recording command.
    pub fn command(&mut self, line: &str) -> Option<String> {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let known = matches!(word, "/good" | "/bad" | "/correct");
        if !known {
            return None;
        }
        if !self.enabled() {
            return Some("Recording is off (use --record with --brain local)".into());
        }
        Some(match word {
            "/good" | "/bad" if self.rate(word == "/good") => format!("Rated {}", &word[1..]),
            "/good" | "/bad" => "Nothing to rate yet".into(),
            _ if rest.trim().is_empty() => "Usage: /correct <corrected request text>".into(),
            _ if self.correct(rest.trim()) => "Correction saved".into(),
            _ => "Corrections need --record-audio and a recorded request".into(),
        })
    }
}

impl Active {
    fn write_line<T: Serialize>(&mut self, value: &T) {
        if let Ok(mut line) = serde_json::to_vec(value) {
            line.push(b'\n');
            let _ = self.steps.write_all(&line);
        }
    }

    fn flush(&mut self) {
        if let Some(p) = self.pending.take() {
            self.write_line(&p.record);
        }
    }

    fn outcome(
        &mut self,
        request_id: u64,
        kind: &str,
        value: Value,
        step: Option<u32>,
        detail: Option<String>,
    ) {
        if self.skipped_requests.contains(&request_id) {
            return;
        }
        let line = json!({"kind":"outcome","schema":SCHEMA,"session_id":self.meta_session,
            "request_id":request_id,"t_unix_ms":now_ms(),"type":kind,"value":value,
            "step":step,"detail":detail});
        self.write_line(&line);
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if let Some(a) = self.active.as_deref_mut() {
            a.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::path::Path;

    fn jpeg(shade: u8, split: bool) -> Vec<u8> {
        let img = image::RgbImage::from_fn(128, 72, |x, _| {
            image::Rgb(if split && x > 64 {
                [255, 255, 255]
            } else {
                [shade; 3]
            })
        });
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
            .encode_image(&img)
            .unwrap();
        out
    }

    fn info() -> OpenInfo {
        OpenInfo {
            prompt_version: "p-test".into(),
            screen: Size { w: 1280, h: 720 },
            sent: Size { w: 1280, h: 720 },
            sandbox: true,
        }
    }

    fn open(root: &Path, settings: RecordSettings) -> Recorder {
        Recorder::open_in(root, &settings, "local", Some("m".into()), info()).unwrap()
    }

    fn enabled() -> RecordSettings {
        RecordSettings {
            enabled: true,
            ..RecordSettings::default()
        }
    }

    fn win(class: &str, title: &str) -> WindowInfo {
        WindowInfo {
            app_class: Some(class.into()),
            title: Some(title.into()),
        }
    }

    fn step_input() -> StepInput {
        StepInput {
            reply_raw: Some("{\"say\":\"ok\"}".into()),
            commands: vec![json!({"type":"computer.click","x":1,"y":2})],
            validation: Validation {
                ok: true,
                rejections: vec![],
            },
            executed: vec![Executed {
                command: json!({"type":"computer.click","x":1,"y":2}),
                ok: true,
                error: None,
            }],
            ..StepInput::default()
        }
    }

    fn lines(rec: &Recorder) -> Vec<Value> {
        store::read_jsonl(&rec.dir().unwrap().join("steps.jsonl"))
    }

    fn outcomes(rec: &Recorder) -> Vec<(String, Value, Option<u64>)> {
        lines(rec)
            .into_iter()
            .filter(|l| l["kind"] == "outcome")
            .map(|l| {
                (
                    l["type"].as_str().unwrap().to_owned(),
                    l["value"].clone(),
                    l["request_id"].as_u64(),
                )
            })
            .collect()
    }

    #[test]
    fn step_record_round_trips_with_all_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        rec.begin_request("open the menu", Source::Typed);
        let input = StepInput {
            candidates: Some(vec![Candidate {
                id: "A".into(),
                label: "File".into(),
                role: Some("menu".into()),
                bbox: [1.0, 2.0, 3.0, 4.0],
                source: "atspi".into(),
            }]),
            chooser: Some(Chooser {
                chosen: Some("A".into()),
                probs: [("A".to_owned(), 0.9)].into(),
                confidence: 0.9,
                none_fits: false,
            }),
            label_source: LabelSource::JevChooser,
            ..step_input()
        };
        rec.record_step(&jpeg(10, false), &win("kitty", "zsh"), input)
            .unwrap();
        rec.finish_request(Finish::Done);
        let line = &lines(&rec)[0];
        for key in [
            "kind",
            "schema",
            "session_id",
            "step",
            "request_id",
            "t_unix_ms",
            "request",
            "brain",
            "model",
            "prompt_version",
            "screen",
            "sent",
            "screenshot",
            "next_screenshot",
            "window",
            "privacy",
            "candidates",
            "reply_raw",
            "commands",
            "validation",
            "chooser",
            "escalation",
            "executed",
            "timings_ms",
            "label_source",
            "escalated_no_label",
        ] {
            assert!(line.get(key).is_some(), "missing {key}");
        }
        let record: StepRecord = serde_json::from_value(line.clone()).unwrap();
        assert_eq!(serde_json::to_value(&record).unwrap(), *line);
        assert_eq!(record.label_source, LabelSource::JevChooser);
        assert_eq!(record.request.text.as_deref(), Some("open the menu"));
        assert_eq!(record.screenshot.as_deref(), Some("shots/0.jpg"));
        assert_eq!(line["label_source"], "jev-chooser");
    }

    #[cfg(unix)]
    #[test]
    fn directories_are_0700_and_files_0600() {
        use std::os::unix::fs::MetadataExt;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("eps");
        let mut rec = open(
            &root,
            RecordSettings {
                audio: true,
                ..enabled()
            },
        );
        rec.begin_request("hi", Source::Typed);
        rec.attach_audio(b"RIFFxxxx");
        rec.record_step(&jpeg(10, false), &win("k", "t"), step_input())
            .unwrap();
        rec.attach_next_frame(&jpeg(10, true));
        rec.finish_request(Finish::Done);
        let session = rec.dir().unwrap().to_owned();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().mode() & 0o777;
        for dir in [
            root.as_path(),
            &session,
            &session.join("shots"),
            &session.join("audio"),
        ] {
            assert_eq!(mode(dir), 0o700, "{}", dir.display());
        }
        for file in [
            "meta.json",
            "steps.jsonl",
            "shots/0.jpg",
            "shots/0_next.jpg",
            "audio/u0.wav",
            "audio/u0.json",
        ] {
            assert_eq!(mode(&session.join(file)), 0o600, "{file}");
        }
        assert_eq!(
            std::fs::read(session.join("audio/u0.wav")).unwrap(),
            b"RIFFxxxx"
        );
    }

    #[test]
    fn outcomes_done_reask_rating_and_screen_change() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        rec.begin_request_at("open settings", Source::Typed, 1_000);
        rec.record_step(&jpeg(10, false), &win("k", "t"), step_input())
            .unwrap();
        rec.attach_next_frame(&jpeg(10, true));
        rec.finish_request(Finish::Done);
        // Rephrased 30 s later, not rated good: the first request was re-asked.
        rec.begin_request_at("open the settings app", Source::Typed, 31_000);
        rec.record_step(&jpeg(10, false), &win("k", "t"), step_input())
            .unwrap();
        rec.attach_next_frame(&jpeg(10, false));
        rec.finish_request(Finish::Done);
        assert!(rec.rate(true));
        // Another request soon after a good rating is not a re-ask.
        rec.begin_request_at("something else", Source::Typed, 40_000);
        rec.record_step(&jpeg(10, false), &win("k", "t"), step_input())
            .unwrap();
        rec.finish_request(Finish::Cancelled);
        let got = outcomes(&rec);
        let kinds: Vec<_> = got.iter().map(|(k, _, r)| (k.as_str(), *r)).collect();
        assert_eq!(
            kinds,
            [
                ("screen_changed", Some(0)),
                ("done", Some(0)),
                ("reasked", Some(0)),
                ("screen_changed", Some(1)),
                ("done", Some(1)),
                ("rated", Some(1)),
                ("cancelled", Some(2)),
            ]
        );
        assert_eq!(got[0].1, json!(true));
        assert_eq!(got[3].1, json!(false));
        assert_eq!(got[2].1, json!(30.0));
        assert_eq!(got[5].1, json!("good"));
        let reask = lines(&rec)
            .into_iter()
            .find(|l| l["type"] == "reasked")
            .unwrap();
        assert_eq!(reask["detail"], "open the settings app");
    }

    #[test]
    fn cancel_stop_and_barge_in_are_labelled() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        for (i, finish) in [Finish::Cancelled, Finish::Stopped, Finish::BargeIn]
            .into_iter()
            .enumerate()
        {
            rec.begin_request_at("x", Source::Voice, 1_000_000 * i as u64);
            rec.record_step(&jpeg(1, false), &win("k", "t"), step_input())
                .unwrap();
            rec.finish_request(finish);
        }
        let kinds: Vec<_> = outcomes(&rec).into_iter().map(|o| o.0).collect();
        assert_eq!(kinds, ["cancelled", "stopped", "barge_in"]);
    }

    #[test]
    fn refused_under_claude_brain() {
        let mut opts = freefall_opts(&["--brain", "claude", "--record"]);
        let err = opts.validate().unwrap_err().to_string();
        assert!(err.contains("refused with --brain claude"), "{err}");
        assert!(freefall_opts(&["--record"]).validate().is_err());
        assert!(
            freefall_opts(&["--brain", "local", "--record"])
                .validate()
                .is_ok()
        );
        // Enabled only through session.json: recording stays off for Claude.
        opts = freefall_opts(&["--brain", "claude"]);
        opts.config_record.enabled = true;
        assert!(!opts.record_settings().enabled);
        let rec = Recorder::open(&opts, info()).unwrap();
        assert!(!rec.enabled());
        // The recorder itself also refuses other brains.
        let tmp = tempfile::tempdir().unwrap();
        for brain in ["claude", "skydive"] {
            assert!(Recorder::open_in(tmp.path(), &enabled(), brain, None, info()).is_err());
        }
        assert!(std::fs::read_dir(tmp.path()).unwrap().next().is_none());
    }

    fn freefall_opts(args: &[&str]) -> Options {
        let mut full = vec!["freefall"];
        full.extend_from_slice(args);
        Options::try_parse_from(full).unwrap()
    }

    #[test]
    fn off_by_default_and_a_no_op_when_disabled() {
        assert!(
            !freefall_opts(&["--brain", "local"])
                .record_settings()
                .enabled
        );
        let mut rec = Recorder::disabled();
        rec.begin_request("x", Source::Typed);
        assert!(
            rec.record_step(&jpeg(1, false), &win("k", "t"), step_input())
                .is_none()
        );
        rec.attach_next_frame(&jpeg(1, false));
        rec.finish_request(Finish::Done);
        assert!(!rec.rate(true));
        assert!(rec.command("hello").is_none());
        assert!(rec.command("/good").unwrap().contains("off"));
        assert!(!rec.enabled() && rec.dir().is_none());
    }

    #[test]
    fn escalated_step_never_stores_claude_content() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        rec.begin_request("do it", Source::Typed);
        let mut input = StepInput::escalated_to_claude(
            Some(vec![]),
            Some(Chooser {
                chosen: None,
                probs: Default::default(),
                confidence: 0.2,
                none_fits: true,
            }),
            "none_fits",
        );
        // Even a careless caller cannot get Claude output into the record.
        input.reply_raw = Some("CLAUDE-SECRET-REPLY".into());
        input.commands = vec![json!({"type":"computer.text","text":"CLAUDE-SECRET-CMD"})];
        input.executed = vec![Executed {
            command: json!("CLAUDE-SECRET-EXEC"),
            ok: true,
            error: None,
        }];
        rec.record_step(&jpeg(5, false), &win("k", "t"), input)
            .unwrap();
        // A mislabelled step that names Claude in `escalation` is sanitised the same way.
        rec.begin_request("again", Source::Typed);
        let sneaky = StepInput {
            reply_raw: Some("CLAUDE-SECRET-REPLY".into()),
            commands: vec![json!("CLAUDE-SECRET-CMD")],
            escalation: Some(Escalation {
                reason: "x".into(),
                to_brain: "claude".into(),
            }),
            ..StepInput::default()
        };
        rec.record_step(&jpeg(5, false), &win("k", "t"), sneaky)
            .unwrap();
        rec.finish_request(Finish::Done);
        let raw = std::fs::read_to_string(rec.dir().unwrap().join("steps.jsonl")).unwrap();
        assert!(!raw.contains("CLAUDE-SECRET"), "{raw}");
        for l in lines(&rec).iter().filter(|l| l["kind"] == "step") {
            assert_eq!(l["escalated_no_label"], true);
            assert_eq!(l["label_source"], "none");
            assert!(l["reply_raw"].is_null());
            assert_eq!(l["commands"], json!([]));
            assert_eq!(l["executed"], json!([]));
        }
        let first = &lines(&rec)[0];
        assert_eq!(first["chooser"]["none_fits"], true);
        assert_eq!(first["escalation"]["to_brain"], "claude");
    }

    #[test]
    fn denylisted_window_is_redacted() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        rec.begin_request("reply to alice", Source::Typed);
        rec.record_step(
            &jpeg(5, false),
            &win("discord", "alice - Discord"),
            step_input(),
        )
        .unwrap();
        rec.attach_next_frame(&jpeg(5, true));
        rec.finish_request(Finish::Done);
        let dir = rec.dir().unwrap().to_owned();
        let l = &lines(&rec)[0];
        assert_eq!(l["privacy"], "redacted");
        assert!(l["request"]["text"].is_null() && l["window"]["title"].is_null());
        assert!(l["screenshot"].is_null() && l["next_screenshot"].is_null());
        assert!(l["reply_raw"].is_null());
        assert_eq!(l["commands"], json!([]));
        assert_eq!(l["window"]["app_class"], "discord");
        assert_eq!(std::fs::read_dir(dir.join("shots")).unwrap().count(), 0);
        let raw = std::fs::read_to_string(dir.join("steps.jsonl")).unwrap();
        assert!(!raw.contains("alice"));
    }

    #[test]
    fn skip_mode_writes_nothing_for_denylisted_requests() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = RecordSettings {
            privacy: PrivacyMode::Skip,
            ..enabled()
        };
        let mut rec = open(tmp.path(), settings);
        rec.begin_request_at("private", Source::Typed, 0);
        assert!(
            rec.record_step(
                &jpeg(5, false),
                &win("org.signal.Signal", "s"),
                step_input()
            )
            .is_none()
        );
        rec.finish_request(Finish::Done);
        assert!(!rec.rate(true));
        // The following request is not flagged as a re-ask of the skipped one.
        rec.begin_request_at("public", Source::Typed, 5_000);
        rec.record_step(&jpeg(5, false), &win("kitty", "ls"), step_input())
            .unwrap();
        rec.finish_request(Finish::Done);
        let all = lines(&rec);
        assert_eq!(all.iter().filter(|l| l["kind"] == "step").count(), 1);
        assert!(
            all.iter()
                .all(|l| l["type"] != "reasked" && l["request_id"] != 0)
        );
        assert_eq!(
            std::fs::read_dir(rec.dir().unwrap().join("shots"))
                .unwrap()
                .count(),
            1
        );
    }

    #[test]
    fn user_denylist_patterns_apply() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = RecordSettings {
            extra_deny: vec!["Taxes".into()],
            ..enabled()
        };
        let mut rec = open(tmp.path(), settings);
        rec.begin_request("x", Source::Typed);
        rec.record_step(
            &jpeg(5, false),
            &win("libreoffice", "taxes-2025.ods"),
            step_input(),
        )
        .unwrap();
        rec.finish_request(Finish::Done);
        assert_eq!(lines(&rec)[0]["privacy"], "redacted");
    }

    #[test]
    fn corrections_need_audio_and_update_the_transcript_file() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = open(tmp.path(), enabled());
        rec.begin_request("opn the menu", Source::Voice);
        rec.record_step(&jpeg(5, false), &win("k", "t"), step_input())
            .unwrap();
        assert!(
            rec.command("/correct open the menu")
                .unwrap()
                .contains("--record-audio")
        );
        let tmp2 = tempfile::tempdir().unwrap();
        let mut rec = open(
            tmp2.path(),
            RecordSettings {
                audio: true,
                ..enabled()
            },
        );
        rec.begin_request("opn the menu", Source::Voice);
        rec.record_step(&jpeg(5, false), &win("k", "t"), step_input())
            .unwrap();
        assert_eq!(
            rec.command("/correct open the menu").unwrap(),
            "Correction saved"
        );
        assert_eq!(rec.command("/bad").unwrap(), "Rated bad");
        let meta: Value = serde_json::from_slice(
            &std::fs::read(rec.dir().unwrap().join("audio/u0.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(meta["transcript"], "opn the menu");
        assert_eq!(meta["correction"], "open the menu");
        let fix = lines(&rec)
            .into_iter()
            .find(|l| l["type"] == "correction")
            .unwrap();
        assert_eq!(fix["detail"], "open the menu");
        assert_eq!(fix["value"], "u0");
        assert!(
            outcomes(&rec)
                .iter()
                .any(|o| o.0 == "rated" && o.1 == json!("bad"))
        );
    }

    #[test]
    fn config_resolution_and_validation() {
        let mut opts = freefall_opts(&["--brain", "local", "--record-privacy", "skip"]);
        opts.config_record = serde_json::from_str(
            r#"{"enabled":true,"audio":true,"reask_secs":30,"denylist":["x"]}"#,
        )
        .unwrap();
        let s = opts.record_settings();
        assert_eq!(
            (s.enabled, s.audio, s.privacy, s.reask_secs),
            (true, true, PrivacyMode::Skip, 30.0)
        );
        assert_eq!(s.extra_deny, ["x"]);
        assert!(serde_json::from_str::<RecordConfig>(r#"{"bogus":1}"#).is_err());
        assert!(
            serde_json::from_str::<RecordConfig>(r#"{"denylist":[""]}"#)
                .unwrap()
                .validate()
                .is_err()
        );
        assert!(
            freefall_opts(&["--brain", "local", "--record-reask-secs", "0"])
                .validate()
                .is_err()
        );
        assert!(
            freefall_opts(&["--brain", "local", "--record-audio"])
                .validate()
                .is_err()
        );
    }
}
