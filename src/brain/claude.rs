//! Claude as the decision maker, reached through a persistent `claude` CLI child process.
//!
//! The model sees one screenshot per step and answers with a JSON object holding
//! Skydive-format command objects, which [`Backend::execute`] runs unchanged.
use std::{
    io::{self, BufRead},
    process::Stdio,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::mpsc,
    time::{sleep, timeout},
};
use tokio_util::sync::CancellationToken;

use crate::{
    backend::{Backend, bindings, capture},
    brain::{
        local::{LocalClient, coords_note, denormalise_command},
        progress::{
            Guard, NO_CLOSE_BUTTON, Outcome, Progress, frames_differ, implies_done,
            is_close_request, is_corner_click, repeated_say, summarise_commands, thumbnail,
        },
    },
    ink::Tone,
    options::{Brain as BrainKind, LocalCoords, Mode, Options},
    protocol::{Screen, Trace},
    session::{ConnectionState, ControlCommand, SessionEvent},
};

const SYSTEM_PROMPT: &str = include_str!("prompt.txt");
const TURN_TIMEOUT: Duration = Duration::from_secs(90);
/// Restart the child after this many turns so image history cannot grow without bound.
const MAX_TURNS_PER_CHILD: u32 = 40;
const MAX_BAD_REPLIES: u32 = 3;
/// Most commands one reply may contain.
const MAX_COMMANDS: usize = 12;
/// Most total waiting (seconds) one reply may request.
const MAX_WAIT_SECS: f64 = 5.0;
/// Widest screenshot sent to the model, in pixels.
const MAX_SENT_WIDTH: u32 = 1280;
/// Longest user request repeated in each step note, in characters.
const MAX_NOTE_REQUEST: usize = 500;

pub const COMMANDS: &[&str] = &[
    "computer.click",
    "computer.move",
    "computer.drag",
    "computer.scroll",
    "computer.text",
    "computer.press",
    "computer.hold",
    "computer.release",
    "computer.hotkey",
    "computer.wait",
    "computer.sleep",
    "computer.ink",
    "annotations.clear",
];

#[derive(Debug, Deserialize, PartialEq)]
pub struct Reply {
    #[serde(default)]
    pub say: String,
    #[serde(default)]
    pub commands: Vec<Value>,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub plan: Vec<String>,
}

/// Extracts the first JSON object (or a bare command array) from a model reply.
pub fn parse_reply(text: &str) -> Result<Reply> {
    let text = text.trim();
    let start = text
        .find(['{', '['])
        .context("Reply contains no JSON object")?;
    let value = serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<Value>()
        .next()
        .context("Empty reply")?
        .context("Reply is not valid JSON")?;
    let reply = match value {
        Value::Array(commands) => Reply {
            say: String::new(),
            commands,
            done: false,
            plan: Vec::new(),
        },
        Value::Object(_) => serde_json::from_value(value)
            .context("Reply fields must be say (string), commands (array), done (bool)")?,
        _ => bail!("Reply must be a JSON object"),
    };
    Ok(reply)
}

fn point(value: &Value, screen: Screen, field: &str) -> Result<()> {
    let (x, y) = match value {
        Value::String(s) => {
            let (x, y) = s.split_once(',').context("Point must look like \"x,y\"")?;
            (x.trim().parse::<f64>().ok(), y.trim().parse::<f64>().ok())
        }
        Value::Array(a) if a.len() == 2 => (a[0].as_f64(), a[1].as_f64()),
        _ => bail!("{field}: point must be \"x,y\""),
    };
    let (x, y) = x.zip(y).with_context(|| format!("{field}: bad point"))?;
    ensure!(
        (0.0..f64::from(screen.width)).contains(&x) && (0.0..f64::from(screen.height)).contains(&y),
        "{field}: ({x},{y}) is outside the {}x{} screenshot",
        screen.width,
        screen.height
    );
    Ok(())
}

fn axis(value: Option<&Value>, extent: u32, name: &str) -> Result<()> {
    let Some(value) = value else { return Ok(()) };
    if let Some(n) = value.as_f64() {
        ensure!(
            (0.0..f64::from(extent)).contains(&n),
            "{name}={n} is outside 0..{extent}"
        );
    } else if value["absolute"].is_number() || value["relative"].is_number() {
    } else {
        bail!("{name} must be a number");
    }
    Ok(())
}

fn is_power_key(key: &str) -> bool {
    let key = key.trim().to_lowercase();
    [
        "power",
        "sleep",
        "suspend",
        "hibernate",
        "wakeup",
        "standby",
    ]
    .iter()
    .any(|p| key.contains(p))
}

/// Session-exit, logout, console-switch and power key combinations.
fn dangerous_hotkey(keys: &[String]) -> bool {
    let has = |names: &[&str]| keys.iter().any(|k| names.contains(&k.as_str()));
    let ctrl = has(&["ctrl", "control", "ctl"]);
    let alt = has(&["alt", "option"]);
    let sup = has(&["super", "cmd", "meta", "win", "windows"]);
    let shift = has(&["shift"]);
    keys.iter().any(|k| is_power_key(k))
        || (ctrl && alt && has(&["delete", "del", "backspace"]))
        || (sup && shift && has(&["e", "q"]))
        || (sup && has(&["delete"]))
        || (ctrl
            && alt
            && keys
                .iter()
                .any(|k| k.starts_with('f') && k[1..].parse::<u8>().is_ok()))
}

/// Seconds a wait or sleep command asks for, clamped like `Backend::execute`.
fn wait_secs(cmd: &Value) -> f64 {
    let kind = cmd["type"].as_str().unwrap_or_default();
    let secs = cmd["duration"]
        .as_f64()
        .or_else(|| cmd["seconds"].as_f64())
        .unwrap_or_else(|| {
            cmd["ms"].as_f64().unwrap_or(if kind == "computer.sleep" {
                100.0
            } else {
                250.0
            }) / 1000.0
        });
    secs.clamp(0.0, 2.0)
}

/// Enforces the per-reply command and total wait caps.
pub fn check_reply_limits(commands: &[Value]) -> Result<()> {
    ensure!(
        commands.len() <= MAX_COMMANDS,
        "too many commands ({}); send at most {MAX_COMMANDS} per reply",
        commands.len()
    );
    let wait: f64 = commands
        .iter()
        .filter(|c| matches!(c["type"].as_str(), Some("computer.wait" | "computer.sleep")))
        .map(wait_secs)
        .sum();
    ensure!(
        wait <= MAX_WAIT_SECS,
        "total wait {wait:.1}s exceeds {MAX_WAIT_SECS}s per reply"
    );
    Ok(())
}

/// Size of the screenshot sent to the model: at most `MAX_SENT_WIDTH` wide, same aspect.
pub fn sent_screen(screen: Screen) -> Screen {
    if screen.width <= MAX_SENT_WIDTH {
        return screen;
    }
    let height = (u64::from(screen.height) * u64::from(MAX_SENT_WIDTH) / u64::from(screen.width))
        .max(1) as u32;
    Screen {
        width: MAX_SENT_WIDTH,
        height,
        ..screen
    }
}

fn scale_axis(value: &mut Value, from: u32, to: u32) {
    let factor = f64::from(to) / f64::from(from);
    let scaled = |n: f64| (n * factor).round().clamp(0.0, f64::from(to) - 1.0);
    if let Some(n) = value.as_f64() {
        *value = json!(scaled(n));
    } else if let Some(n) = value["absolute"].as_f64() {
        value["absolute"] = json!(scaled(n));
    }
}

/// Maps a validated command from the sent screenshot space to the real screen space.
pub fn scale_command(cmd: &mut Value, sent: Screen, screen: Screen) {
    if sent.width == screen.width && sent.height == screen.height {
        return;
    }
    match cmd["type"].as_str().unwrap_or_default() {
        "computer.click" | "computer.move" => {
            if let Some(v) = cmd.get_mut("x") {
                scale_axis(v, sent.width, screen.width);
            }
            if let Some(v) = cmd.get_mut("y") {
                scale_axis(v, sent.height, screen.height);
            }
        }
        "computer.drag" => {
            for end in ["from", "to"] {
                if let Some(p) = cmd.get_mut(end) {
                    if let Some(v) = p.get_mut("x") {
                        scale_axis(v, sent.width, screen.width);
                    }
                    if let Some(v) = p.get_mut("y") {
                        scale_axis(v, sent.height, screen.height);
                    }
                }
            }
        }
        "computer.ink" => {
            if let Some(points) = cmd["points"].as_array_mut() {
                for p in points {
                    let parsed = p
                        .as_str()
                        .and_then(|s| s.split_once(','))
                        .and_then(|(x, y)| {
                            Some((x.trim().parse::<f64>().ok()?, y.trim().parse::<f64>().ok()?))
                        });
                    if let Some((x, y)) = parsed {
                        let x = x * f64::from(screen.width) / f64::from(sent.width);
                        let y = y * f64::from(screen.height) / f64::from(sent.height);
                        *p = Value::String(format!("{x:.0},{y:.0}"));
                    }
                }
            }
        }
        _ => {}
    }
}

/// Checks one command against the vocabulary and screenshot bounds and returns a
/// normalised copy (ink points as `"x,y"` strings).
pub fn validate_command(cmd: &Value, screen: Screen) -> Result<Value> {
    let kind = cmd["type"].as_str().context("Missing \"type\"")?;
    ensure!(COMMANDS.contains(&kind), "Unknown command type {kind}");
    let mut cmd = cmd.clone();
    match kind {
        "computer.click" | "computer.move" => {
            axis(cmd.get("x"), screen.width, "x")?;
            axis(cmd.get("y"), screen.height, "y")?;
            if kind == "computer.move" {
                ensure!(
                    cmd.get("x").is_some() || cmd.get("y").is_some(),
                    "move needs x and y"
                );
            }
        }
        "computer.drag" => {
            for end in ["from", "to"] {
                if let Some(p) = cmd.get(end) {
                    axis(p.get("x"), screen.width, end)?;
                    axis(p.get("y"), screen.height, end)?;
                }
            }
            ensure!(cmd.get("to").is_some(), "drag needs \"to\"");
        }
        "computer.scroll" => ensure!(
            ["dx", "dy", "delta_x", "delta_y"]
                .iter()
                .any(|k| cmd[*k].is_number()),
            "scroll needs numeric dy or dx"
        ),
        "computer.text" => {
            let text = cmd["text"].as_str().context("text must be a string")?;
            // `Backend::execute` treats `@ff ` text as a local configured action.
            ensure!(
                !text.trim_start().starts_with("@ff"),
                "text starting with @ff is reserved and not allowed"
            );
            ensure!(text.chars().count() <= 2000, "text is too long");
        }
        "computer.press" => {
            ensure!(
                cmd["key"].is_string() || cmd["character"].is_string(),
                "press needs \"key\""
            );
            if let Some(key) = cmd["key"].as_str() {
                ensure!(!is_power_key(key), "key {key} is not allowed");
            }
        }
        "computer.hold" => ensure!(cmd["key"].is_string(), "hold needs \"key\""),
        "computer.hotkey" => {
            let keys = cmd["keys"]
                .as_array()
                .filter(|k| !k.is_empty())
                .context("hotkey needs a keys array")?;
            let names: Vec<String> = keys
                .iter()
                .filter_map(Value::as_str)
                .map(|k| k.trim().to_lowercase())
                .collect();
            ensure!(!dangerous_hotkey(&names), "that hotkey is not allowed");
        }
        "computer.ink" => {
            let tool = cmd["tool"].as_str().unwrap_or("pen").to_owned();
            ensure!(
                matches!(tool.as_str(), "pen" | "text1" | "eraser"),
                "ink tool must be pen, text1 or eraser"
            );
            let points = cmd["points"]
                .as_array()
                .filter(|p| !p.is_empty())
                .context("ink needs a points array")?;
            let mut normal = Vec::new();
            for p in points {
                point(p, screen, "points")?;
                normal.push(match p {
                    Value::Array(a) => Value::String(format!(
                        "{},{}",
                        a[0].as_f64().unwrap_or_default(),
                        a[1].as_f64().unwrap_or_default()
                    )),
                    other => other.clone(),
                });
            }
            cmd["points"] = Value::Array(normal);
            if tool == "text1" {
                ensure!(
                    cmd["text"].as_str().is_some_and(|t| !t.is_empty()),
                    "text1 needs text"
                );
            }
        }
        _ => {}
    }
    Ok(cmd)
}

struct Claude {
    child: Child,
    stdin: ChildStdin,
    lines: tokio::io::Lines<BufReader<ChildStdout>>,
    turns: u32,
}

impl Claude {
    fn spawn(model: &str, system: &str) -> Result<Self> {
        let mut child = Command::new("claude")
            .args(["-p", "--input-format", "stream-json"])
            .args(["--output-format", "stream-json", "--verbose"])
            .args([
                "--tools",
                "",
                "--strict-mcp-config",
                "--setting-sources",
                "",
            ])
            .args(["--no-session-persistence", "--model", model])
            .args(["--system-prompt", system])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .context("Cannot start the `claude` CLI (install Claude Code and sign in)")?;
        let stdin = child.stdin.take().context("claude stdin")?;
        let stdout = child.stdout.take().context("claude stdout")?;
        Ok(Self {
            child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            turns: 0,
        })
    }

    async fn ask(&mut self, content: Vec<Value>) -> Result<String> {
        let message = json!({"type":"user","message":{"role":"user","content":content}});
        self.stdin
            .write_all(format!("{message}\n").as_bytes())
            .await?;
        self.stdin.flush().await?;
        self.turns += 1;
        let read = async {
            while let Some(line) = self.lines.next_line().await? {
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if event["type"] == "result" {
                    ensure!(
                        event["is_error"] != true,
                        "Claude error: {}",
                        event["result"].as_str().unwrap_or("unknown")
                    );
                    return Ok(event["result"].as_str().unwrap_or_default().to_owned());
                }
            }
            bail!("The claude process exited")
        };
        timeout(TURN_TIMEOUT, read)
            .await
            .context("Claude did not answer in time")?
    }
}

/// The model behind the decision loop: the `claude` CLI or a local HTTP server.
enum Model {
    Cli(Box<Claude>),
    Http(LocalClient),
}

impl Model {
    fn new(opts: &Options, system: &str) -> Result<Self> {
        Ok(if opts.brain == BrainKind::Local {
            Self::Http(LocalClient::new(opts)?)
        } else {
            Self::Cli(Box::new(Claude::spawn(&opts.claude_model, system)?))
        })
    }

    async fn ask(&mut self, system: &str, content: Vec<Value>) -> Result<String> {
        match self {
            Self::Cli(c) => c.ask(content).await,
            Self::Http(c) => c.ask(system, content).await,
        }
    }
}

impl Drop for Claude {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Returns a JPEG whose pixel size equals the command coordinate space.
fn fit_frame(jpeg: Vec<u8>, screen: Screen) -> Result<Vec<u8>> {
    let image = image::load_from_memory(&jpeg)?;
    if (image.width(), image.height()) == (screen.width, screen.height) {
        return Ok(jpeg);
    }
    let resized = image
        .resize_exact(screen.width, screen.height, image::imageops::Triangle)
        .to_rgb8();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80).encode_image(&resized)?;
    Ok(out)
}

struct Sink<'a> {
    observer: Option<&'a mpsc::UnboundedSender<SessionEvent>>,
}

impl Sink<'_> {
    fn event(&self, event: SessionEvent) {
        if let Some(observer) = self.observer {
            let _ = observer.send(event);
        }
    }
}

struct Brain<'a> {
    opts: &'a Options,
    hyprland: bool,
    /// Base prompt plus the environment section, built once per session.
    system: String,
    trace: &'a Trace,
    sink: Sink<'a>,
    model: Option<Model>,
}

impl Brain<'_> {
    async fn ask(&mut self, content: Vec<Value>, thinking: bool) -> Result<String> {
        if self.model.is_none() {
            self.model = Some(Model::new(self.opts, &self.system)?);
        }
        if let Some(Model::Http(c)) = &mut self.model {
            c.set_thinking(thinking);
        }
        let result = self
            .model
            .as_mut()
            .unwrap()
            .ask(&self.system, content)
            .await;
        // The CLI child is restarted after an error; the HTTP client is stateless
        // apart from its rolling history, which stays valid.
        if result.is_err() && matches!(self.model, Some(Model::Cli(_))) {
            self.model = None;
        }
        result
    }

    /// Restarts the child between requests (never mid-request) so history stays bounded.
    fn begin_request(&mut self) {
        match &mut self.model {
            Some(Model::Cli(c)) if c.turns >= MAX_TURNS_PER_CHILD => self.model = None,
            Some(Model::Http(c)) => c.reset(),
            _ => {}
        }
    }

    async fn status(&self, backend: &Backend, text: &str, tone: Tone) {
        backend.status(text, tone).await;
        if !text.is_empty() {
            self.sink.event(SessionEvent::Status {
                text: text.to_owned(),
                tone,
            });
        }
    }

    async fn request(&mut self, backend: &mut Backend, request: &str) -> Result<()> {
        self.begin_request();
        let screen = backend.screen;
        let sent = sent_screen(screen);
        let size = format!("{}x{}", sent.width, sent.height);
        let shown: String = request.chars().take(MAX_NOTE_REQUEST).collect();
        let ellipsis = if shown.len() < request.len() {
            "…"
        } else {
            ""
        };
        let local = self.opts.brain == BrainKind::Local;
        let tag = if local { "LOCAL" } else { "CLAUDE" };
        let norm = local && self.opts.local_coords == LocalCoords::Norm1000;
        let coords = if norm {
            coords_note(self.opts.local_coords)
        } else {
            None
        };
        let mut progress = Progress::new(&format!("User request: {shown}{ellipsis}"));
        let close_request = self.hyprland && is_close_request(request);
        let mut last_say: Option<String> = None;
        let mut prev_thumb: Option<Vec<u8>> = None;
        let mut bad = 0;
        for step in 1..=self.opts.claude_max_steps {
            let t0 = Instant::now();
            let frame = fit_frame(backend.capture.jpeg().await?, sent)?;
            let capture_ms = t0.elapsed().as_millis();
            let thumb = thumbnail(&frame);
            if let (Some(a), Some(b)) = (&prev_thumb, &thumb) {
                progress.observe_frame(frames_differ(a, b));
            }
            prev_thumb = thumb;
            let media = if frame.starts_with(&[0x89, b'P']) {
                "image/png"
            } else {
                "image/jpeg"
            };
            let content = vec![
                json!({"type":"image","source":{"type":"base64","media_type":media,"data":STANDARD.encode(&frame)}}),
                json!({"type":"text","text":progress.render(step, self.opts.claude_max_steps, &size, coords)}),
            ];
            self.status(backend, "Thinking…", Tone::Info).await;
            let t1 = Instant::now();
            let thinking = local && self.opts.local_plan_thinking && step == 1;
            let mut reply = self.ask(content, thinking).await?;
            let mut parsed = parse_reply(&reply);
            while let Err(e) = &parsed {
                bad += 1;
                ensure!(
                    bad <= MAX_BAD_REPLIES,
                    "The model kept sending invalid replies"
                );
                let feedback = format!(
                    "Your reply was not valid ({e:#}). Answer with only the JSON object {{\"say\",\"commands\",\"done\"}}."
                );
                reply = self
                    .ask(vec![json!({"type":"text","text":feedback})], false)
                    .await?;
                parsed = parse_reply(&reply);
            }
            let reply = parsed?;
            let model_ms = t1.elapsed().as_millis();
            progress.set_plan(&reply.plan);
            let done = reply.done || implies_done(&reply.commands);

            let t2 = Instant::now();
            if !reply.say.is_empty() {
                println!("[{tag}] {}", reply.say);
                // A repeated sentence would only fill the speech queue.
                if !repeated_say(&mut last_say, &reply.say) {
                    self.status(backend, &reply.say, Tone::Info).await;
                    self.sink.event(SessionEvent::Reply(reply.say.clone()));
                }
            }
            let signature = if reply.commands.is_empty() {
                String::new()
            } else {
                Value::Array(reply.commands.clone()).to_string()
            };
            let guard = if done {
                Guard::Ok
            } else {
                progress.guard(&signature)
            };
            if guard == Guard::Stop {
                println!("[{tag}] stuck: the model keeps repeating itself");
                let text = "I'm stuck on that";
                self.status(backend, text, Tone::Warning).await;
                self.sink.event(SessionEvent::Reply(text.to_owned()));
                return Ok(());
            }
            let mut problems = Vec::new();
            let mut rejected = false;
            if let Guard::Warn { repeated: true, .. } = guard {
                problems.push("same commands as the previous step; not run".to_owned());
                rejected = true;
            }
            let limits = check_reply_limits(&reply.commands);
            if let Err(e) = &limits {
                problems.push(format!("{e:#}; no commands were run"));
                rejected = true;
            }
            for (i, cmd) in reply.commands.iter().enumerate() {
                if limits.is_err() || !problems.is_empty() {
                    break;
                }
                let mut cmd = cmd.clone();
                if norm {
                    denormalise_command(&mut cmd, sent);
                }
                if close_request && is_corner_click(&cmd, sent.width, sent.height) {
                    problems.push(NO_CLOSE_BUTTON.to_owned());
                    rejected = true;
                    break;
                }
                let valid = validate_command(&cmd, sent);
                let outcome = match valid {
                    Ok(mut cmd) => {
                        scale_command(&mut cmd, sent, screen);
                        backend.execute(&cmd).await
                    }
                    Err(e) => {
                        rejected = true;
                        Err(e)
                    }
                };
                if let Err(e) = outcome {
                    problems.push(format!("command {i} failed: {e:#}"));
                    if i + 1 < reply.commands.len() {
                        problems.push("remaining commands were not run".into());
                    }
                    break;
                }
            }
            // Holds never outlive a step: drags are issued as one `computer.drag`, so a
            // held key or button at this point is always left over and is released.
            release_all(backend).await;
            let exec_ms = t2.elapsed().as_millis();
            let outcome = match (problems.is_empty(), rejected) {
                (true, _) => Outcome::Succeeded,
                (false, true) => Outcome::Rejected,
                (false, false) => Outcome::Failed,
            };
            let detail: String = problems.join("; ").chars().take(160).collect();
            progress.record(
                summarise_commands(&reply.commands),
                &reply.say,
                outcome,
                detail,
            );
            if let Guard::Warn { message, .. } = guard {
                println!("[{tag}] guard: {message}");
            }
            self.trace.record(
                if local { "local.step" } else { "claude.step" },
                &json!({"step":step,"capture_ms":capture_ms,"model_ms":model_ms,"exec_ms":exec_ms,
                    "commands":reply.commands.len(),"problems":problems.len(),"done":done}),
            );
            println!(
                "[{tag}] step {step}: capture {capture_ms} ms, model {model_ms} ms, execute {exec_ms} ms, {} commands",
                reply.commands.len()
            );
            if done && problems.is_empty() {
                return Ok(());
            }
            if !reply.commands.is_empty() {
                sleep(Duration::from_millis(250)).await;
            }
        }
        self.status(backend, "Stopped: step limit reached", Tone::Warning)
            .await;
        Ok(())
    }
}

fn is_hyprland(opts: &Options) -> bool {
    opts.mode == Mode::Linux && capture::current_compositor() == capture::Compositor::Hyprland
}

/// Environment section for Hyprland, where windows have no title-bar buttons.
pub fn hyprland_section(shortcuts: &str) -> String {
    let mut out = String::from(
        "\n\nEnvironment: this is Linux with the Hyprland tiling window manager (Omarchy). Windows have no title bars or close/minimise/maximise buttons; never click for them. Window management (close, move to workspace, focus, fullscreen, launch apps) uses keyboard shortcuts only. Press them with {\"type\":\"computer.hotkey\",\"keys\":[\"cmd\",\"w\"]} where cmd is the Super key.",
    );
    if shortcuts.is_empty() {
        return out;
    }
    out.push_str(" Shortcuts:\n");
    out.push_str(shortcuts);
    let example = |needle: &str, request: &str, say: &str| {
        shortcuts.lines().find_map(|line| {
            let (chord, desc) = line.split_once(" = ")?;
            desc.to_lowercase().contains(needle).then(|| {
                let keys: Vec<String> = chord.split('+').map(|k| format!("\"{k}\"")).collect();
                format!(
                    "\nUser: \"{request}\" -> {{\"say\":\"{say}\",\"commands\":[{{\"type\":\"computer.hotkey\",\"keys\":[{}]}}],\"done\":true}}",
                    keys.join(",")
                )
            })
        })
    };
    let examples: Vec<String> = [
        example("close window", "close this window", "Closing the window"),
        example(
            "move window to workspace 3",
            "send this window to workspace 3",
            "Moving the window to workspace 3",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !examples.is_empty() {
        out.push_str("Examples:");
        out.extend(examples);
    }
    out
}

async fn system_prompt(opts: &Options) -> String {
    let mut system = SYSTEM_PROMPT.to_owned();
    if is_hyprland(opts) {
        let raw = bindings::discover(opts).await.unwrap_or_default();
        system.push_str(&hyprland_section(&bindings::compact(&raw, 40, 2400)));
    }
    system
}

/// Releases every held mouse button and modifier.
async fn release_all(backend: &mut Backend) {
    let _ = backend.execute(&json!({"type":"computer.release"})).await;
}

async fn serve(
    opts: &Options,
    backend: &mut Backend,
    mut requests: mpsc::Receiver<String>,
    trace: &Trace,
    observer: Option<&mpsc::UnboundedSender<SessionEvent>>,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut brain = Brain {
        opts,
        hyprland: is_hyprland(opts),
        system: system_prompt(opts).await,
        trace,
        sink: Sink { observer },
        model: None,
    };
    loop {
        let request = tokio::select! {
            _ = cancel.cancelled() => return Ok(()),
            request = requests.recv() => request,
        };
        let Some(request) = request else {
            return Ok(());
        };
        match request.trim() {
            "" => continue,
            "/quit" => return Ok(()),
            "/clear" => {
                backend
                    .execute(&json!({"type":"annotations.clear"}))
                    .await
                    .ok();
                continue;
            }
            _ => {}
        }
        let outcome = tokio::select! {
            () = cancel.cancelled() => None,
            outcome = brain.request(backend, request.trim()) => Some(outcome),
        };
        // Always clear held buttons and modifiers, including after errors and cancel.
        release_all(backend).await;
        let Some(outcome) = outcome else {
            return Ok(());
        };
        if let Err(e) = outcome {
            let tag = if opts.brain == BrainKind::Local {
                "LOCAL"
            } else {
                "CLAUDE"
            };
            eprintln!("[{tag}] {e:#}");
            brain
                .status(backend, &format!("Error: {e:#}"), Tone::Error)
                .await;
            observer.inspect(|o| {
                let _ = o.send(SessionEvent::Log(format!("Claude error: {e:#}")));
            });
        }
    }
}

/// Handles each request string in order until the channel closes or `/quit` arrives.
/// `/clear` erases the overlay. The caller resets the backend afterwards.
pub async fn run(
    opts: &Options,
    backend: &mut Backend,
    requests: mpsc::Receiver<String>,
) -> Result<()> {
    serve(
        opts,
        backend,
        requests,
        &Trace::default(),
        None,
        &CancellationToken::new(),
    )
    .await
}

/// Entry point for the command line: feeds `--prompt` and, with `--interactive`, stdin lines.
pub async fn run_cli(opts: &Options, mut backend: Backend, trace: Trace) -> Result<()> {
    let (tx, rx) = mpsc::channel(16);
    let prompt = opts.prompt().trim().to_owned();
    if !prompt.is_empty() {
        tx.send(prompt).await?;
    }
    if opts.interactive {
        println!("[READY] Enter a request, /clear to erase drawings, or /quit.");
        // A blocking Tokio stdin read would hold runtime shutdown open on SIGINT.
        std::thread::Builder::new()
            .name("terminal".into())
            .spawn(move || {
                for line in io::stdin().lock().lines() {
                    let Ok(line) = line else { break };
                    if tx.blocking_send(line).is_err() {
                        break;
                    }
                }
            })?;
    } else {
        drop(tx);
    }
    let limit = opts.limit();
    let cancel = CancellationToken::new();
    let result = tokio::select! {
        r = serve(opts, &mut backend, rx, &trace, None, &cancel) => r,
        s = crate::interrupt() => s,
        () = async { match limit { Some(l) => sleep(l).await, None => std::future::pending().await } } => {
            println!("[TIMEOUT] Reached {}s", limit.map_or(0.0, |l| l.as_secs_f64()));
            Ok(())
        }
    };
    backend.reset().await;
    result
}

/// Control-bar entry point: `SubmitText` becomes a request, `Disconnect` or cancellation stops.
pub async fn run_controlled(
    opts: &Options,
    mut backend: Backend,
    trace: Trace,
    mut control: mpsc::Receiver<ControlCommand>,
    observer: mpsc::UnboundedSender<SessionEvent>,
    cancel: CancellationToken,
) -> Result<()> {
    let _ = observer.send(SessionEvent::State(ConnectionState::Connecting));
    let (tx, rx) = mpsc::channel(16);
    let prompt = opts.prompt().trim().to_owned();
    if !prompt.is_empty() {
        tx.send(prompt).await?;
    }
    let forward = {
        let cancel = cancel.clone();
        async move {
            loop {
                let command = tokio::select! {
                    () = cancel.cancelled() => break,
                    command = control.recv() => command,
                };
                let Some(command) = command else { break };
                let sent = match command {
                    ControlCommand::SubmitText(text) => tx.send(text).await.is_ok(),
                    ControlCommand::ClearOverlay => tx.send("/clear".into()).await.is_ok(),
                    ControlCommand::Disconnect => false,
                    ControlCommand::TestOverlay => true,
                };
                if !sent {
                    break;
                }
            }
            cancel.cancel();
        }
    };
    let _ = observer.send(SessionEvent::State(ConnectionState::Connected));
    let serving = async {
        let result = serve(opts, &mut backend, rx, &trace, Some(&observer), &cancel).await;
        // Ends the forwarder too, so `/quit` or a closed channel shuts down cleanly.
        cancel.cancel();
        result
    };
    let (result, ()) = tokio::join!(serving, forward);
    backend.reset().await;
    let _ = observer.send(SessionEvent::State(ConnectionState::Disconnected));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: Screen = Screen {
        width: 1280,
        height: 720,
        ink: true,
    };

    #[test]
    fn parses_plain_fenced_and_chatty_replies() {
        let plain =
            r#"{"say":"ok","commands":[{"type":"computer.click","x":1,"y":2}],"done":true}"#;
        let want = parse_reply(plain).unwrap();
        assert!(want.done && want.commands.len() == 1 && want.say == "ok");
        assert_eq!(
            parse_reply(&format!("```json\n{plain}\n```")).unwrap(),
            want
        );
        assert_eq!(
            parse_reply(&format!("Sure! {plain}\nHope that helps {{x}}")).unwrap(),
            want
        );
        let bare = parse_reply(r#"[{"type":"computer.wait"}]"#).unwrap();
        assert_eq!((bare.commands.len(), bare.done), (1, false));
        let minimal = parse_reply("{}").unwrap();
        assert!(minimal.commands.is_empty() && !minimal.done);
    }

    #[test]
    fn rejects_malformed_replies() {
        for bad in [
            "",
            "no json here",
            "{\"say\":",
            "{\"commands\":\"x\"}",
            "42",
        ] {
            assert!(parse_reply(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn validates_commands_against_vocabulary_and_bounds() {
        let ok = |v: Value| validate_command(&v, SCREEN).is_ok();
        assert!(ok(json!({"type":"computer.click","x":1279,"y":0})));
        assert!(ok(
            json!({"type":"computer.click","x":{"relative":-5},"y":10})
        ));
        assert!(ok(
            json!({"type":"computer.drag","from":{"x":1,"y":1},"to":{"x":5,"y":9}})
        ));
        assert!(ok(json!({"type":"computer.scroll","dy":-120})));
        assert!(ok(json!({"type":"computer.text","text":"hi"})));
        assert!(ok(json!({"type":"computer.press","key":"enter"})));
        assert!(ok(json!({"type":"annotations.clear"})));
        assert!(!ok(json!({"type":"computer.click","x":1280,"y":0})));
        assert!(!ok(json!({"type":"computer.click","x":"7","y":0})));
        assert!(!ok(json!({"type":"computer.move"})));
        assert!(!ok(json!({"type":"computer.drag","from":{"x":1,"y":1}})));
        assert!(!ok(json!({"type":"computer.scroll"})));
        assert!(!ok(json!({"type":"computer.hangup"})));
        assert!(!ok(json!({"type":"computer.confirm"})));
        assert!(!ok(json!({"x":1})));
        assert!(!ok(json!({"type":"computer.text","text":5})));
        assert!(!ok(json!({"type":"computer.hotkey","keys":[]})));
    }

    #[test]
    fn rejects_reserved_text_and_dangerous_keys() {
        for text in ["@ff run", "  @ff x", "\t@ff"] {
            let cmd = json!({"type":"computer.text","text":text});
            assert!(validate_command(&cmd, SCREEN).is_err(), "{text}");
        }
        assert!(validate_command(&json!({"type":"computer.text","text":"hi @ff"}), SCREEN).is_ok());
        for keys in [
            json!(["ctrl", "alt", "Delete"]),
            json!(["ctrl", "alt", "backspace"]),
            json!(["super", "shift", "e"]),
            json!(["cmd", "shift", "Q"]),
            json!(["power"]),
            json!(["ctrl", "alt", "f2"]),
        ] {
            let cmd = json!({"type":"computer.hotkey","keys":keys});
            assert!(validate_command(&cmd, SCREEN).is_err(), "{keys}");
        }
        for key in ["Power", "XF86Sleep", "suspend"] {
            let cmd = json!({"type":"computer.press","key":key});
            assert!(validate_command(&cmd, SCREEN).is_err(), "{key}");
        }
        let ok = json!({"type":"computer.hotkey","keys":["ctrl","l"]});
        assert!(validate_command(&ok, SCREEN).is_ok());
        assert!(validate_command(&json!({"type":"computer.press","key":"enter"}), SCREEN).is_ok());
    }

    #[test]
    fn caps_commands_and_total_wait_per_reply() {
        let click = json!({"type":"computer.click","x":1,"y":1});
        assert!(check_reply_limits(&vec![click.clone(); 12]).is_ok());
        assert!(check_reply_limits(&vec![click; 13]).is_err());
        let wait = json!({"type":"computer.wait","seconds":2});
        assert!(check_reply_limits(&[wait.clone(), wait.clone()]).is_ok());
        assert!(check_reply_limits(&[wait.clone(), wait.clone(), wait]).is_err());
        // A single huge wait counts as the 2 s the backend actually sleeps.
        let long = json!({"type":"computer.sleep","ms":60000});
        assert!(check_reply_limits(&[long]).is_ok());
    }

    #[test]
    fn large_screens_are_downscaled_and_commands_scaled_back() {
        let real = Screen {
            width: 2560,
            height: 1440,
            ink: true,
        };
        let sent = sent_screen(real);
        assert_eq!((sent.width, sent.height), (1280, 720));
        assert_eq!(sent_screen(SCREEN).width, 1280);
        let mut click = json!({"type":"computer.click","x":640,"y":360});
        scale_command(&mut click, sent, real);
        assert_eq!(
            (click["x"].as_f64(), click["y"].as_f64()),
            (Some(1280.0), Some(720.0))
        );
        let mut drag = json!({"type":"computer.drag","from":{"x":0,"y":0},"to":{"x":{"absolute":1279},"y":719}});
        scale_command(&mut drag, sent, real);
        assert_eq!(drag["to"]["x"]["absolute"].as_f64(), Some(2558.0));
        assert_eq!(drag["to"]["y"].as_f64(), Some(1438.0));
        let mut ink = json!({"type":"computer.ink","points":["100,50","200,100"]});
        scale_command(&mut ink, sent, real);
        assert_eq!(ink["points"], json!(["200,100", "400,200"]));
    }

    #[test]
    fn validates_and_normalises_ink() {
        let boxed = json!({"type":"computer.ink","tool":"pen","points":["1,2",[30,40]]});
        let cmd = validate_command(&boxed, SCREEN).unwrap();
        assert_eq!(cmd["points"], json!(["1,2", "30,40"]));
        let label = json!({"type":"computer.ink","tool":"text1","points":["5,5"],"text":"Here"});
        assert!(validate_command(&label, SCREEN).is_ok());
        for bad in [
            json!({"type":"computer.ink","tool":"text1","points":["5,5"]}),
            json!({"type":"computer.ink","tool":"laser","points":["5,5"]}),
            json!({"type":"computer.ink","tool":"pen","points":[]}),
            json!({"type":"computer.ink","tool":"pen","points":["5,5","9999,5"]}),
            json!({"type":"computer.ink","tool":"pen","points":["oops"]}),
        ] {
            assert!(validate_command(&bad, SCREEN).is_err(), "{bad}");
        }
    }

    #[test]
    fn frames_are_resized_to_the_command_space() {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode_image(&image::RgbImage::new(64, 36))
            .unwrap();
        let fitted = fit_frame(jpeg, SCREEN).unwrap();
        let image = image::load_from_memory(&fitted).unwrap();
        assert_eq!((image.width(), image.height()), (1280, 720));
    }

    #[test]
    fn system_prompt_states_the_vocabulary() {
        for needle in [
            "computer.click",
            "computer.ink",
            "annotations.clear",
            "done",
        ] {
            assert!(SYSTEM_PROMPT.contains(needle));
        }
    }

    #[test]
    fn missing_done_parses_false_and_plan_is_kept() {
        let r = parse_reply(r#"{"say":"x","commands":[],"plan":["a","b"]}"#).unwrap();
        assert!(!r.done);
        assert_eq!(r.plan, ["a", "b"]);
    }

    #[test]
    fn hyprland_section_lists_binds_and_examples() {
        let binds = "cmd+w = Close window\ncmd+shift+3 = Move window to workspace 3\n";
        let text = hyprland_section(binds);
        assert!(text.contains("no title bars"));
        assert!(text.contains("cmd+w = Close window"));
        assert!(text.contains(r#""keys":["cmd","w"]"#));
        assert!(text.contains(r#""keys":["cmd","shift","3"]"#));
        let bare = hyprland_section("");
        assert!(bare.contains("no title bars") && !bare.contains("Shortcuts:"));
    }
}
