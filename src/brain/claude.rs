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
    backend::Backend,
    ink::Tone,
    options::Options,
    protocol::{Screen, Trace},
    session::{ConnectionState, ControlCommand, SessionEvent},
};

const SYSTEM_PROMPT: &str = include_str!("prompt.txt");
const TURN_TIMEOUT: Duration = Duration::from_secs(90);
/// Restart the child after this many turns so image history cannot grow without bound.
const MAX_TURNS_PER_CHILD: u32 = 40;
const MAX_BAD_REPLIES: u32 = 3;

const COMMANDS: &[&str] = &[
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
            ensure!(text.chars().count() <= 2000, "text is too long");
        }
        "computer.press" => ensure!(
            cmd["key"].is_string() || cmd["character"].is_string(),
            "press needs \"key\""
        ),
        "computer.hold" => ensure!(cmd["key"].is_string(), "hold needs \"key\""),
        "computer.hotkey" => ensure!(
            cmd["keys"].as_array().is_some_and(|k| !k.is_empty()),
            "hotkey needs a keys array"
        ),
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
    fn spawn(model: &str) -> Result<Self> {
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
            .args(["--system-prompt", SYSTEM_PROMPT])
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
    trace: &'a Trace,
    sink: Sink<'a>,
    claude: Option<Claude>,
}

impl Brain<'_> {
    async fn ask(&mut self, content: Vec<Value>) -> Result<String> {
        if self
            .claude
            .as_ref()
            .is_some_and(|c| c.turns >= MAX_TURNS_PER_CHILD)
        {
            self.claude = None;
        }
        if self.claude.is_none() {
            self.claude = Some(Claude::spawn(&self.opts.claude_model)?);
        }
        let result = self.claude.as_mut().unwrap().ask(content).await;
        if result.is_err() {
            self.claude = None;
        }
        result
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
        let screen = backend.screen;
        let size = format!("{}x{}", screen.width, screen.height);
        let mut note = format!("User request: {request}");
        let mut bad = 0;
        for step in 1..=self.opts.claude_max_steps {
            let t0 = Instant::now();
            let frame = fit_frame(backend.capture.jpeg().await?, screen)?;
            let capture_ms = t0.elapsed().as_millis();
            let media = if frame.starts_with(&[0x89, b'P']) {
                "image/png"
            } else {
                "image/jpeg"
            };
            let content = vec![
                json!({"type":"image","source":{"type":"base64","media_type":media,"data":STANDARD.encode(&frame)}}),
                json!({"type":"text","text":format!("Screenshot is {size} pixels. {note}")}),
            ];
            self.status(backend, "Thinking…", Tone::Info).await;
            let t1 = Instant::now();
            let mut reply = self.ask(content).await?;
            let mut parsed = parse_reply(&reply);
            while let Err(e) = &parsed {
                bad += 1;
                ensure!(
                    bad <= MAX_BAD_REPLIES,
                    "Claude kept sending invalid replies"
                );
                let feedback = format!(
                    "Your reply was not valid ({e:#}). Answer with only the JSON object {{\"say\",\"commands\",\"done\"}}."
                );
                reply = self
                    .ask(vec![json!({"type":"text","text":feedback})])
                    .await?;
                parsed = parse_reply(&reply);
            }
            let reply = parsed?;
            let model_ms = t1.elapsed().as_millis();

            let t2 = Instant::now();
            if !reply.say.is_empty() {
                self.status(backend, &reply.say, Tone::Info).await;
                self.sink.event(SessionEvent::Reply(reply.say.clone()));
                println!("[CLAUDE] {}", reply.say);
            }
            let mut problems = Vec::new();
            for (i, cmd) in reply.commands.iter().enumerate() {
                let outcome = match validate_command(cmd, screen) {
                    Ok(cmd) => backend.execute(&cmd).await,
                    Err(e) => Err(e),
                };
                if let Err(e) = outcome {
                    problems.push(format!("command {i} ({cmd}) failed: {e:#}"));
                    if i + 1 < reply.commands.len() {
                        problems.push("remaining commands were not run".into());
                    }
                    break;
                }
            }
            if !backend.modifiers().is_empty() {
                let _ = backend.execute(&json!({"type":"computer.release"})).await;
            }
            let exec_ms = t2.elapsed().as_millis();
            self.trace.record(
                "claude.step",
                &json!({"step":step,"capture_ms":capture_ms,"model_ms":model_ms,"exec_ms":exec_ms,
                    "commands":reply.commands.len(),"problems":problems.len(),"done":reply.done}),
            );
            println!(
                "[CLAUDE] step {step}: capture {capture_ms} ms, model {model_ms} ms, execute {exec_ms} ms, {} commands",
                reply.commands.len()
            );
            if reply.done && problems.is_empty() {
                return Ok(());
            }
            note = if problems.is_empty() {
                "Commands ran. Continue, or set done true if the request is complete.".into()
            } else {
                format!("Problems: {}. Fix and continue.", problems.join("; "))
            };
            if !reply.commands.is_empty() {
                sleep(Duration::from_millis(250)).await;
            }
        }
        self.status(backend, "Stopped: step limit reached", Tone::Warning)
            .await;
        Ok(())
    }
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
        trace,
        sink: Sink { observer },
        claude: None,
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
            _ = cancel.cancelled() => return Ok(()),
            outcome = brain.request(backend, request.trim()) => outcome,
        };
        if let Err(e) = outcome {
            eprintln!("[CLAUDE] {e:#}");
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
            while let Some(command) = control.recv().await {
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
    let (result, ()) = tokio::join!(
        serve(opts, &mut backend, rx, &trace, Some(&observer), &cancel),
        forward
    );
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
}
