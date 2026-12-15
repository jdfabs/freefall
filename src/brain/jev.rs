//! System-1 decider for `--brain jev`: one prefill, one token, a probability per option.
//!
//! The contract mirrors the Jev `/v1/systemone` choice question: options are a map from a
//! single-character label to a description, and the answer is
//! `{choice, probabilities, confidence}` (plus the action verb chosen here). The model is an
//! OpenAI-compatible llama.cpp server; probabilities come from the first-token log-probs,
//! renormalised over the valid labels.
use std::{collections::BTreeMap, time::Duration};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use super::candidates::Candidate;
use crate::{options::Options, protocol::Screen};

/// The answer "none of these elements fits".
pub const NONE: char = '-';
/// The answer "this needs planning or a question".
pub const PLAN: char = '?';
/// The answer "the request is already complete".
pub const DONE: char = '!';
/// Candidate lists shorter than this are not worth a System-1 call.
pub const MIN_CANDIDATES: usize = 2;
const TOP_LOGPROBS: u32 = 40;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Earlier actions repeated to the decider.
pub const HISTORY_ACTIONS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Click,
    Double,
    Right,
    Type,
    Scroll,
}

/// Picks the verb from the request wording (the simple rule; no second model call).
pub fn infer_action(request: &str) -> Action {
    let r = request.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| r.contains(w));
    if has(&["double-click", "double click", "doubleclick"]) {
        Action::Double
    } else if has(&["right-click", "right click", "context menu"]) {
        Action::Right
    } else if has(&["type ", "enter the text", "write ", "fill in", "search for"]) {
        Action::Type
    } else if has(&["scroll"]) {
        Action::Scroll
    } else {
        Action::Click
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Decision {
    pub choice: char,
    pub probabilities: BTreeMap<String, f64>,
    pub confidence: f64,
    pub action: Action,
}

/// The option map sent to the decider: candidate labels plus the special labels.
pub fn options_map(candidates: &[Candidate]) -> Vec<(char, String)> {
    let mut v: Vec<(char, String)> = candidates
        .iter()
        .map(|c| (c.label, c.description()))
        .collect();
    v.push((NONE, "none of these fits".into()));
    v.push((PLAN, "needs planning, typing text or a question".into()));
    v.push((DONE, "the request is already complete".into()));
    v
}

/// Renormalises first-token alternatives `(token, logprob)` over the valid labels.
/// Tokens are trimmed; case matters. Returns `None` when no valid label has any mass.
pub fn renormalise(top: &[(String, f64)], valid: &[char]) -> Option<BTreeMap<String, f64>> {
    let mut mass: BTreeMap<String, f64> = BTreeMap::new();
    for (token, logprob) in top {
        let mut chars = token.trim().chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            continue;
        };
        if valid.contains(&c) && logprob.is_finite() {
            *mass.entry(c.to_string()).or_default() += logprob.exp();
        }
    }
    let total: f64 = mass.values().sum();
    if total <= 0.0 {
        return None;
    }
    Some(mass.into_iter().map(|(k, v)| (k, v / total)).collect())
}

/// Builds a decision from probabilities.
pub fn decide(probabilities: BTreeMap<String, f64>, action: Action) -> Option<Decision> {
    let (best, confidence) = probabilities
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(k, v)| (k.chars().next().unwrap_or(NONE), *v))?;
    Some(Decision {
        choice: best,
        probabilities,
        confidence,
        action,
    })
}

/// Parses `choices[0].logprobs.content[0].top_logprobs` of an OpenAI-compatible reply.
pub fn parse_top_logprobs(reply: &Value) -> Result<Vec<(String, f64)>> {
    let top = reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        .as_array()
        .context("reply has no top_logprobs")?;
    Ok(top
        .iter()
        .filter_map(|t| Some((t["token"].as_str()?.to_owned(), t["logprob"].as_f64()?)))
        .collect())
}

/// Why System-1 hands the step to the escalation brain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Escalate {
    TooFewCandidates,
    UnchangedScreen,
    LowConfidence,
    NoneFits,
    NeedsPlanning,
    NeedsArguments,
    DeciderFailed,
}

impl Escalate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewCandidates => "too few candidates",
            Self::UnchangedScreen => "screen unchanged after the last action",
            Self::LowConfidence => "low confidence",
            Self::NoneFits => "no candidate fits",
            Self::NeedsPlanning => "needs planning",
            Self::NeedsArguments => "action needs arguments",
            Self::DeciderFailed => "decider unavailable",
        }
    }
}

/// Checks before the decider is called.
pub fn precheck(candidates: usize, screen_unchanged: bool) -> Option<Escalate> {
    if candidates < MIN_CANDIDATES {
        Some(Escalate::TooFewCandidates)
    } else if screen_unchanged {
        Some(Escalate::UnchangedScreen)
    } else {
        None
    }
}

/// Checks on the decision. `None` means act on it (or finish, when the choice is `!`).
pub fn escalation(decision: &Decision, threshold: f64) -> Option<Escalate> {
    match decision.choice {
        NONE => Some(Escalate::NoneFits),
        PLAN => Some(Escalate::NeedsPlanning),
        _ if decision.confidence < threshold => Some(Escalate::LowConfidence),
        DONE => None,
        _ if matches!(decision.action, Action::Type | Action::Scroll) => {
            Some(Escalate::NeedsArguments)
        }
        _ => None,
    }
}

/// The Skydive command for acting on a candidate, in `screen` pixels at the box centre.
pub fn command_for(candidate: &Candidate, action: Action, screen: Screen) -> Option<Value> {
    let (x, y) = candidate.centre();
    let x = x.round().clamp(0.0, f64::from(screen.width) - 1.0);
    let y = y.round().clamp(0.0, f64::from(screen.height) - 1.0);
    let mut cmd = json!({"type":"computer.click","x":x,"y":y});
    match action {
        Action::Click => {}
        Action::Double => cmd["count"] = json!(2),
        Action::Right => cmd["button"] = json!("right"),
        Action::Type | Action::Scroll => return None,
    }
    Some(cmd)
}

/// Text version of the candidate list for the escalation brain. Boxes are in screenshot
/// pixels, or 0-1000 normalised units when `norm` is set.
pub fn candidate_prompt(candidates: &[Candidate], screen: Screen, norm: bool) -> String {
    let mut out = String::from(
        "Detected UI elements (label, role, name, box x0,y0,x1,y1); you may click their centres:\n",
    );
    for c in candidates {
        let b = c.bbox;
        let (b0, b1, b2, b3) = if norm {
            let fx = 1000.0 / f64::from(screen.width);
            let fy = 1000.0 / f64::from(screen.height);
            (b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy)
        } else {
            (b[0], b[1], b[2], b[3])
        };
        out.push_str(&format!(
            "{}: {} [{:.0},{:.0},{:.0},{:.0}]\n",
            c.label,
            c.description(),
            b0,
            b1,
            b2,
            b3
        ));
    }
    out
}

/// Cheap fingerprint of a frame (16x9 grey grid) used to see whether an action changed it.
pub fn frame_hash(jpeg: &[u8]) -> Option<u64> {
    let img = image::load_from_memory(jpeg).ok()?;
    let small = img
        .resize_exact(32, 18, image::imageops::Triangle)
        .to_luma8();
    // Quantise so compression noise does not count as change.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in small.pixels() {
        h ^= u64::from(p.0[0] >> 4);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// The OpenAI-compatible decider client.
pub struct Decider {
    http: reqwest::Client,
    url: String,
    model: String,
}

impl Decider {
    pub fn new(opts: &Options) -> Result<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(REQUEST_TIMEOUT)
                .build()?,
            url: format!("{}/chat/completions", opts.jev_url.trim_end_matches('/')),
            model: opts.jev_model.clone(),
        })
    }

    /// Request body: screenshot, request, history and labelled options; one token out.
    pub fn body(
        model: &str,
        image_data_uri: &str,
        request: &str,
        history: &[String],
        window: Option<&str>,
        options: &[(char, String)],
    ) -> Value {
        let mut text = format!("Request: {request}\n");
        if let Some(w) = window {
            text.push_str(&format!("Window: {w}\n"));
        }
        if !history.is_empty() {
            text.push_str("Earlier actions:\n");
            for h in history.iter().rev().take(HISTORY_ACTIONS).rev() {
                text.push_str(&format!("- {h}\n"));
            }
        }
        text.push_str("Which element should be acted on next? Options:\n");
        for (label, description) in options {
            text.push_str(&format!("{label}: {description}\n"));
        }
        text.push_str("Answer with the single label only.");
        json!({
            "model": model,
            "messages": [
                {"role":"system","content":"You choose the one on-screen element to act on next for the user's request. Reply with exactly one option label."},
                {"role":"user","content":[
                    {"type":"image_url","image_url":{"url":image_data_uri}},
                    {"type":"text","text":text}
                ]}
            ],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": true,
            "top_logprobs": TOP_LOGPROBS,
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
        })
    }

    /// Asks the decider. `valid` is every label offered.
    pub async fn choose(&self, body: &Value, valid: &[char], action: Action) -> Result<Decision> {
        let response = self
            .http
            .post(&self.url)
            .json(body)
            .send()
            .await
            .with_context(|| format!("Cannot reach the decider at {}", self.url))?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            bail!(
                "Decider error {status}: {}",
                text.chars().take(300).collect::<String>()
            );
        }
        let reply: Value = serde_json::from_str(&text).context("Decider sent invalid JSON")?;
        let top = parse_top_logprobs(&reply)?;
        let probabilities = renormalise(&top, valid).context("Decider gave no valid label")?;
        decide(probabilities, action).context("Decider gave no valid label")
    }

    pub fn model(&self) -> &str {
        &self.model
    }
}

pub fn validate_options(opts: &Options) -> Result<()> {
    anyhow::ensure!(!opts.jev_url.trim().is_empty(), "--jev-url is empty");
    anyhow::ensure!(
        (0.0..=1.0).contains(&opts.jev_threshold),
        "--jev-threshold must be between 0 and 1"
    );
    Ok(())
}

/// What one System-1 step produced.
#[derive(Debug)]
pub enum Step {
    /// Run `command` (when present) in screen pixels; `done` ends the request.
    Act {
        say: String,
        command: Option<Value>,
        done: bool,
        decision: Decision,
        candidates: Vec<Candidate>,
    },
    /// Hand the step to the escalation brain, which also gets the candidate list.
    Escalate {
        reason: Escalate,
        candidates: Vec<Candidate>,
    },
}

/// Per-session System-1 state: decider client, action history, last frame fingerprint.
pub struct Session {
    decider: Decider,
    threshold: f64,
    atspi: bool,
    history: Vec<String>,
    last_hash: Option<u64>,
    acted_last: bool,
}

impl Session {
    pub fn new(opts: &Options) -> Result<Self> {
        Ok(Self {
            decider: Decider::new(opts)?,
            threshold: opts.jev_threshold,
            // AT-SPI describes the real focused window, never the sandbox.
            atspi: opts.mode == crate::options::Mode::Linux,
            history: Vec::new(),
            last_hash: None,
            acted_last: false,
        })
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.last_hash = None;
        self.acted_last = false;
    }

    /// Notes that the escalation brain acted, so the unchanged-screen check starts over.
    pub fn escalated(&mut self) {
        self.history.push("handed to the planner".into());
        self.acted_last = false;
    }

    /// One decision. `frame` is the JPEG of size `sent`; boxes and commands use `screen`.
    pub async fn step(
        &mut self,
        frame: &[u8],
        request: &str,
        sent: Screen,
        screen: Screen,
    ) -> Step {
        use super::candidates::{ExtractConfig, Tesseract, extract};
        let hash = frame_hash(frame);
        let unchanged = self.acted_last && hash.is_some() && hash == self.last_hash;
        self.last_hash = hash;
        let cfg = ExtractConfig {
            atspi: self.atspi,
            ocr_below: 5,
        };
        let candidates = extract(
            cfg,
            Some(&Tesseract),
            frame,
            (sent.width, sent.height),
            (screen.width, screen.height),
        )
        .await;
        self.acted_last = false;
        if let Some(reason) = precheck(candidates.len(), unchanged) {
            return Step::Escalate { reason, candidates };
        }
        let uri = format!(
            "data:image/jpeg;base64,{}",
            base64::Engine::encode(&base64::engine::general_purpose::STANDARD, frame)
        );
        let options = options_map(&candidates);
        let valid: Vec<char> = options.iter().map(|(c, _)| *c).collect();
        let action = infer_action(request);
        let body = Decider::body(
            self.decider.model(),
            &uri,
            request,
            &self.history,
            None,
            &options,
        );
        let decision = match self.decider.choose(&body, &valid, action).await {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[JEV] decider: {e:#}");
                return Step::Escalate {
                    reason: Escalate::DeciderFailed,
                    candidates,
                };
            }
        };
        if let Some(reason) = escalation(&decision, self.threshold) {
            return Step::Escalate { reason, candidates };
        }
        if decision.choice == DONE {
            return Step::Act {
                say: "Done.".into(),
                command: None,
                done: true,
                decision,
                candidates,
            };
        }
        let Some(chosen) = candidates.iter().find(|c| c.label == decision.choice) else {
            return Step::Escalate {
                reason: Escalate::NoneFits,
                candidates,
            };
        };
        let Some(command) = command_for(chosen, decision.action, screen) else {
            return Step::Escalate {
                reason: Escalate::NeedsArguments,
                candidates,
            };
        };
        let say = format!("{:?} {}", decision.action, chosen.description());
        self.history.push(format!(
            "{}d {}",
            format!("{:?}", decision.action).to_lowercase(),
            chosen.description()
        ));
        self.acted_last = true;
        Step::Act {
            say,
            command: Some(command),
            done: false,
            decision,
            candidates,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::candidates::Source;
    use super::*;

    fn cand(label: char, name: &str, bbox: [f64; 4]) -> Candidate {
        Candidate {
            label,
            role: "push button".into(),
            name: name.into(),
            bbox,
            source: Source::Atspi,
        }
    }

    fn top(v: &[(&str, f64)]) -> Vec<(String, f64)> {
        v.iter().map(|(t, l)| ((*t).to_owned(), *l)).collect()
    }

    #[test]
    fn renormalises_over_valid_labels_only() {
        // exp(-0.5)=0.607, exp(-1.5)=0.223, "The" and "z" are not valid labels.
        let t = top(&[
            ("A", -0.5),
            (" B", -1.5),
            ("The", -0.1),
            ("z", -0.2),
            ("AB", -0.1),
        ]);
        let p = renormalise(&t, &['A', 'B', NONE]).unwrap();
        let total: f64 = p.values().sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert!((p["A"] - 0.607 / (0.607 + 0.223)).abs() < 1e-3);
        assert!(!p.contains_key("z"));
        assert!(renormalise(&top(&[("The", -0.1)]), &['A']).is_none());
        // Duplicate spellings of one label add up.
        let p = renormalise(&top(&[("A", -1.0), (" A", -1.0), ("B", -1.0)]), &['A', 'B']).unwrap();
        assert!((p["A"] - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn decision_contract_has_choice_probabilities_confidence_action() {
        let p = renormalise(
            &top(&[("B", -0.2), ("A", -2.0), ("-", -3.0)]),
            &['A', 'B', '-'],
        )
        .unwrap();
        let d = decide(p, Action::Click).unwrap();
        assert_eq!(d.choice, 'B');
        assert!((d.confidence - d.probabilities["B"]).abs() < 1e-12);
        let v = serde_json::to_value(&d).unwrap();
        assert_eq!(v["choice"], "B");
        assert_eq!(v["action"], "click");
        assert!(v["probabilities"]["A"].is_number());
        assert!(decide(BTreeMap::new(), Action::Click).is_none());
    }

    #[test]
    fn parses_llama_server_logprobs() {
        let reply = json!({"choices":[{"logprobs":{"content":[{"token":"A","logprob":-0.1,
            "top_logprobs":[{"token":"A","logprob":-0.1},{"token":"B","logprob":-2.5}]}]}}]});
        let t = parse_top_logprobs(&reply).unwrap();
        assert_eq!(t, top(&[("A", -0.1), ("B", -2.5)]));
        assert!(parse_top_logprobs(&json!({"choices":[{}]})).is_err());
    }

    #[test]
    fn action_rules() {
        assert_eq!(infer_action("click Save"), Action::Click);
        assert_eq!(infer_action("double-click the folder"), Action::Double);
        assert_eq!(infer_action("Right click the icon"), Action::Right);
        assert_eq!(infer_action("type hello"), Action::Type);
        assert_eq!(infer_action("scroll down"), Action::Scroll);
    }

    fn decision(choice: char, confidence: f64, action: Action) -> Decision {
        Decision {
            choice,
            probabilities: BTreeMap::new(),
            confidence,
            action,
        }
    }

    #[test]
    fn escalation_rules() {
        assert_eq!(precheck(1, false), Some(Escalate::TooFewCandidates));
        assert_eq!(precheck(5, true), Some(Escalate::UnchangedScreen));
        assert_eq!(precheck(5, false), None);
        let t = 0.6;
        assert_eq!(escalation(&decision('A', 0.9, Action::Click), t), None);
        assert_eq!(
            escalation(&decision('A', 0.5, Action::Click), t),
            Some(Escalate::LowConfidence)
        );
        assert_eq!(
            escalation(&decision('-', 0.99, Action::Click), t),
            Some(Escalate::NoneFits)
        );
        assert_eq!(
            escalation(&decision('?', 0.99, Action::Click), t),
            Some(Escalate::NeedsPlanning)
        );
        assert_eq!(
            escalation(&decision('A', 0.9, Action::Type), t),
            Some(Escalate::NeedsArguments)
        );
        assert_eq!(escalation(&decision('!', 0.9, Action::Type), t), None);
        assert_eq!(
            escalation(&decision('!', 0.3, Action::Click), t),
            Some(Escalate::LowConfidence)
        );
    }

    #[test]
    fn label_maps_to_box_centre_command() {
        let screen = Screen {
            width: 1920,
            height: 1080,
            ink: false,
        };
        let c = cand('A', "Save", [100.0, 200.0, 160.0, 240.0]);
        assert_eq!(
            command_for(&c, Action::Click, screen).unwrap(),
            json!({"type":"computer.click","x":130.0,"y":220.0})
        );
        assert_eq!(command_for(&c, Action::Double, screen).unwrap()["count"], 2);
        assert_eq!(
            command_for(&c, Action::Right, screen).unwrap()["button"],
            "right"
        );
        assert!(command_for(&c, Action::Type, screen).is_none());
        // A box touching the edge stays inside the screen.
        let edge = cand('B', "E", [1900.0, 1070.0, 1920.0, 1080.0]);
        let cmd = command_for(&edge, Action::Click, screen).unwrap();
        assert_eq!(cmd["x"], 1910.0);
        let outside = cand('C', "O", [2000.0, 1100.0, 2100.0, 1200.0]);
        assert_eq!(
            command_for(&outside, Action::Click, screen).unwrap()["x"],
            1919.0
        );
    }

    #[test]
    fn candidate_prompt_scales_to_norm1000() {
        let screen = Screen {
            width: 2000,
            height: 1000,
            ink: false,
        };
        let c = vec![cand('A', "Save", [200.0, 100.0, 400.0, 200.0])];
        assert!(
            candidate_prompt(&c, screen, false).contains("A: push button: Save [200,100,400,200]")
        );
        assert!(candidate_prompt(&c, screen, true).contains("[100,100,200,200]"));
    }

    #[test]
    fn request_body_is_one_token_with_logprobs() {
        let c = vec![cand('A', "Save", [0.0, 0.0, 10.0, 10.0])];
        let body = Decider::body(
            "m",
            "data:image/jpeg;base64,QQ==",
            "save it",
            &["clicked B".into()],
            Some("Editor"),
            &options_map(&c),
        );
        assert_eq!(body["max_tokens"], 1);
        assert_eq!(body["logprobs"], true);
        let text = body["messages"][1]["content"][1]["text"].as_str().unwrap();
        assert!(text.contains("A: push button: Save"));
        assert!(text.contains("-: none of these fits"));
        assert!(text.contains("?: needs planning"));
        assert!(text.contains("- clicked B"));
        assert_eq!(body["messages"][1]["content"][0]["type"], "image_url");
    }

    #[tokio::test]
    async fn decider_reads_logprobs_from_a_fake_server() -> Result<()> {
        use clap::Parser;
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await?;
            let mut buf = vec![0u8; 65536];
            let mut got = 0;
            loop {
                let n = sock.read(&mut buf[got..]).await?;
                got += n;
                let text = String::from_utf8_lossy(&buf[..got]).into_owned();
                if let Some((head, body)) = text.split_once("\r\n\r\n") {
                    let len = head
                        .to_lowercase()
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if body.len() >= len || n == 0 {
                        break;
                    }
                }
            }
            let payload = json!({"choices":[{"logprobs":{"content":[{"token":"B","logprob":-0.1,
                "top_logprobs":[{"token":"B","logprob":-0.3},{"token":"A","logprob":-1.5},{"token":"the","logprob":-0.1}]}]}}]})
            .to_string();
            sock.write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}", payload.len()).as_bytes()).await?;
            anyhow::Ok(())
        });
        let url = format!("http://127.0.0.1:{port}/v1");
        let opts = Options::try_parse_from(["freefall", "--brain", "jev", "--jev-url", &url])?;
        let decider = Decider::new(&opts)?;
        let c = vec![
            cand('A', "x", [0.0, 0.0, 9.0, 9.0]),
            cand('B', "y", [9.0, 0.0, 19.0, 9.0]),
        ];
        let options = options_map(&c);
        let valid: Vec<char> = options.iter().map(|(l, _)| *l).collect();
        let body = Decider::body(
            "jev",
            "data:image/jpeg;base64,QQ==",
            "go",
            &[],
            None,
            &options,
        );
        let d = decider.choose(&body, &valid, Action::Click).await?;
        server.await??;
        assert_eq!(d.choice, 'B');
        assert!(d.confidence > 0.7 && d.confidence < 1.0);
        assert!(!d.probabilities.contains_key("the"));
        Ok(())
    }
}
