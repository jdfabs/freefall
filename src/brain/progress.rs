//! Step bookkeeping for the decision loop: a textual progress log, screen-change
//! detection, the repeat guard and small reply helpers.
use serde_json::Value;

/// Side of the grayscale thumbnail used to compare consecutive frames.
const THUMB_W: u32 = 32;
const THUMB_H: u32 = 18;
/// Mean absolute pixel difference (0..255) above which the screen counts as changed.
const CHANGE_THRESHOLD: f64 = 1.5;
const MAX_SUMMARY: usize = 60;

/// Cheap grayscale thumbnail of an encoded frame.
pub fn thumbnail(jpeg: &[u8]) -> Option<Vec<u8>> {
    let image = image::load_from_memory(jpeg).ok()?;
    let small = image
        .resize_exact(THUMB_W, THUMB_H, image::imageops::Triangle)
        .to_luma8();
    Some(small.into_raw())
}

/// Whether two thumbnails differ visibly.
pub fn frames_differ(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return true;
    }
    let total: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    total as f64 / a.len() as f64 > CHANGE_THRESHOLD
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Succeeded,
    Failed,
    Rejected,
}

struct Entry {
    action: String,
    said: String,
    outcome: Outcome,
    detail: String,
    /// Known once the next frame has been captured.
    changed: Option<bool>,
}

/// What the loop guard found after a reply.
#[derive(Debug, PartialEq, Eq)]
pub enum Guard {
    Ok,
    /// Tell the model to change approach. `repeated` replies are not executed.
    Warn {
        message: &'static str,
        repeated: bool,
    },
    /// The model ignored the warning: give up on the request.
    Stop,
}

pub struct Progress {
    request: String,
    plan: Vec<String>,
    entries: Vec<Entry>,
    last_commands: Option<String>,
    warned: bool,
    warning: Option<&'static str>,
}

impl Progress {
    pub fn new(request: &str) -> Self {
        Self {
            request: request.to_owned(),
            plan: Vec::new(),
            entries: Vec::new(),
            last_commands: None,
            warned: false,
            warning: None,
        }
    }

    pub fn set_plan(&mut self, plan: &[String]) {
        let plan: Vec<String> = plan
            .iter()
            .map(|s| s.trim().chars().take(100).collect::<String>())
            .filter(|s| !s.is_empty())
            .take(6)
            .collect();
        if !plan.is_empty() {
            self.plan = plan;
        }
    }

    pub fn has_plan(&self) -> bool {
        !self.plan.is_empty()
    }

    /// Records the screen change caused by the previous action.
    pub fn observe_frame(&mut self, changed: bool) {
        if let Some(last) = self.entries.last_mut() {
            last.changed = Some(changed);
        }
    }

    pub fn record(&mut self, action: String, said: &str, outcome: Outcome, detail: String) {
        self.entries.push(Entry {
            action,
            said: said.chars().take(MAX_SUMMARY).collect(),
            outcome,
            detail,
            changed: None,
        });
    }

    /// Checks a new reply's commands against the history. `signature` is a canonical
    /// text of the commands (empty when there are none).
    pub fn guard(&mut self, signature: &str) -> Guard {
        self.warning = None;
        let repeated = !signature.is_empty() && self.last_commands.as_deref() == Some(signature);
        let unchanged_twice = self.entries.len() >= 2
            && self
                .entries
                .iter()
                .rev()
                .take(2)
                .all(|e| e.changed == Some(false) && e.outcome == Outcome::Succeeded);
        if !signature.is_empty() {
            self.last_commands = Some(signature.to_owned());
        }
        if repeated || unchanged_twice {
            if self.warned {
                return Guard::Stop;
            }
            self.warned = true;
            let message = if repeated {
                "You proposed the same commands as the previous step. Your last action had no visible effect; try something different or finish."
            } else {
                "Your last two actions had no visible effect on the screen; try something different or finish."
            };
            self.warning = Some(message);
            return Guard::Warn { message, repeated };
        }
        if self.entries.last().is_some_and(|e| e.changed == Some(true)) {
            self.warned = false;
        }
        Guard::Ok
    }

    /// Text sent with each screenshot.
    pub fn render(&self, step: u32, max_steps: u32, size: &str, coords: Option<&str>) -> String {
        let mut out = format!("Screenshot is {size} pixels.");
        if let Some(c) = coords {
            out.push(' ');
            out.push_str(c);
        }
        out.push_str(&format!(
            "\n{}\nStep {step} of at most {max_steps}.",
            self.request
        ));
        if self.plan.is_empty() {
            if step == 1 {
                out.push_str(
                    "\nIf the request needs several actions, include a short \"plan\" (2-6 steps).",
                );
            }
        } else {
            let done = self
                .entries
                .iter()
                .filter(|e| e.outcome == Outcome::Succeeded && e.changed != Some(false))
                .count();
            let current = done.min(self.plan.len() - 1);
            out.push_str("\nPlan (you may revise it; > marks the current step):");
            for (i, item) in self.plan.iter().enumerate() {
                let mark = if i == current { ">" } else { " " };
                out.push_str(&format!("\n{mark} {}. {item}", i + 1));
            }
        }
        if self.entries.is_empty() {
            out.push_str("\nNo actions taken yet.");
        } else {
            out.push_str("\nActions so far:");
            for (i, e) in self.entries.iter().enumerate() {
                let result = match e.outcome {
                    Outcome::Succeeded => "succeeded".to_owned(),
                    Outcome::Failed => format!("failed ({})", e.detail),
                    Outcome::Rejected => format!("rejected ({})", e.detail),
                };
                let screen = match e.changed {
                    Some(true) => "screen changed",
                    Some(false) => "screen did not change",
                    None => "screen not checked",
                };
                let said = if e.said.is_empty() {
                    String::new()
                } else {
                    format!(" You said: \"{}\".", e.said)
                };
                out.push_str(&format!(
                    "\n{}. {}: {result}; {screen}.{said}",
                    i + 1,
                    e.action
                ));
            }
        }
        if let Some(w) = self.warning {
            out.push_str(&format!("\nWARNING: {w}"));
        }
        out.push_str("\nWhen the request is complete, answer with done true.");
        out
    }
}

/// Compact description of one command, in the coordinates the model used.
pub fn summarise_command(cmd: &Value) -> String {
    let kind = cmd["type"].as_str().unwrap_or("?");
    let short = kind.strip_prefix("computer.").unwrap_or(kind);
    let num = |v: &Value| v.as_f64().map_or("?".to_owned(), |n| format!("{n:.0}"));
    let point = |p: &Value| format!("{},{}", num(&p["x"]), num(&p["y"]));
    match kind {
        "computer.click" | "computer.move" => format!("{short} {}", point(cmd)),
        "computer.drag" => format!("drag {} to {}", point(&cmd["from"]), point(&cmd["to"])),
        "computer.text" => {
            let text: String = cmd["text"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(30)
                .collect();
            format!("type \"{text}\"")
        }
        "computer.press" | "computer.hold" | "computer.release" => {
            format!("{short} {}", cmd["key"].as_str().unwrap_or(""))
        }
        "computer.hotkey" => {
            let keys: Vec<&str> = cmd["keys"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            format!("hotkey {}", keys.join("+"))
        }
        "computer.scroll" => format!("scroll dy={}", num(&cmd["dy"])),
        _ => short.to_owned(),
    }
}

pub fn summarise_commands(commands: &[Value]) -> String {
    if commands.is_empty() {
        return "(no commands)".into();
    }
    commands
        .iter()
        .map(summarise_command)
        .collect::<Vec<_>>()
        .join(", ")
}

/// A reply with no commands, or only drawing on the overlay, finishes the request.
pub fn implies_done(commands: &[Value]) -> bool {
    commands.iter().all(|c| {
        matches!(
            c["type"].as_str(),
            Some("computer.ink" | "annotations.clear")
        )
    })
}

/// Returns true when `say` repeats the previous reply of this request.
pub fn repeated_say(last: &mut Option<String>, say: &str) -> bool {
    let norm = say.trim().to_lowercase();
    if last.as_deref() == Some(norm.as_str()) {
        return true;
    }
    *last = Some(norm);
    false
}

/// Whether a request asks to close, minimise or otherwise dismiss a window.
pub fn is_close_request(request: &str) -> bool {
    let r = request.to_lowercase();
    ["close", "minimi", "maximi", "quit", "shut ", "exit"]
        .iter()
        .any(|w| r.contains(w))
}

/// Windows have no title bar buttons: a click near the top-right corner is a
/// search for one.
pub fn is_corner_click(cmd: &Value, width: u32, height: u32) -> bool {
    if cmd["type"] != "computer.click" {
        return false;
    }
    let (Some(x), Some(y)) = (cmd["x"].as_f64(), cmd["y"].as_f64()) else {
        return false;
    };
    x >= f64::from(width) * 0.88 && y <= f64::from(height) * 0.08
}

pub const NO_CLOSE_BUTTON: &str = "There is no close button; windows have no title bar. Use the close-window keyboard shortcut from the shortcut list.";

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn click(x: u32, y: u32) -> Value {
        json!({"type":"computer.click","x":x,"y":y})
    }

    #[test]
    fn empty_or_ink_only_replies_are_done() {
        assert!(implies_done(&[]));
        assert!(implies_done(&[json!({"type":"computer.ink","tool":"pen"})]));
        assert!(!implies_done(&[click(1, 1)]));
        assert!(!implies_done(&[
            json!({"type":"computer.ink"}),
            click(1, 1)
        ]));
    }

    #[test]
    fn identical_commands_warn_once_then_stop() {
        let mut p = Progress::new("do it");
        let sig = Value::Array(vec![click(5, 5)]).to_string();
        assert_eq!(p.guard(&sig), Guard::Ok);
        p.record("click 5,5".into(), "", Outcome::Succeeded, String::new());
        assert!(matches!(p.guard(&sig), Guard::Warn { repeated: true, .. }));
        p.record("x".into(), "", Outcome::Rejected, "same".into());
        assert_eq!(p.guard(&sig), Guard::Stop);
    }

    #[test]
    fn two_unchanged_screens_warn_and_progress_resets_the_guard() {
        let mut p = Progress::new("do it");
        for (i, x) in [1u32, 2].into_iter().enumerate() {
            assert_eq!(
                p.guard(&Value::Array(vec![click(x, x)]).to_string()),
                Guard::Ok
            );
            p.record(format!("a{i}"), "", Outcome::Succeeded, String::new());
            p.observe_frame(false);
        }
        let g = p.guard(&Value::Array(vec![click(3, 3)]).to_string());
        assert!(matches!(
            g,
            Guard::Warn {
                repeated: false,
                ..
            }
        ));
        assert!(p.render(3, 10, "100x100", None).contains("WARNING"));
        p.record("a2".into(), "", Outcome::Succeeded, String::new());
        p.observe_frame(true);
        assert_eq!(
            p.guard(&Value::Array(vec![click(4, 4)]).to_string()),
            Guard::Ok
        );
        p.record("a3".into(), "", Outcome::Succeeded, String::new());
        p.observe_frame(false);
        assert_eq!(
            p.guard(&Value::Array(vec![click(6, 6)]).to_string()),
            Guard::Ok
        );
    }

    #[test]
    fn progress_log_lists_plan_actions_results_and_screen_changes() {
        let mut p = Progress::new("User request: open it");
        p.set_plan(&["find button".to_owned(), "click it".to_owned()]);
        p.record(
            "click 100,200".into(),
            "Clicking",
            Outcome::Succeeded,
            String::new(),
        );
        p.observe_frame(true);
        p.record("press enter".into(), "", Outcome::Failed, "boom".into());
        p.observe_frame(false);
        let text = p.render(3, 25, "1000x500", Some("COORDS"));
        for needle in [
            "Screenshot is 1000x500 pixels. COORDS",
            "User request: open it",
            "Step 3 of at most 25",
            "  1. find button",
            "> 2. click it",
            "1. click 100,200: succeeded; screen changed. You said: \"Clicking\".",
            "2. press enter: failed (boom); screen did not change.",
            "done true",
        ] {
            assert!(text.contains(needle), "{needle} in\n{text}");
        }
        let first = Progress::new("r").render(1, 5, "1x1", None);
        assert!(first.contains("No actions taken yet") && first.contains("\"plan\""));
    }

    #[test]
    fn frame_comparison_ignores_noise_and_sees_changes() {
        let flat = vec![100u8; 576];
        let mut noisy = flat.clone();
        noisy[0] = 103;
        assert!(!frames_differ(&flat, &noisy));
        assert!(frames_differ(&flat, &vec![180u8; 576]));
    }

    #[test]
    fn identical_say_is_not_repeated_within_a_request() {
        let mut last = None;
        assert!(!repeated_say(&mut last, "Yes, I can hear you!"));
        assert!(repeated_say(&mut last, " yes, I can hear you! "));
        assert!(!repeated_say(&mut last, "Done"));
    }

    #[test]
    fn corner_clicks_after_a_close_request_are_flagged() {
        assert!(is_close_request("close this window"));
        assert!(!is_close_request("open the browser"));
        assert!(is_corner_click(&click(980, 10), 1000, 500));
        assert!(!is_corner_click(&click(500, 10), 1000, 500));
        assert!(!is_corner_click(&click(980, 300), 1000, 500));
    }

    #[test]
    fn commands_are_summarised_compactly() {
        let cmds = [
            click(10, 20),
            json!({"type":"computer.text","text":"hi"}),
            json!({"type":"computer.hotkey","keys":["cmd","w"]}),
        ];
        assert_eq!(
            summarise_commands(&cmds),
            "click 10,20, type \"hi\", hotkey cmd+w"
        );
    }
}
