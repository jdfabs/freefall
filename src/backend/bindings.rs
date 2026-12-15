use anyhow::Result;
use serde_json::Value;

use super::{capture, keys};
use crate::{
    options::{Mode, Options},
    process::run,
};

const MAX_BYTES: usize = 16 * 1024;

pub(crate) async fn discover(opts: &Options) -> Result<String> {
    if !opts.share_hyprland_bindings()
        || opts.mode != Mode::Linux
        || capture::current_compositor() != capture::Compositor::Hyprland
    {
        return Ok(String::new());
    }
    let data = run("hyprctl", &["-j", "binds"]).await?;
    Ok(shortcuts(serde_json::from_str(&data)?))
}

fn shortcut(bind: &Value) -> Option<(u32, String)> {
    let mask = u32::try_from(bind["modmask"].as_u64()?).ok()?;
    if mask & keys::SUPER_MASK == 0
        || mask & !(keys::SUPER_MASK | 1 | 4 | 8) != 0
        || bind["submap"].as_str().is_some_and(|s| !s.is_empty())
        || ["mouse", "release", "longPress", "catch_all"]
            .iter()
            .any(|field| bind[*field] == true)
    {
        return None;
    }
    let description = bind["description"].as_str()?.trim();
    if description.is_empty() || description.len() > 100 || description.contains(char::is_control) {
        return None;
    }
    let mut name = bind["key"].as_str()?.to_ascii_lowercase();
    if name.is_empty() {
        // Keymaps that bind by keycode report no key name; workspace binds name the
        // digit in their description ("Switch to workspace 3").
        let digit = description
            .rsplit_once("workspace ")
            .map(|(_, n)| n.trim())
            .filter(|n| n.len() == 1 && n.chars().all(|c| c.is_ascii_digit()))?;
        name = digit.to_owned();
    }
    let key = match name.as_str() {
        "return" => "enter",
        other => other,
    };
    if !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        || keys::key(key).is_none()
        || keys::modifier(key).is_ok()
    {
        return None;
    }
    let mut chord = String::from("cmd");
    for (bit, modifier) in [(4, "+ctrl"), (8, "+option"), (1, "+shift")] {
        if mask & bit != 0 {
            chord.push_str(modifier);
        }
    }
    Some((
        mask.count_ones(),
        format!("{chord}+{key} = {description}\n"),
    ))
}

fn shortcuts(binds: Vec<Value>) -> String {
    let mut lines: Vec<_> = binds.iter().filter_map(shortcut).collect();
    // Keep simpler shortcuts first when the user's keymap is large.
    lines.sort_unstable();
    lines.dedup();
    let mut out = String::new();
    for (_, line) in lines {
        if out.len() + line.len() <= MAX_BYTES {
            out.push_str(&line);
        }
    }
    out
}

/// Shortcut list for small models: close, move-to-workspace and launcher binds
/// first, capped in size.
pub(crate) fn compact(shortcuts: &str, max_lines: usize, max_bytes: usize) -> String {
    let rank = |line: &str| {
        let d = line.split_once(" = ").map_or("", |(_, d)| d).to_lowercase();
        if d.contains("close") {
            0
        } else if d.contains("workspace") && (d.contains("move") || d.contains("send")) {
            1
        } else if ["apps", "launch", "menu", "terminal", "browser", "search"]
            .iter()
            .any(|w| d.contains(w))
        {
            2
        } else if d.contains("workspace") {
            3
        } else if ["full", "float", "focus", "minimi", "swap"]
            .iter()
            .any(|w| d.contains(w))
        {
            4
        } else {
            5
        }
    };
    let mut lines: Vec<&str> = shortcuts.lines().collect();
    lines.sort_by_key(|l| rank(l));
    let mut out = String::new();
    for line in lines.into_iter().take(max_lines) {
        if out.len() + line.len() + 1 > max_bytes {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_described_super_keys_in_the_default_submap_are_shared() {
        let terminal = json!({"modmask":65,"key":"Return","description":"Open terminal",
            "dispatcher":"exec","arg":"private arguments"});
        let text = shortcuts(vec![
            terminal.clone(),
            terminal,
            json!({"modmask":64,"key":"3","description":"Focus workspace 3"}),
            json!({"modmask":72,"key":"T","description":"Toggle scratchpad"}),
            json!({"modmask":64,"key":"C","description":"Picker","submap":"picker"}),
            json!({"modmask":64,"key":"X","description":"Release","release":true}),
            json!({"modmask":64,"key":"mouse_down","description":"Scroll"}),
            json!({"modmask":64,"key":"Q","arg":"private"}),
            json!({"modmask":64,"key":"P","description":"Skip\nmultiple lines"}),
            json!({"modmask":4,"key":"L","description":"App command"}),
            json!({"modmask":65,"key":"","description":"Move window to workspace 2"}),
            json!({"modmask":64,"key":"","description":"Something else"}),
        ]);
        assert_eq!(
            text,
            "cmd+3 = Focus workspace 3\ncmd+option+t = Toggle scratchpad\ncmd+shift+2 = Move window to workspace 2\ncmd+shift+enter = Open terminal\n"
        );
    }

    #[test]
    fn compact_lists_close_move_and_launch_binds_first() {
        let raw = "cmd+a = Select all\ncmd+space = Omarchy menu\ncmd+shift+3 = Move window to workspace 3\ncmd+3 = Switch to workspace 3\ncmd+w = Close window\n";
        let out = compact(raw, 3, 1000);
        assert_eq!(
            out,
            "cmd+w = Close window\ncmd+shift+3 = Move window to workspace 3\ncmd+space = Omarchy menu\n"
        );
        assert!(compact(raw, 10, 30).len() <= 30);
    }

    #[test]
    fn long_keymaps_preserve_complete_lines_and_simple_shortcuts() {
        let mut binds: Vec<_> = (0..500)
            .map(|i| json!({"modmask":77,"key":"A","description":format!("Switch to window number {i}")}))
            .collect();
        binds.push(json!({"modmask":64,"key":"1","description":"Focus workspace 1"}));
        let text = shortcuts(binds);
        assert!(text.starts_with("cmd+1 = Focus workspace 1\n"));
        assert!(text.len() <= MAX_BYTES && text.ends_with('\n'));
    }
}
