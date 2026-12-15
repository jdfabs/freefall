//! Best-effort denylist on the focused window. A miss is possible: titles and classes are
//! whatever the application reports, so treat this as a safety net, not a guarantee.
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{process::Command, time::timeout};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub app_class: Option<String>,
    pub title: Option<String>,
}

/// Application names matched against the window class (substring) and, as whole words,
/// against the title (web apps in a browser tab).
const APPS: &[&str] = &[
    "discord",
    "telegram",
    "slack",
    "thunderbird",
    "evolution",
    "geary",
    "mailspring",
    "kmail",
    "claws-mail",
    "protonmail",
    "proton mail",
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "lastpass",
    "dashlane",
    "enpass",
];
/// Matched against the class only: too common as a word to match in titles.
const CLASS_ONLY: &[&str] = &["signal", "mail"];
/// Matched as substrings of the title.
const TITLES: &[&str] = &[
    "private browsing",
    "private window",
    "incognito",
    "inprivate",
    "online banking",
    "internet banking",
    "bank",
    "sign in to your account",
];

#[derive(Clone, Debug)]
pub struct Denylist {
    extra: Vec<String>,
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

impl Denylist {
    pub fn new(extra: &[String]) -> Self {
        Self {
            extra: extra
                .iter()
                .map(|p| p.trim().to_lowercase())
                .filter(|p| !p.is_empty())
                .collect(),
        }
    }

    pub fn matches(&self, window: &WindowInfo) -> bool {
        let class = window.app_class.as_deref().unwrap_or("").to_lowercase();
        let title = window.title.as_deref().unwrap_or("").to_lowercase();
        let class_hit = APPS.iter().chain(CLASS_ONLY).any(|p| class.contains(p));
        let title_words = words(&title);
        let title_hit = APPS.iter().any(|app| {
            let app_words = words(app);
            title_words
                .windows(app_words.len())
                .any(|w| w == app_words.as_slice())
        }) || TITLES.iter().any(|p| title.contains(p));
        let extra_hit = self
            .extra
            .iter()
            .any(|p| class.contains(p.as_str()) || title.contains(p.as_str()));
        class_hit || title_hit || extra_hit
    }
}

/// Parses `hyprctl activewindow -j`. An empty object (no focus) gives `None`.
pub fn parse_hyprctl(json: &str) -> Option<WindowInfo> {
    let value: Value = serde_json::from_str(json).ok()?;
    let field = |name: &str| {
        value[name]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let info = WindowInfo {
        app_class: field("class"),
        title: field("title"),
    };
    (info != WindowInfo::default()).then_some(info)
}

/// The focused window on Hyprland, or `None` when `hyprctl` is missing, slow or fails.
pub async fn hyprland_window() -> Option<WindowInfo> {
    let output = timeout(
        Duration::from_millis(800),
        Command::new("hyprctl")
            .args(["activewindow", "-j"])
            .kill_on_drop(true)
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    output
        .status
        .success()
        .then(|| parse_hyprctl(&String::from_utf8_lossy(&output.stdout)))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(class: &str, title: &str) -> WindowInfo {
        WindowInfo {
            app_class: Some(class.into()),
            title: Some(title.into()),
        }
    }

    #[test]
    fn default_denylist_matches_sensitive_apps_and_titles() {
        let deny = Denylist::new(&[]);
        for (class, title) in [
            ("discord", "general"),
            ("org.signal.Signal", "Signal"),
            ("org.telegram.desktop", ""),
            ("Slack", "x"),
            ("thunderbird", "Inbox"),
            ("org.gnome.Evolution", ""),
            ("geary", ""),
            ("1password", ""),
            ("Bitwarden", ""),
            ("org.keepassxc.KeePassXC", ""),
            ("firefox", "Reddit - Mozilla Firefox (Private Browsing)"),
            ("chromium", "New Tab - Chromium (Incognito)"),
            ("msedge", "InPrivate - Edge"),
            ("firefox", "Slack | general | Team"),
            ("firefox", "My Online Banking - Firefox"),
            ("firefox", "Chase Bank: Accounts"),
        ] {
            assert!(deny.matches(&win(class, title)), "{class} / {title}");
        }
    }

    #[test]
    fn ordinary_windows_pass() {
        let deny = Denylist::new(&[]);
        for (class, title) in [
            ("kitty", "cargo test"),
            ("firefox", "Signal processing basics - Mozilla Firefox"),
            ("code", "main.rs - freefall"),
            ("org.gnome.Nautilus", "Documents"),
        ] {
            assert!(!deny.matches(&win(class, title)), "{class} / {title}");
        }
        assert!(!deny.matches(&WindowInfo::default()));
    }

    #[test]
    fn extra_patterns_match_class_or_title_case_insensitively() {
        let deny = Denylist::new(&["  Secret Notes ".into(), "".into()]);
        assert!(deny.matches(&win("x", "my SECRET notes.txt")));
        assert!(deny.matches(&win("secret notes app", "")));
        assert!(!deny.matches(&win("kitty", "ls")));
    }

    #[test]
    fn parses_hyprctl_output() {
        let w = parse_hyprctl(r#"{"class":"kitty","title":"zsh","pid":4}"#).unwrap();
        assert_eq!(w, win("kitty", "zsh"));
        assert_eq!(parse_hyprctl("{}"), None);
        assert_eq!(parse_hyprctl("not json"), None);
    }
}
