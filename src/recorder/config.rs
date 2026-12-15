//! Recording settings from the command line and the `record` table of session.json.
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::options::{Brain, Options};

pub const DEFAULT_REASK_SECS: f64 = 60.0;

/// What to do when the focused window matches the privacy denylist.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum PrivacyMode {
    /// Keep the step but drop text, commands and the screenshot.
    #[default]
    Redacted,
    /// Write nothing at all for the step.
    Skip,
}

/// The `record` table of session.json.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordConfig {
    pub enabled: bool,
    pub audio: bool,
    pub privacy: Option<PrivacyMode>,
    pub reask_secs: Option<f64>,
    /// Extra case-insensitive substrings matched against the window class and title.
    pub denylist: Vec<String>,
}

impl RecordConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.denylist.len() <= 64,
            "record.denylist holds at most 64 patterns"
        );
        for pattern in &self.denylist {
            ensure!(
                !pattern.trim().is_empty()
                    && pattern.len() <= 200
                    && !pattern.chars().any(char::is_control),
                "record.denylist patterns must be non-empty single-line text up to 200 characters"
            );
        }
        if let Some(secs) = self.reask_secs {
            ensure!(
                secs.is_finite() && secs > 0.0 && secs <= 3600.0,
                "record.reask_secs must be between 0 and 3600"
            );
        }
        Ok(())
    }
}

/// Resolved settings: command line over session.json over defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordSettings {
    pub enabled: bool,
    pub audio: bool,
    pub privacy: PrivacyMode,
    pub reask_secs: f64,
    pub extra_deny: Vec<String>,
}

impl Default for RecordSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            audio: false,
            privacy: PrivacyMode::Redacted,
            reask_secs: DEFAULT_REASK_SECS,
            extra_deny: Vec::new(),
        }
    }
}

impl RecordSettings {
    pub fn resolve(opts: &Options) -> Self {
        let cfg = &opts.config_record;
        // Only the local models are ever recorded; any other brain forces recording off.
        let enabled = (opts.record || cfg.enabled) && opts.brain == Brain::Local;
        Self {
            enabled,
            audio: enabled && (opts.record_audio || cfg.audio),
            privacy: opts.record_privacy.or(cfg.privacy).unwrap_or_default(),
            reask_secs: opts
                .record_reask_secs
                .or(cfg.reask_secs)
                .unwrap_or(DEFAULT_REASK_SECS),
            extra_deny: cfg.denylist.clone(),
        }
    }
}
