//! Local speech-to-text dictation: microphone -> energy VAD -> external STT command -> text.

mod vad;
mod wav;

use anyhow::{Context, Result, bail};
use std::{
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{sync::mpsc, task::JoinHandle};

use crate::{options::Options, wake::MicStream};
use vad::{Segmenter, VadConfig};

/// Upper bound for one STT command run.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Clone, Debug)]
pub struct SttConfig {
    /// Program and leading arguments; the WAV path is appended.
    pub command: Vec<String>,
    pub silence_ms: u32,
    pub max_utterance_ms: u32,
}

impl SttConfig {
    pub fn from_options(opts: &Options) -> Result<Self> {
        let command: Vec<String> = opts
            .stt_command
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        if command.is_empty() {
            bail!("--stt-command must not be empty");
        }
        Ok(Self {
            command,
            silence_ms: opts.stt_silence_ms,
            max_utterance_ms: 30_000,
        })
    }
}

/// Controls a running dictation task.
pub struct DictationHandle {
    paused: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

impl DictationHandle {
    /// Stop listening while freefall is acting (its own speech or chimes);
    /// buffered audio is discarded and nothing is recorded until `resume`.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::Relaxed);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::Relaxed);
    }

    /// Stop recording and release the microphone.
    pub fn stop(self) {
        self.task.abort();
    }
}

/// Start listening on the default microphone. Each recognised utterance is sent as text.
/// Must be called inside a Tokio runtime. The channel closes when dictation stops.
pub fn spawn_dictation(opts: &Options) -> Result<(DictationHandle, mpsc::Receiver<String>)> {
    let cfg = SttConfig::from_options(opts)?;
    if crate::options::executable("pacat").is_none() && cfg!(target_os = "linux") {
        bail!("Install pacat for microphone access");
    }
    let mic = MicStream::open()?;
    Ok(spawn_with(cfg, mic))
}

fn spawn_with(cfg: SttConfig, mut mic: MicStream) -> (DictationHandle, mpsc::Receiver<String>) {
    let (tx, rx) = mpsc::channel(8);
    let paused = Arc::new(AtomicBool::new(false));
    let flag = paused.clone();
    let task = tokio::spawn(async move {
        let mut seg = Segmenter::new(VadConfig {
            silence_ms: cfg.silence_ms,
            max_utterance_ms: cfg.max_utterance_ms,
        });
        while let Some(chunk) = mic.next_chunk().await {
            if flag.load(Ordering::Relaxed) {
                seg.reset();
                continue;
            }
            for utt in seg.push(&chunk) {
                match transcribe(&cfg, &utt).await {
                    Ok(Some(text)) => {
                        if tx.send(text).await.is_err() {
                            return;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("freefall: speech-to-text failed: {e:#}"),
                }
            }
        }
        if let Some(utt) = seg.finish()
            && let Ok(Some(text)) = transcribe(&cfg, &utt).await
        {
            let _ = tx.send(text).await;
        }
    });
    (DictationHandle { paused, task }, rx)
}

/// Run the STT command on one utterance; `None` when nothing meaningful was said.
async fn transcribe(cfg: &SttConfig, samples: &[f32]) -> Result<Option<String>> {
    let file = wav::write_temp(samples)?;
    let (program, args) = cfg.command.split_first().context("empty STT command")?;
    let child = crate::process::command(program)
        .args(args)
        .arg(file.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("starting STT command {program}"))?;
    let output = tokio::time::timeout(COMMAND_TIMEOUT, child.wait_with_output())
        .await
        .context("STT command timed out")??;
    if !output.status.success() {
        bail!("STT command exited with {}", output.status);
    }
    Ok(clean_transcript(&String::from_utf8_lossy(&output.stdout)))
}

/// Strip engine log lines, collapse whitespace and drop empty or noise-only results.
pub fn clean_transcript(raw: &str) -> Option<String> {
    let text = raw
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty()
                && !l.starts_with("Loading audio file")
                && !l.starts_with("Audio format:")
                && !(l.starts_with("Processing ") && l.contains(" samples"))
        })
        .collect::<Vec<_>>()
        .join(" ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let stripped = text.trim();
    // Whisper marks non-speech as [BLANK_AUDIO], (music), *clicks*, etc.
    let inner = stripped.trim_matches(|c: char| !c.is_alphanumeric() && !"[]()*".contains(c));
    let bracketed = [("[", "]"), ("(", ")"), ("*", "*")]
        .iter()
        .any(|(a, b)| inner.starts_with(a) && inner.ends_with(b) && inner.len() > 1);
    if bracketed || !stripped.chars().any(char::is_alphanumeric) {
        return None;
    }
    Some(stripped.to_owned())
}

/// `freefall --stt-test`: print each transcribed utterance until Ctrl+C.
pub async fn run_test(opts: &Options) -> Result<()> {
    let (handle, mut rx) = spawn_dictation(opts)?;
    eprintln!("freefall: listening, speak now (Ctrl+C to quit)");
    loop {
        tokio::select! {
            text = rx.recv() => match text {
                Some(text) => println!("{text}"),
                None => break,
            },
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    handle.stop();
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn fake_command(dir: &std::path::Path, body: &str) -> SttConfig {
        let path = dir.join("fake-stt.sh");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        SttConfig {
            command: vec![path.to_string_lossy().into_owned()],
            silence_ms: 800,
            max_utterance_ms: 30_000,
        }
    }

    #[test]
    fn cleans_voxtype_output() {
        let raw = "Loading audio file: \"a.wav\"\nAudio format: 16000 Hz, 1 channel(s), Int\nProcessing 22848 samples (1.43s)...\n\nFront, Center.\n";
        assert_eq!(clean_transcript(raw).as_deref(), Some("Front, Center."));
        assert_eq!(
            clean_transcript("  open   the\n browser ").as_deref(),
            Some("open the browser")
        );
    }

    #[test]
    fn drops_noise_and_empty() {
        assert_eq!(clean_transcript(""), None);
        assert_eq!(clean_transcript("\n  \n"), None);
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), None);
        assert_eq!(clean_transcript("(music)"), None);
        assert_eq!(clean_transcript("*clicks*"), None);
        assert_eq!(clean_transcript("..."), None);
        assert_eq!(clean_transcript("Processing 100 samples (0.01s)..."), None);
    }

    #[tokio::test]
    async fn runs_command_with_wav_path_and_cleans_output() {
        let dir = tempfile::tempdir().unwrap();
        // Echo noise plus a transcript that proves the WAV exists and is non-empty.
        let cfg = fake_command(
            dir.path(),
            "test -s \"$1\" && echo 'Loading audio file: x' && echo ' hello   world '",
        );
        let out = transcribe(&cfg, &[0.1; 1600]).await.unwrap();
        assert_eq!(out.as_deref(), Some("hello world"));
    }

    #[tokio::test]
    async fn noise_only_and_failures() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = fake_command(dir.path(), "echo '[BLANK_AUDIO]'");
        assert_eq!(transcribe(&cfg, &[0.1; 1600]).await.unwrap(), None);
        let cfg = fake_command(dir.path(), "exit 3");
        assert!(transcribe(&cfg, &[0.1; 1600]).await.is_err());
    }

    #[tokio::test]
    async fn temp_wav_is_deleted_after_use() {
        let dir = tempfile::tempdir().unwrap();
        let record = dir.path().join("seen");
        let cfg = fake_command(
            dir.path(),
            &format!("echo \"$1\" > {}; echo hi", record.display()),
        );
        transcribe(&cfg, &[0.1; 1600]).await.unwrap();
        let wav = std::fs::read_to_string(&record).unwrap();
        assert!(!std::path::Path::new(wav.trim()).exists());
    }
}
