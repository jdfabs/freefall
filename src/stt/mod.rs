//! Local speech-to-text dictation: microphone -> energy VAD -> external STT command -> text.

mod silero;
mod vad;
mod wav;

use anyhow::{Context, Result, bail};
use std::{
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
};

use crate::{options::Options, wake::MicStream};
pub use silero::{SileroConfig, SileroSegmenter, SileroVad, make_segmenter};
use vad::VadConfig;
pub use vad::{UtteranceSegmenter, VadEvent};

/// Upper bound for one STT command run.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(120);
/// Utterances waiting for transcription; beyond this new ones are dropped.
const UTTERANCE_QUEUE: usize = 3;
/// Audio ignored right after resume, so the tail of freefall's own sound is not heard.
const RESUME_DISCARD_SAMPLES: usize = (vad::SAMPLE_RATE as usize) / 5;

#[derive(Clone, Debug)]
pub struct SttConfig {
    /// Program and leading arguments; the WAV path is appended.
    pub command: Vec<String>,
    pub silence_ms: u32,
    pub max_utterance_ms: u32,
}

impl SttConfig {
    pub fn from_options(opts: &Options) -> Result<Self> {
        let command = parse_command(&opts.stt_command)?;
        Ok(Self {
            command,
            silence_ms: opts.stt_silence_ms,
            max_utterance_ms: 30_000,
        })
    }
}

/// Split a command line with shell-like quoting (`"a b"`, `'a b'`, backslash escapes).
pub fn parse_command(raw: &str) -> Result<Vec<String>> {
    let Some(command) = shlex::split(raw) else {
        bail!("--stt-command has unbalanced quotes");
    };
    if command.is_empty() {
        bail!("--stt-command must not be empty");
    }
    Ok(command)
}

/// Controls a running dictation task.
pub struct DictationHandle {
    paused: Arc<AtomicBool>,
    epoch: Arc<AtomicU64>,
    speech: watch::Sender<u64>,
    tasks: Vec<JoinHandle<()>>,
}

impl DictationHandle {
    /// Stop listening while freefall is acting (its own speech or chimes);
    /// buffered audio, queued utterances and in-flight transcripts are discarded
    /// and nothing is recorded until `resume`.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    /// A counter that increments each time the user starts speaking. Unlike utterances it
    /// fires as soon as speech is confirmed, which is what barge-in needs.
    pub fn speech_starts(&self) -> watch::Receiver<u64> {
        self.speech.subscribe()
    }

    /// Stop recording and release the microphone.
    pub fn stop(self) {
        for task in &self.tasks {
            task.abort();
        }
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
    let (job_tx, mut job_rx) = mpsc::channel::<(u64, Vec<f32>)>(UTTERANCE_QUEUE);
    let paused = Arc::new(AtomicBool::new(false));
    let epoch = Arc::new(AtomicU64::new(0));

    // Transcription runs here so the capture loop below never blocks on the STT engine.
    let worker_cfg = cfg.clone();
    let worker_epoch = epoch.clone();
    let worker = tokio::spawn(async move {
        while let Some((job_epoch, utt)) = job_rx.recv().await {
            if job_epoch != worker_epoch.load(Ordering::SeqCst) {
                continue;
            }
            match transcribe(&worker_cfg, &utt).await {
                Ok(Some(text)) => {
                    if job_epoch != worker_epoch.load(Ordering::SeqCst) {
                        continue;
                    }
                    if tx.send(text).await.is_err() {
                        return;
                    }
                }
                Ok(None) => {}
                Err(e) => eprintln!("freefall: speech-to-text failed: {e:#}"),
            }
        }
    });

    let (speech, _) = watch::channel(0u64);
    let speech_tx = speech.clone();
    let flag = paused.clone();
    let cur_epoch = epoch.clone();
    let capture = tokio::spawn(async move {
        let mut seg = silero::make_segmenter(&VadConfig {
            silence_ms: cfg.silence_ms,
            max_utterance_ms: cfg.max_utterance_ms,
        });
        let mut seen = cur_epoch.load(Ordering::SeqCst);
        let mut discard = 0usize;
        let mut was_paused = false;
        while let Some(chunk) = mic.next_chunk().await {
            let now = cur_epoch.load(Ordering::SeqCst);
            if now != seen {
                seen = now;
                seg.reset();
                // Drop audio already buffered from before the pause.
                while let Ok(Some(_)) = tokio::time::timeout(Duration::ZERO, mic.next_chunk()).await
                {
                }
            }
            if flag.load(Ordering::SeqCst) {
                seg.reset();
                was_paused = true;
                continue;
            }
            if was_paused {
                was_paused = false;
                discard = RESUME_DISCARD_SAMPLES;
            }
            if discard > 0 {
                let skip = discard.min(chunk.len());
                discard -= skip;
                if skip == chunk.len() {
                    continue;
                }
                dispatch(seg.push_events(&chunk[skip..]), &job_tx, seen, &speech_tx);
                continue;
            }
            dispatch(seg.push_events(&chunk), &job_tx, seen, &speech_tx);
        }
        if let Some(utt) = seg.finish() {
            // Backpressure is fine at end of stream: nothing is left to drain.
            let _ = job_tx.send((seen, utt)).await;
        }
    });
    (
        DictationHandle {
            paused,
            epoch,
            speech,
            tasks: vec![capture, worker],
        },
        rx,
    )
}

fn dispatch(
    events: Vec<VadEvent>,
    job_tx: &mpsc::Sender<(u64, Vec<f32>)>,
    epoch: u64,
    speech: &watch::Sender<u64>,
) {
    for event in events {
        match event {
            VadEvent::SpeechStart => speech.send_modify(|n| *n += 1),
            VadEvent::Utterance(utt) => queue(job_tx, epoch, utt),
        }
    }
}

/// Hand an utterance to the transcriber without ever blocking the capture loop.
fn queue(job_tx: &mpsc::Sender<(u64, Vec<f32>)>, epoch: u64, utt: Vec<f32>) {
    if job_tx.try_send((epoch, utt)).is_err() {
        eprintln!("freefall: speech-to-text is busy, dropped an utterance");
    }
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
    if !stripped.chars().any(char::is_alphanumeric)
        || is_single_marker(stripped)
        || is_hallucination(stripped)
    {
        return None;
    }
    Some(stripped.to_owned())
}

/// Whisper marks non-speech as one whole-string span: `[BLANK_AUDIO]`, `(music)`, `*clicks*`.
fn is_single_marker(text: &str) -> bool {
    let text = text.trim_matches(|c: char| c.is_ascii_punctuation() && !"[]()*".contains(c));
    let mut chars = text.chars();
    let (Some(first), Some(last)) = (chars.next(), chars.next_back()) else {
        return false;
    };
    let close = match first {
        '[' => ']',
        '(' => ')',
        '*' => '*',
        _ => return false,
    };
    let inner = &text[first.len_utf8()..text.len() - last.len_utf8()];
    last == close && !inner.chars().any(|c| "[]()*".contains(c))
}

/// Phrases Whisper invents on silence; dropped only when they are the entire utterance.
fn is_hallucination(text: &str) -> bool {
    const PHRASES: [&str; 4] = ["thank you", "thanks for watching", "you", "bye"];
    let lowered = text
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    PHRASES.contains(&lowered.as_str())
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
        assert_eq!(clean_transcript(" [BLANK_AUDIO]. "), None);
        assert_eq!(clean_transcript("Processing 100 samples (0.01s)..."), None);
    }

    #[test]
    fn keeps_text_with_inner_brackets() {
        for text in ["[a] and [b]", "(1) x, (2) y)", "(a) b (c)", "*a* and *b*"] {
            assert_eq!(clean_transcript(text).as_deref(), Some(text), "{text}");
        }
    }

    #[test]
    fn drops_whole_utterance_hallucinations() {
        for text in [
            "Thank you.",
            "thank you",
            "Thanks for watching!",
            "You",
            "Bye.",
        ] {
            assert_eq!(clean_transcript(text), None, "{text}");
        }
        for text in ["thank you very much", "you there", "say bye"] {
            assert_eq!(clean_transcript(text).as_deref(), Some(text), "{text}");
        }
    }

    #[test]
    fn parses_quoted_commands() {
        assert_eq!(
            parse_command(r#"sh -c 'echo "a b"' --x"#).unwrap(),
            ["sh", "-c", r#"echo "a b""#, "--x"]
        );
        assert_eq!(parse_command("voxtype -q transcribe").unwrap().len(), 3);
        assert!(parse_command("  ").is_err());
        assert!(parse_command("a 'b").is_err());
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

    fn pcm(tone_ms: usize, silence_ms: usize) -> Vec<Vec<f32>> {
        let mut v: Vec<f32> = (0..16 * tone_ms)
            .map(|i| 0.3 * (i as f32 * 0.17).sin())
            .collect();
        v.extend(std::iter::repeat_n(0.0, 16 * silence_ms));
        v.chunks(1600).map(<[f32]>::to_vec).collect()
    }

    async fn feed(tx: &mpsc::Sender<Vec<f32>>, chunks: Vec<Vec<f32>>) {
        for c in chunks {
            tx.send(c).await.unwrap();
        }
    }

    #[tokio::test]
    async fn slow_transcription_does_not_block_capture() {
        let dir = tempfile::tempdir().unwrap();
        // Prints the WAV size so each utterance has a distinct, ordered transcript.
        let cfg = fake_command(dir.path(), "sleep 0.6; wc -c < \"$1\"");
        let (mic_tx, mic_rx) = mpsc::channel(2);
        let (handle, mut rx) = spawn_with(cfg, MicStream::from_receiver(mic_rx));
        let start = std::time::Instant::now();
        for ms in [400, 600, 800] {
            feed(&mic_tx, pcm(ms, 1_200)).await;
        }
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "capture stalled"
        );
        let mut sizes = Vec::new();
        for _ in 0..3 {
            let t = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            sizes.push(t.parse::<u32>().unwrap());
        }
        assert!(sizes.windows(2).all(|w| w[0] < w[1]), "{sizes:?}");
        handle.stop();
    }

    #[tokio::test]
    async fn pause_discards_audio_and_stale_transcripts() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = fake_command(dir.path(), "sleep 0.4; echo heard");
        let (mic_tx, mic_rx) = mpsc::channel(64);
        let (handle, mut rx) = spawn_with(cfg, MicStream::from_receiver(mic_rx));
        // An utterance in flight when pause() is called must not be delivered.
        feed(&mic_tx, pcm(500, 1_200)).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        handle.pause();
        // Speech while paused and just after resume is ignored.
        feed(&mic_tx, pcm(500, 1_200)).await;
        handle.resume();
        feed(&mic_tx, pcm(100, 1_200)).await;
        let quiet = tokio::time::timeout(Duration::from_millis(1_500), rx.recv()).await;
        assert!(quiet.is_err(), "unexpected transcript {quiet:?}");
        // Normal listening works again afterwards.
        feed(&mic_tx, pcm(500, 1_200)).await;
        let t = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap();
        assert_eq!(t.as_deref(), Some("heard"));
        handle.stop();
    }
}
