//! Streaming text-to-speech through the local voice server.
//!
//! The server (`scripts/voice/server.py`) answers `POST /tts` with raw signed 16-bit mono PCM,
//! sent sentence by sentence. The bytes are piped straight into a playback process, so the first
//! sentence is audible before the rest is synthesised. `stop` kills the player, which silences
//! the output immediately.

use anyhow::{Context, Result};
use serde_json::json;
use std::{
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{
    io::AsyncWriteExt,
    process::{Child, ChildStdin},
    sync::{Notify, mpsc, watch},
    task::JoinHandle,
};

use crate::options::Options;

/// Sample rate of the PCM the server sends, unless the response header says otherwise.
const DEFAULT_RATE: u32 = 24_000;
/// How long a synthesis request may take before it is abandoned.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Replies waiting to be spoken; beyond this the oldest queued text is dropped.
const QUEUE: usize = 8;

#[derive(Clone, Debug)]
pub struct TtsConfig {
    pub url: String,
    pub voice: Option<String>,
    /// `en-us`, `pt-br`, or `None` to guess from the text.
    pub lang: Option<String>,
    pub speed: f32,
    /// Playback program and arguments; it receives raw PCM on stdin, `{rate}` is substituted.
    pub player: Vec<String>,
    pub verbose: bool,
}

impl TtsConfig {
    pub fn from_options(opts: &Options) -> Self {
        Self {
            url: opts.voice_url.trim_end_matches('/').to_string(),
            voice: opts.voice_name.clone(),
            lang: opts.voice_lang.clone(),
            speed: opts.voice_speed,
            player: default_player(),
            verbose: opts.voice_debug,
        }
    }
}

pub fn default_player() -> Vec<String> {
    [
        "pacat",
        "--playback",
        "--raw",
        "--format=s16le",
        "--channels=1",
        "--rate={rate}",
        "--latency-msec=60",
        "--client-name=freefall-voice",
        "--stream-name=reply",
    ]
    .map(String::from)
    .to_vec()
}

struct Job {
    text: String,
    generation: u64,
}

/// Speaks text through the voice server. Cheap to clone.
#[derive(Clone)]
pub struct Speaker {
    jobs: mpsc::Sender<Job>,
    generation: Arc<AtomicU64>,
    cancel: Arc<Notify>,
    pending: Arc<watch::Sender<usize>>,
    playing: Arc<AtomicBool>,
    worker: Arc<JoinHandle<()>>,
}

impl Speaker {
    /// Must be called inside a Tokio runtime.
    pub fn new(cfg: TtsConfig) -> Self {
        let (jobs, mut rx) = mpsc::channel::<Job>(QUEUE);
        let generation = Arc::new(AtomicU64::new(0));
        let cancel = Arc::new(Notify::new());
        let (pending, _) = watch::channel(0usize);
        let pending = Arc::new(pending);
        let playing = Arc::new(AtomicBool::new(false));
        let (g, c, p, pl) = (
            generation.clone(),
            cancel.clone(),
            pending.clone(),
            playing.clone(),
        );
        let worker = tokio::spawn(async move {
            let http = reqwest::Client::new();
            while let Some(job) = rx.recv().await {
                if job.generation == g.load(Ordering::SeqCst) {
                    pl.store(true, Ordering::SeqCst);
                    if let Err(e) = speak_one(&cfg, &http, &job, &g, &c).await {
                        eprintln!("freefall: text-to-speech failed: {e:#}");
                    }
                }
                p.send_modify(|n| *n = n.saturating_sub(1));
                if *p.borrow() == 0 {
                    pl.store(false, Ordering::SeqCst);
                }
            }
        });
        Self {
            jobs,
            generation,
            cancel,
            pending,
            playing,
            worker: Arc::new(worker),
        }
    }

    /// Queue text to be spoken after anything already queued.
    pub fn speak(&self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.pending.send_modify(|n| *n += 1);
        self.playing.store(true, Ordering::SeqCst);
        let job = Job {
            text: text.to_string(),
            generation: self.generation.load(Ordering::SeqCst),
        };
        if self.jobs.try_send(job).is_err() {
            eprintln!("freefall: speech queue is full, dropped a reply");
            self.pending.send_modify(|n| *n = n.saturating_sub(1));
        }
    }

    /// Silence the current speech and discard everything queued.
    pub fn stop(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cancel.notify_waiters();
    }

    /// True while speech is queued or audible.
    pub fn is_speaking(&self) -> bool {
        self.playing.load(Ordering::SeqCst)
    }

    /// Resolve once nothing is queued or playing.
    pub async fn wait_idle(&self) {
        let mut rx = self.pending.subscribe();
        while *rx.borrow_and_update() != 0 {
            if rx.changed().await.is_err() {
                return;
            }
        }
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        if Arc::strong_count(&self.worker) == 1 {
            self.worker.abort();
        }
    }
}

async fn speak_one(
    cfg: &TtsConfig,
    http: &reqwest::Client,
    job: &Job,
    generation: &AtomicU64,
    cancel: &Notify,
) -> Result<()> {
    let stopped = || generation.load(Ordering::SeqCst) != job.generation;
    // Register interest before the first await so a stop racing the request is not lost.
    let cancelled = cancel.notified();
    tokio::pin!(cancelled);
    cancelled.as_mut().enable();
    if stopped() {
        return Ok(());
    }
    let started = Instant::now();
    let lang = cfg
        .lang
        .clone()
        .unwrap_or_else(|| guess_lang(&job.text).into());
    let mut body = json!({"text": job.text, "lang": lang, "speed": cfg.speed});
    if let Some(voice) = &cfg.voice {
        body["voice"] = json!(voice);
    }
    let request = http
        .post(format!("{}/tts", cfg.url))
        .timeout(REQUEST_TIMEOUT)
        .json(&body)
        .send();
    let mut resp = tokio::select! {
        _ = &mut cancelled => return Ok(()),
        r = request => r.context("contacting the voice server")?,
    };
    if !resp.status().is_success() {
        anyhow::bail!("voice server answered {}", resp.status());
    }
    let rate = resp
        .headers()
        .get("x-sample-rate")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_RATE);
    let mut player: Option<(Child, Option<ChildStdin>)> = None;
    let mut first = true;
    let result = async {
        loop {
            let chunk = tokio::select! {
                _ = &mut cancelled => return Ok(()),
                c = resp.chunk() => c.context("reading synthesised audio")?,
            };
            let Some(chunk) = chunk else { break };
            if stopped() {
                return Ok(());
            }
            if player.is_none() {
                let (child, stdin) = start_player(&cfg.player, rate)?;
                player = Some((child, Some(stdin)));
            }
            let stdin = player.as_mut().and_then(|p| p.1.as_mut()).unwrap();
            tokio::select! {
                _ = &mut cancelled => return Ok(()),
                w = stdin.write_all(&chunk) => w.context("writing to the audio player")?,
            }
            if first {
                first = false;
                if cfg.verbose {
                    eprintln!(
                        "freefall: voice first audio {} ms after the reply",
                        started.elapsed().as_millis()
                    );
                }
            }
        }
        // Let the player drain what is buffered, unless a stop arrives first.
        if let Some((child, stdin)) = player.as_mut() {
            drop(stdin.take());
            tokio::select! {
                _ = &mut cancelled => {}
                _ = child.wait() => {}
            }
        }
        Ok(())
    }
    .await;
    if let Some((mut child, stdin)) = player {
        drop(stdin);
        // A finished player exits by itself; a cancelled one is killed so audio stops now.
        if stopped() || result.is_err() {
            child.kill().await.ok();
        }
        child.wait().await.ok();
    }
    result
}

fn start_player(player: &[String], rate: u32) -> Result<(Child, ChildStdin)> {
    let (program, args) = player.split_first().context("empty voice player command")?;
    let mut child = crate::process::command(program)
        .args(args.iter().map(|a| a.replace("{rate}", &rate.to_string())))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting audio player {program}"))?;
    let stdin = child.stdin.take().context("audio player has no stdin")?;
    Ok((child, stdin))
}

/// Guess `pt-br` or `en-us` from the text; the voice server picks a matching voice.
pub fn guess_lang(text: &str) -> &'static str {
    const PT: &[&str] = &[
        "não", "nao", "você", "voce", "uma", "está", "esta", "são", "então", "entao", "para",
        "com", "isso", "obrigado", "obrigada", "olá", "ola", "tudo", "bem", "foi", "vou", "ok",
        "aqui", "agora", "pronto", "feito", "abri", "abrindo", "fechei", "clicar", "clique",
        "como", "mais", "muito", "que", "ele", "ela", "dos", "das", "pelo", "pela", "seu", "sua",
    ];
    const EN: &[&str] = &[
        "the", "and", "you", "this", "that", "with", "for", "what", "is", "are", "i", "it", "to",
        "of", "in", "on", "done", "opening", "clicked", "here", "now", "sure", "okay",
    ];
    let lower = text.to_lowercase();
    let mut pt = lower.chars().filter(|c| "ãõçáéíóúâêô".contains(*c)).count() * 2;
    let mut en = 0;
    for word in lower.split(|c: char| !c.is_alphabetic()) {
        if PT.contains(&word) && !EN.contains(&word) {
            pt += 1;
        }
        if EN.contains(&word) {
            en += 1;
        }
    }
    if pt > en { "pt-br" } else { "en-us" }
}

/// Split a reply into sentence-sized pieces so playback can begin early.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        let end =
            matches!(c, '.' | '!' | '?' | '\n') && chars.peek().is_none_or(|n| n.is_whitespace());
        if end && cur.trim().chars().count() > 1 {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{io::AsyncReadExt, net::TcpListener};

    /// Minimal HTTP server: reads one request, then streams `chunks` with `gap` between them.
    async fn fake_server(chunks: Vec<Vec<u8>>, gap: Duration) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                let chunks = chunks.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let _ = sock.read(&mut buf).await;
                    let head = "HTTP/1.1 200 OK\r\nx-sample-rate: 24000\r\ntransfer-encoding: chunked\r\n\r\n";
                    if sock.write_all(head.as_bytes()).await.is_err() {
                        return;
                    }
                    for c in chunks {
                        let frame = [format!("{:x}\r\n", c.len()).as_bytes(), &c, b"\r\n"].concat();
                        if sock.write_all(&frame).await.is_err() {
                            return;
                        }
                        tokio::time::sleep(gap).await;
                    }
                    let _ = sock.write_all(b"0\r\n\r\n").await;
                });
            }
        });
        format!("http://{addr}")
    }

    fn cfg(url: String, out: &std::path::Path) -> TtsConfig {
        TtsConfig {
            url,
            voice: None,
            lang: None,
            speed: 1.0,
            player: vec!["sh".into(), "-c".into(), format!("cat > {}", out.display())],
            verbose: false,
        }
    }

    #[tokio::test]
    async fn streams_audio_to_the_player() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("pcm");
        let url = fake_server(vec![vec![1; 100], vec![2; 50]], Duration::ZERO).await;
        let speaker = Speaker::new(cfg(url, &out));
        speaker.speak("hello there");
        assert!(speaker.is_speaking());
        tokio::time::timeout(Duration::from_secs(5), speaker.wait_idle())
            .await
            .unwrap();
        assert_eq!(std::fs::read(&out).unwrap().len(), 150);
        assert!(!speaker.is_speaking());
    }

    #[tokio::test]
    async fn stop_interrupts_playback_and_clears_the_queue() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("pcm");
        let url = fake_server(vec![vec![0; 10]; 200], Duration::from_millis(50)).await;
        let speaker = Speaker::new(cfg(url, &out));
        speaker.speak("a long reply");
        speaker.speak("and another");
        tokio::time::sleep(Duration::from_millis(300)).await;
        let began = Instant::now();
        speaker.stop();
        tokio::time::timeout(Duration::from_secs(2), speaker.wait_idle())
            .await
            .unwrap();
        assert!(began.elapsed() < Duration::from_millis(500));
        let len = std::fs::read(&out).unwrap().len();
        assert!(len > 0 && len < 2000, "played {len} bytes");
        assert!(!speaker.is_speaking());
        // Speech is accepted again after a stop (and can be stopped again).
        speaker.speak("next");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(speaker.is_speaking());
        speaker.stop();
        tokio::time::timeout(Duration::from_secs(2), speaker.wait_idle())
            .await
            .unwrap();
    }

    #[test]
    fn guesses_language() {
        assert_eq!(guess_lang("Pronto, abri o navegador para você."), "pt-br");
        assert_eq!(guess_lang("Done, I opened the browser."), "en-us");
        assert_eq!(guess_lang("Okay"), "en-us");
    }

    #[test]
    fn splits_sentences() {
        assert_eq!(
            split_sentences("Hi there. It is 3.5 now! Ready?"),
            vec!["Hi there.", "It is 3.5 now!", "Ready?"]
        );
        assert_eq!(split_sentences("no end"), vec!["no end"]);
    }
}
