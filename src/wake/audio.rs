//! Cross-platform 16 kHz mono microphone stream and local earcon chimes for wake-word mode.
use std::f32::consts::PI;

use anyhow::{Context, Result};
use tokio::sync::mpsc;

use super::fbank::SAMPLE_RATE;

/// 1600 samples = 100 ms of 16 kHz mono audio.
pub const MIC_CHUNK_SAMPLES: usize = 1_600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chime {
    /// Short rising two-tone cue when the wake word triggers.
    Wake,
    /// Brief high confirmation ping when Skydive connects (`session.created`).
    Ready,
    /// Short falling two-tone cue when the stop phrase ends the session.
    Stop,
}

fn synthesize_chime(chime: Chime, rate: u32) -> Vec<i16> {
    let notes: &[(f32, u32)] = match chime {
        Chime::Wake => &[(587.33, 85), (880.0, 115)], // D5 -> A5
        Chime::Ready => &[(1046.5, 90)],              // C6
        Chime::Stop => &[(659.25, 85), (440.0, 130)], // E5 -> A4
    };
    let mut out = Vec::new();
    let amplitude = 0.16f32;
    for &(freq, ms) in notes {
        let len = (rate as usize * ms as usize) / 1000;
        let fade = (len / 5).max(1);
        for i in 0..len {
            let env = if i < fade {
                i as f32 / fade as f32
            } else if i + fade >= len {
                (len - 1 - i) as f32 / fade as f32
            } else {
                1.0
            };
            let phase = 2.0 * PI * freq * i as f32 / rate as f32;
            let sample = (phase.sin() * amplitude * env * f32::from(i16::MAX))
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            out.push(sample);
        }
    }
    out
}

/// Play a brief non-blocking local chime. Errors are logged and ignored so
/// audio output issues never disrupt wake-word detection or session control.
pub fn play_chime(chime: Chime) {
    tokio::spawn(async move {
        if let Err(e) = play_chime_inner(chime).await {
            eprintln!("[WAKE] Chime playback skipped: {e:#}");
        }
    });
}

#[cfg(not(windows))]
async fn play_chime_inner(chime: Chime) -> Result<()> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    let rate = 24_000u32;
    let samples = synthesize_chime(chime, rate);
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }

    let mut proc = crate::process::command("pacat")
        .args([
            "--playback",
            "--raw",
            "--format=s16le",
            "--channels=1",
            &format!("--rate={rate}"),
            "--latency-msec=60",
            "--client-name=freefall-wake-chime",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("starting pacat for wake chime")?;

    if let Some(mut stdin) = proc.stdin.take() {
        let _ = stdin.write_all(&bytes).await;
        let _ = stdin.shutdown().await;
    }
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), proc.wait()).await;
    Ok(())
}

#[cfg(windows)]
async fn play_chime_inner(chime: Chime) -> Result<()> {
    tokio::task::spawn_blocking(move || windows_audio::play_chime_blocking(chime))
        .await
        .context("Windows wake chime thread panicked")?
}

/// 16 kHz mono microphone capture stream yielding `Vec<f32>` chunks in `[-1.0, 1.0]`.
pub struct MicStream {
    rx: mpsc::Receiver<Vec<f32>>,
    #[cfg(not(windows))]
    _task: tokio::task::JoinHandle<()>,
    #[cfg(windows)]
    _stop: std::sync::mpsc::Sender<()>,
}

impl MicStream {
    #[cfg(not(windows))]
    pub fn open() -> Result<Self> {
        use std::process::Stdio;
        use tokio::io::AsyncReadExt;

        let mut child = crate::process::command("pacat")
            .args([
                "--record",
                "--raw",
                "--format=s16le",
                &format!("--rate={SAMPLE_RATE}"),
                "--channels=1",
                "--latency-msec=80",
                "--client-name=freefall-wake",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("starting pacat for wake-word microphone")?;
        let mut stdout = child
            .stdout
            .take()
            .context("Missing pacat stdout for wake-word microphone")?;

        let (tx, rx) = mpsc::channel::<Vec<f32>>(16);
        let task = tokio::spawn(async move {
            let _child = child; // kill_on_drop cleans up pacat when dropped
            let mut raw = vec![0u8; MIC_CHUNK_SAMPLES * 2];
            loop {
                if stdout.read_exact(&mut raw).await.is_err() {
                    break;
                }
                let samples: Vec<f32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
                    .collect();
                if tx.send(samples).await.is_err() {
                    break;
                }
            }
        });
        Ok(Self { rx, _task: task })
    }

    #[cfg(windows)]
    pub fn open() -> Result<Self> {
        windows_audio::open_mic()
    }

    /// A stream fed from a channel instead of a microphone, for offline tests.
    #[cfg(all(test, not(windows)))]
    pub fn from_receiver(rx: mpsc::Receiver<Vec<f32>>) -> Self {
        Self {
            rx,
            _task: tokio::spawn(async {}),
        }
    }

    pub async fn next_chunk(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }
}

#[cfg(not(windows))]
impl Drop for MicStream {
    fn drop(&mut self) {
        self._task.abort();
    }
}

#[cfg(windows)]
mod windows_audio {
    use std::{
        collections::VecDeque,
        sync::{Arc, Mutex as StdMutex, mpsc as std_mpsc},
        thread,
        time::Duration,
    };

    use anyhow::{Context, Result, anyhow};
    use cpal::{
        FromSample, Sample, SampleFormat, StreamConfig,
        traits::{DeviceTrait, HostTrait, StreamTrait},
    };
    use tokio::sync::mpsc;

    use super::{Chime, MIC_CHUNK_SAMPLES, MicStream, SAMPLE_RATE, synthesize_chime};

    struct LinearResampler {
        step: f64,
        pos: f64,
        prev: f32,
        initialized: bool,
    }

    impl LinearResampler {
        fn new(in_rate: u32, out_rate: u32) -> Self {
            Self {
                step: f64::from(in_rate) / f64::from(out_rate),
                pos: 0.0,
                prev: 0.0,
                initialized: false,
            }
        }

        fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
            if input.is_empty() {
                return;
            }
            if (self.step - 1.0).abs() < 1e-6 {
                out.extend_from_slice(input);
                return;
            }
            if !self.initialized {
                self.prev = input[0];
                self.initialized = true;
            }
            let n = input.len() as f64;
            while self.pos < n {
                let idx = self.pos.floor() as isize;
                let frac = (self.pos - idx as f64) as f32;
                let s0 = if idx <= 0 {
                    self.prev
                } else {
                    input[(idx - 1) as usize]
                };
                let s1 = input[idx.clamp(0, input.len() as isize - 1) as usize];
                out.push(s0 + (s1 - s0) * frac);
                self.pos += self.step;
            }
            self.pos -= n;
            self.prev = *input.last().unwrap();
        }
    }

    fn mix_to_mono_f32<T>(data: &[T], channels: usize, out: &mut Vec<f32>)
    where
        T: Sample,
        f32: FromSample<T>,
    {
        out.clear();
        let ch = channels.max(1);
        for frame in data.chunks(ch) {
            let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
            out.push((sum / frame.len() as f32).clamp(-1.0, 1.0));
        }
    }

    pub fn open_mic() -> Result<MicStream> {
        let (tx, rx) = mpsc::channel::<Vec<f32>>(16);
        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<()>>(1);
        let (stop_tx, stop_rx) = std_mpsc::channel::<()>();

        thread::Builder::new()
            .name("wake-wasapi-mic".into())
            .spawn(move || {
                let init = || -> Result<cpal::Stream> {
                    let host = cpal::default_host();
                    let device = host
                        .default_input_device()
                        .context("No default Windows microphone found")?;
                    let supported = device
                        .default_input_config()
                        .context("Reading default Windows microphone config")?;
                    let channels = usize::from(supported.channels());
                    let in_rate = supported.sample_rate();
                    let sample_format = supported.sample_format();
                    let config: StreamConfig = supported.into();

                    struct State {
                        resampler: LinearResampler,
                        resampled: Vec<f32>,
                        pending: Vec<f32>,
                    }
                    let state = Arc::new(StdMutex::new(State {
                        resampler: LinearResampler::new(in_rate, SAMPLE_RATE),
                        resampled: Vec::new(),
                        pending: Vec::new(),
                    }));
                    let tx_cb = tx.clone();
                    let err_fn = |err| {
                        eprintln!("[WAKE] WASAPI mic error: {err}");
                    };

                    let push_mono = move |mono: &[f32], state: &StdMutex<State>| {
                        let Ok(mut guard) = state.lock() else {
                            return;
                        };
                        let State {
                            resampler,
                            resampled,
                            pending,
                        } = &mut *guard;
                        resampled.clear();
                        resampler.push(mono, resampled);
                        pending.extend_from_slice(resampled);
                        while pending.len() >= MIC_CHUNK_SAMPLES {
                            let chunk: Vec<f32> = pending.drain(..MIC_CHUNK_SAMPLES).collect();
                            let _ = tx_cb.try_send(chunk);
                        }
                    };

                    let stream = match sample_format {
                        SampleFormat::F32 => {
                            let state = state.clone();
                            device.build_input_stream(
                                config,
                                move |data: &[f32], _| {
                                    let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                                    mix_to_mono_f32(data, channels, &mut mono);
                                    push_mono(&mono, &state);
                                },
                                err_fn,
                                None,
                            )
                        }
                        SampleFormat::I16 => {
                            let state = state.clone();
                            device.build_input_stream(
                                config,
                                move |data: &[i16], _| {
                                    let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                                    mix_to_mono_f32(data, channels, &mut mono);
                                    push_mono(&mono, &state);
                                },
                                err_fn,
                                None,
                            )
                        }
                        SampleFormat::U16 => {
                            let state = state.clone();
                            device.build_input_stream(
                                config,
                                move |data: &[u16], _| {
                                    let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                                    mix_to_mono_f32(data, channels, &mut mono);
                                    push_mono(&mono, &state);
                                },
                                err_fn,
                                None,
                            )
                        }
                        other => {
                            return Err(anyhow!(
                                "Unsupported WASAPI input sample format: {other:?}"
                            ));
                        }
                    }
                    .context("Opening Windows microphone for wake-word")?;
                    stream
                        .play()
                        .context("Starting Windows wake-word microphone")?;
                    Ok(stream)
                };

                match init() {
                    Ok(_stream) => {
                        let _ = ready_tx.send(Ok(()));
                        let _ = stop_rx.recv();
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            })
            .context("Spawning Windows wake-word microphone thread")?;

        ready_rx
            .recv()
            .context("Windows wake-word microphone thread exited unexpectedly")??;
        Ok(MicStream { rx, _stop: stop_tx })
    }

    pub fn play_chime_blocking(chime: Chime) -> Result<()> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("No default Windows audio output device")?;
        let supported = device
            .default_output_config()
            .context("Reading default Windows speaker config")?;
        let channels = usize::from(supported.channels()).max(1);
        let out_rate = supported.sample_rate();
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();

        let mono = synthesize_chime(chime, out_rate);
        let duration_ms = ((mono.len() as u64 * 1000) / u64::from(out_rate)).max(50);
        let mut expanded = VecDeque::with_capacity(mono.len() * channels);
        for s in mono {
            for _ in 0..channels {
                expanded.push_back(s);
            }
        }
        let queue = Arc::new(StdMutex::new(expanded));
        let err_fn = |_| {};

        fn fill<T: Sample + FromSample<i16>>(out: &mut [T], q: &StdMutex<VecDeque<i16>>) {
            let mut guard = q.lock().ok();
            for slot in out.iter_mut() {
                let sample = guard.as_mut().and_then(|d| d.pop_front()).unwrap_or(0);
                *slot = T::from_sample(sample);
            }
        }

        let stream = match sample_format {
            SampleFormat::F32 => {
                let q = queue.clone();
                device.build_output_stream(
                    config,
                    move |data: &mut [f32], _| fill(data, &q),
                    err_fn,
                    None,
                )
            }
            SampleFormat::I16 => {
                let q = queue.clone();
                device.build_output_stream(
                    config,
                    move |data: &mut [i16], _| fill(data, &q),
                    err_fn,
                    None,
                )
            }
            SampleFormat::U16 => {
                let q = queue.clone();
                device.build_output_stream(
                    config,
                    move |data: &mut [u16], _| fill(data, &q),
                    err_fn,
                    None,
                )
            }
            other => {
                return Err(anyhow!(
                    "Unsupported WASAPI output sample format: {other:?}"
                ));
            }
        }
        .context("Opening Windows chime speaker stream")?;
        stream.play().context("Playing Windows wake chime")?;
        thread::sleep(Duration::from_millis(duration_ms + 80));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chimes_synthesize_nonempty_bounded_pcm() {
        for chime in [Chime::Wake, Chime::Ready, Chime::Stop] {
            let samples = synthesize_chime(chime, 24_000);
            assert!(samples.len() > 1500);
            assert!(samples.iter().any(|&s| s.abs() > 1000));
            assert!(samples.iter().all(|&s| s.abs() <= 10_000));
        }
    }
}
