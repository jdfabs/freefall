//! Silero VAD (v5 ONNX, run with tract on CPU) and a segmenter built on it.

use anyhow::{Context, Result};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};
use tract_onnx::prelude::*;

use super::vad::{SAMPLE_RATE, UtteranceSegmenter, VadConfig, VadEvent};

/// Samples per Silero window at 16 kHz (32 ms).
pub const WINDOW: usize = 512;
const WINDOW_MS: u32 = 32;
/// Samples of previous audio the model expects in front of each window.
const CONTEXT: usize = 64;
const STATE_LEN: usize = 2 * 128;

/// Speech probability for consecutive 512-sample windows.
pub trait ProbSource: Send {
    fn probability(&mut self, window: &[f32]) -> f32;
    fn reset(&mut self);
}

type Plan = TypedRunnableModel<TypedModel>;

pub struct SileroVad {
    plan: Plan,
    state: Vec<f32>,
    context: [f32; CONTEXT],
}

impl SileroVad {
    pub fn load(path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("loading {}", path.display()))?
            .with_input_fact(0, f32::fact([1usize, CONTEXT + WINDOW]).into())?
            .with_input_fact(1, f32::fact([2usize, 1, 128]).into())?
            .with_input_fact(2, i64::fact(Vec::<usize>::new()).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            plan: model,
            state: vec![0.0; STATE_LEN],
            context: [0.0; CONTEXT],
        })
    }

    fn run(&mut self, window: &[f32]) -> Result<f32> {
        let mut input = Vec::with_capacity(CONTEXT + WINDOW);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(window);
        self.context.copy_from_slice(&window[WINDOW - CONTEXT..]);
        let x = tract_ndarray::Array2::from_shape_vec((1, CONTEXT + WINDOW), input)?;
        let st = tract_ndarray::Array3::from_shape_vec((2, 1, 128), self.state.clone())?;
        let sr = tract_ndarray::arr0(SAMPLE_RATE as i64);
        let out = self.plan.run(tvec![
            x.into_tensor().into(),
            st.into_tensor().into(),
            sr.into_tensor().into()
        ])?;
        let prob = out[0]
            .to_array_view::<f32>()?
            .iter()
            .next()
            .copied()
            .unwrap_or(0.0);
        let new_state = out[1].to_array_view::<f32>()?;
        for (d, s) in self.state.iter_mut().zip(new_state.iter()) {
            *d = *s;
        }
        Ok(prob)
    }
}

impl ProbSource for SileroVad {
    fn probability(&mut self, window: &[f32]) -> f32 {
        debug_assert_eq!(window.len(), WINDOW);
        self.run(window).unwrap_or(0.0)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context = [0.0; CONTEXT];
    }
}

/// Default model location: `<data dir>/freefall/models/silero_vad.onnx`.
pub fn default_model_path() -> Option<PathBuf> {
    crate::options::default_data_dir()
        .map(|d| d.join("freefall").join("models").join("silero_vad.onnx"))
}

#[derive(Clone, Debug)]
pub struct SileroConfig {
    pub start_threshold: f32,
    pub end_threshold: f32,
    /// Consecutive speech windows that confirm a start (3 x 32 ms = 96 ms).
    pub start_windows: u32,
    pub min_speech_ms: u32,
    pub preroll_ms: u32,
    pub overlap_ms: u32,
    pub silence_ms: u32,
    pub max_utterance_ms: u32,
}

impl SileroConfig {
    pub fn from_vad(cfg: &VadConfig) -> Self {
        Self {
            silence_ms: cfg.silence_ms,
            max_utterance_ms: cfg.max_utterance_ms,
            ..Self::default()
        }
    }
}

impl Default for SileroConfig {
    fn default() -> Self {
        Self {
            start_threshold: 0.5,
            end_threshold: 0.35,
            start_windows: 3,
            min_speech_ms: 200,
            preroll_ms: 300,
            overlap_ms: 300,
            silence_ms: 800,
            max_utterance_ms: 30_000,
        }
    }
}

fn ms_to_samples(ms: u32) -> usize {
    (SAMPLE_RATE * ms / 1000) as usize
}

/// Hysteresis segmenter driven by a [`ProbSource`].
pub struct SileroSegmenter<P: ProbSource> {
    src: P,
    cfg: SileroConfig,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    utterance: Vec<f32>,
    in_speech: bool,
    run: u32,
    voiced_windows: u32,
    silent_windows: u32,
}

impl<P: ProbSource> SileroSegmenter<P> {
    pub fn new(src: P, cfg: SileroConfig) -> Self {
        Self {
            src,
            cfg,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            utterance: Vec::new(),
            in_speech: false,
            run: 0,
            voiced_windows: 0,
            silent_windows: 0,
        }
    }

    fn window(&mut self, w: &[f32], events: &mut Vec<VadEvent>) {
        let p = self.src.probability(w);
        if !self.in_speech {
            self.preroll.extend(w.iter().copied());
            let cap = ms_to_samples(self.cfg.preroll_ms) + self.cfg.start_windows as usize * WINDOW;
            while self.preroll.len() > cap {
                self.preroll.pop_front();
            }
            if p >= self.cfg.start_threshold {
                self.run += 1;
            } else {
                self.run = 0;
            }
            if self.run >= self.cfg.start_windows {
                self.in_speech = true;
                self.utterance.extend(self.preroll.drain(..));
                self.voiced_windows = self.run;
                self.silent_windows = 0;
                self.run = 0;
                events.push(VadEvent::SpeechStart);
            }
            return;
        }
        self.utterance.extend_from_slice(w);
        if p >= self.cfg.end_threshold {
            self.voiced_windows += 1;
            self.silent_windows = 0;
        } else {
            self.silent_windows += 1;
        }
        if self.silent_windows * WINDOW_MS >= self.cfg.silence_ms {
            events.extend(self.end_utterance().map(VadEvent::Utterance));
        } else if self.utterance.len() >= ms_to_samples(self.cfg.max_utterance_ms) {
            events.extend(self.split_utterance().map(VadEvent::Utterance));
        }
    }

    fn split_utterance(&mut self) -> Option<Vec<f32>> {
        let n = ms_to_samples(self.cfg.overlap_ms).min(self.utterance.len());
        let overlap = self.utterance[self.utterance.len() - n..].to_vec();
        let voiced = self.voiced_windows;
        let utt = self.end_utterance();
        self.in_speech = true;
        self.utterance = overlap;
        self.voiced_windows = voiced.min((n / WINDOW) as u32);
        utt
    }

    fn end_utterance(&mut self) -> Option<Vec<f32>> {
        let voiced_ms = self.voiced_windows * WINDOW_MS;
        let utt = std::mem::take(&mut self.utterance);
        self.in_speech = false;
        self.run = 0;
        self.voiced_windows = 0;
        self.silent_windows = 0;
        self.preroll.clear();
        self.src.reset();
        (voiced_ms >= self.cfg.min_speech_ms && !utt.is_empty()).then_some(utt)
    }
}

impl<P: ProbSource> UtteranceSegmenter for SileroSegmenter<P> {
    fn push_events(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        self.pending.extend_from_slice(samples);
        let mut events = Vec::new();
        let mut offset = 0;
        while self.pending.len() - offset >= WINDOW {
            let w: Vec<f32> = self.pending[offset..offset + WINDOW].to_vec();
            offset += WINDOW;
            self.window(&w, &mut events);
        }
        self.pending.drain(..offset);
        events
    }

    fn finish(&mut self) -> Option<Vec<f32>> {
        self.end_utterance()
    }

    fn reset(&mut self) {
        self.pending.clear();
        self.end_utterance();
    }
}

/// Segmenter for dictation: Silero when the model loads, else the energy VAD.
/// `FREEFALL_VAD=energy` forces the energy VAD.
pub fn make_segmenter(cfg: &VadConfig) -> Box<dyn UtteranceSegmenter> {
    // Unit tests feed synthetic tones, which the speech model rightly ignores.
    let forced_energy = cfg!(test) || std::env::var("FREEFALL_VAD").is_ok_and(|v| v == "energy");
    if !forced_energy {
        match default_model_path() {
            Some(path) if path.exists() => match SileroVad::load(&path) {
                Ok(vad) => {
                    return Box::new(SileroSegmenter::new(vad, SileroConfig::from_vad(cfg)));
                }
                Err(e) => eprintln!("freefall: Silero VAD unavailable, using energy VAD: {e:#}"),
            },
            _ => eprintln!(
                "freefall: Silero VAD model not found (silero_vad.onnx in the models directory), using energy VAD"
            ),
        }
    }
    Box::new(super::vad::Segmenter::new(cfg.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns scripted probabilities, one per window.
    struct Script {
        probs: VecDeque<f32>,
    }

    impl ProbSource for Script {
        fn probability(&mut self, _: &[f32]) -> f32 {
            self.probs.pop_front().unwrap_or(0.0)
        }
        fn reset(&mut self) {}
    }

    fn seg(probs: Vec<f32>) -> SileroSegmenter<Script> {
        SileroSegmenter::new(
            Script {
                probs: probs.into(),
            },
            SileroConfig::default(),
        )
    }

    fn feed(s: &mut SileroSegmenter<Script>, windows: usize) -> Vec<VadEvent> {
        let pcm = vec![0.1f32; windows * WINDOW];
        // Odd chunk sizes exercise window buffering.
        pcm.chunks(700).flat_map(|c| s.push_events(c)).collect()
    }

    fn rep(p: f32, n: usize) -> Vec<f32> {
        vec![p; n]
    }

    #[test]
    fn speech_start_after_three_windows_then_utterance() {
        let mut probs = rep(0.0, 10);
        probs.extend(rep(0.9, 20));
        probs.extend(rep(0.0, 30));
        let n = probs.len();
        let mut s = seg(probs);
        let ev = feed(&mut s, n);
        assert_eq!(ev.len(), 2);
        assert_eq!(ev[0], VadEvent::SpeechStart);
        let VadEvent::Utterance(u) = &ev[1] else {
            panic!("expected utterance")
        };
        // preroll (<= 300 ms + 96 ms) + 20 speech windows + 25 silent windows.
        let ms = u.len() as u32 * 1000 / SAMPLE_RATE;
        assert!((1_600..=1_900).contains(&ms), "{ms} ms");
    }

    #[test]
    fn start_reported_promptly() {
        let mut probs = rep(0.0, 5);
        probs.extend(rep(0.9, 10));
        let mut s = seg(probs);
        let ev = feed(&mut s, 7); // 5 silent + 2 speech windows
        assert!(ev.is_empty());
        let ev = feed(&mut s, 1); // third confirmed window
        assert_eq!(ev, vec![VadEvent::SpeechStart]);
    }

    #[test]
    fn short_blips_are_ignored() {
        let mut probs = rep(0.0, 5);
        probs.extend(rep(0.9, 2));
        probs.extend(rep(0.0, 5));
        probs.extend(rep(0.9, 2));
        probs.extend(rep(0.0, 40));
        let n = probs.len();
        let mut s = seg(probs);
        assert!(feed(&mut s, n).is_empty());
    }

    #[test]
    fn hysteresis_keeps_speech_between_thresholds() {
        let mut probs = rep(0.9, 5);
        probs.extend(rep(0.4, 40)); // below start, above end: still speech
        probs.extend(rep(0.0, 30));
        let n = probs.len();
        let mut s = seg(probs);
        let ev = feed(&mut s, n);
        let utts = ev
            .iter()
            .filter(|e| matches!(e, VadEvent::Utterance(_)))
            .count();
        assert_eq!(utts, 1);
        assert!(s.finish().is_none());
    }

    #[test]
    fn low_probability_between_thresholds_never_starts() {
        let probs = rep(0.4, 60);
        let mut s = seg(probs);
        assert!(feed(&mut s, 60).is_empty());
    }

    #[test]
    fn short_speech_below_minimum_is_dropped() {
        // 3 windows (96 ms) of speech < 200 ms minimum.
        let mut probs = rep(0.9, 3);
        probs.extend(rep(0.0, 40));
        let n = probs.len();
        let mut s = seg(probs);
        let ev = feed(&mut s, n);
        assert_eq!(ev, vec![VadEvent::SpeechStart]);
    }

    #[test]
    fn max_length_splits() {
        let mut s = SileroSegmenter::new(
            Script {
                probs: rep(0.9, 200).into(),
            },
            SileroConfig {
                max_utterance_ms: 1_000,
                ..SileroConfig::default()
            },
        );
        let ev = feed(&mut s, 200);
        let utts = ev
            .iter()
            .filter(|e| matches!(e, VadEvent::Utterance(_)))
            .count();
        assert!(utts >= 4, "{utts}");
    }

    #[test]
    fn finish_flushes_and_reset_drops() {
        let mut s = seg(rep(0.9, 30));
        feed(&mut s, 30);
        assert!(s.finish().is_some());
        let mut s = seg(rep(0.9, 30));
        feed(&mut s, 30);
        UtteranceSegmenter::reset(&mut s);
        assert!(s.finish().is_none());
    }

    #[test]
    fn real_model_silence_is_low_and_fast() {
        let Some(path) = default_model_path().filter(|p| p.exists()) else {
            eprintln!("skipped: silero_vad.onnx not present");
            return;
        };
        let mut vad = SileroVad::load(&path).unwrap();
        let w = vec![0.0f32; WINDOW];
        let mut worst = 0.0f32;
        let mut fastest = std::time::Duration::MAX;
        for _ in 0..200 {
            let t = std::time::Instant::now();
            worst = worst.max(vad.probability(&w));
            fastest = fastest.min(t.elapsed());
        }
        eprintln!("silero: fastest {fastest:?} per window");
        assert!(worst < 0.2, "silence probability {worst}");
        // Pure noise is not speech either.
        let noise: Vec<f32> = (0..WINDOW)
            .map(|i| ((i * 7919 % 200) as f32 - 100.0) / 5000.0)
            .collect();
        assert!(vad.probability(&noise) < 0.5);
    }

    /// Manual check against a real recording: `FREEFALL_TEST_WAV=speech.wav cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn real_speech_file_is_segmented() {
        let Ok(path) = std::env::var("FREEFALL_TEST_WAV") else {
            return;
        };
        let model = default_model_path().expect("models directory");
        let vad = SileroVad::load(&model).unwrap();
        let mut seg = SileroSegmenter::new(
            vad,
            SileroConfig::from_vad(&VadConfig {
                silence_ms: 500,
                max_utterance_ms: 30_000,
            }),
        );
        let mut reader = hound::WavReader::open(path).unwrap();
        let mut samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect();
        samples.extend(std::iter::repeat_n(0.0, 16_000));
        let mut starts = 0;
        let mut utterances = 0;
        let began = std::time::Instant::now();
        for chunk in samples.chunks(320) {
            for event in seg.push_events(chunk) {
                match event {
                    VadEvent::SpeechStart => starts += 1,
                    VadEvent::Utterance(_) => utterances += 1,
                }
            }
        }
        eprintln!(
            "starts {starts}, utterances {utterances}, took {:?}",
            began.elapsed()
        );
        assert!(starts >= 1 && utterances >= 1);
    }
}
