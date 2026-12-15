//! Energy-based voice activity detection that cuts a sample stream into utterances.

use std::collections::VecDeque;

pub const SAMPLE_RATE: u32 = 16_000;
/// Analysis frame length (20 ms).
pub const FRAME_SAMPLES: usize = 320;
const FRAME_MS: u32 = 20;
/// Absolute RMS floor for speech; the adaptive threshold never drops below it.
const MIN_THRESHOLD: f32 = 0.012;
/// Speech must exceed the tracked noise floor by this factor.
const NOISE_FACTOR: f32 = 3.0;
/// Audio kept from before speech onset so first phonemes are not clipped.
const PREROLL_MS: u32 = 300;
/// Utterances with less voiced audio than this are discarded as clicks.
const MIN_SPEECH_MS: u32 = 160;
/// Audio repeated at the start of the next utterance when the max length cuts speech.
const OVERLAP_MS: u32 = 300;

#[derive(Clone, Debug)]
pub struct VadConfig {
    pub silence_ms: u32,
    pub max_utterance_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            silence_ms: 800,
            max_utterance_ms: 30_000,
        }
    }
}

/// Event reported by a segmenter while audio is pushed.
#[derive(Clone, Debug, PartialEq)]
pub enum VadEvent {
    /// Speech was confirmed (early signal, e.g. for barge-in).
    SpeechStart,
    /// A complete utterance (16 kHz mono samples).
    Utterance(Vec<f32>),
}

/// Common interface of the energy and Silero segmenters.
pub trait UtteranceSegmenter: Send {
    /// Feed samples; returns the events produced by this input, in order.
    fn push_events(&mut self, samples: &[f32]) -> Vec<VadEvent>;
    /// Feed samples; returns only the completed utterances.
    fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.push_events(samples)
            .into_iter()
            .filter_map(|e| match e {
                VadEvent::Utterance(u) => Some(u),
                VadEvent::SpeechStart => None,
            })
            .collect()
    }
    /// Flush a trailing utterance at end of stream.
    fn finish(&mut self) -> Option<Vec<f32>>;
    /// Drop any partial utterance.
    fn reset(&mut self);
}

/// Voiced frames after which the energy segmenter reports `SpeechStart` (120 ms).
const START_FRAMES: u32 = 6;

pub struct Segmenter {
    announced: bool,
    cfg: VadConfig,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    utterance: Vec<f32>,
    in_speech: bool,
    voiced_frames: u32,
    silent_frames: u32,
    noise_floor: f32,
}

fn rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt()
}

impl Segmenter {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            announced: false,
            cfg,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            utterance: Vec::new(),
            in_speech: false,
            voiced_frames: 0,
            silent_frames: 0,
            noise_floor: 0.0,
        }
    }

    /// Drop any partial utterance (used when listening is paused).
    pub fn reset(&mut self) {
        self.pending.clear();
        self.preroll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.announced = false;
        self.voiced_frames = 0;
        self.silent_frames = 0;
    }

    /// Feed samples; returns speech-start and utterance events in order.
    pub fn push_events(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        self.pending.extend_from_slice(samples);
        let mut done = Vec::new();
        let mut offset = 0;
        while self.pending.len() - offset >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending[offset..offset + FRAME_SAMPLES].to_vec();
            offset += FRAME_SAMPLES;
            let utt = self.frame(&frame);
            if self.in_speech && !self.announced && self.voiced_frames >= START_FRAMES {
                self.announced = true;
                done.push(VadEvent::SpeechStart);
            }
            if let Some(utt) = utt {
                done.push(VadEvent::Utterance(utt));
            }
        }
        self.pending.drain(..offset);
        done
    }

    /// Flush a trailing utterance at end of stream.
    pub fn finish(&mut self) -> Option<Vec<f32>> {
        self.end_utterance()
    }

    fn frame(&mut self, frame: &[f32]) -> Option<Vec<f32>> {
        let level = rms(frame);
        let threshold = (self.noise_floor * NOISE_FACTOR).max(MIN_THRESHOLD);
        let voiced = level > threshold;
        if !self.in_speech {
            if voiced {
                self.in_speech = true;
                self.utterance.extend(self.preroll.drain(..));
                self.utterance.extend_from_slice(frame);
                self.voiced_frames = 1;
                self.silent_frames = 0;
            } else {
                self.noise_floor = if self.noise_floor == 0.0 {
                    level
                } else {
                    self.noise_floor * 0.95 + level * 0.05
                };
                self.preroll.extend(frame.iter().copied());
                let cap = (SAMPLE_RATE * PREROLL_MS / 1000) as usize;
                while self.preroll.len() > cap {
                    self.preroll.pop_front();
                }
            }
            return None;
        }
        self.utterance.extend_from_slice(frame);
        if voiced {
            self.voiced_frames += 1;
            self.silent_frames = 0;
        } else {
            self.silent_frames += 1;
        }
        let too_long =
            self.utterance.len() as u32 / (SAMPLE_RATE / 1000) >= self.cfg.max_utterance_ms;
        if self.silent_frames * FRAME_MS >= self.cfg.silence_ms {
            return self.end_utterance();
        }
        if too_long {
            return self.split_utterance();
        }
        None
    }

    /// Cut a continuous utterance at the length limit, carrying the last
    /// `OVERLAP_MS` into the next one so a word on the boundary is not lost.
    fn split_utterance(&mut self) -> Option<Vec<f32>> {
        let overlap_len = ((SAMPLE_RATE * OVERLAP_MS / 1000) as usize).min(self.utterance.len());
        let overlap = self.utterance[self.utterance.len() - overlap_len..].to_vec();
        let voiced = self.voiced_frames;
        let utt = self.end_utterance();
        self.in_speech = true;
        self.announced = true;
        self.utterance = overlap;
        self.voiced_frames = voiced.min(overlap_len as u32 / FRAME_SAMPLES as u32);
        utt
    }

    fn end_utterance(&mut self) -> Option<Vec<f32>> {
        let voiced_ms = self.voiced_frames * FRAME_MS;
        let utt = std::mem::take(&mut self.utterance);
        self.in_speech = false;
        self.announced = false;
        self.voiced_frames = 0;
        self.silent_frames = 0;
        self.preroll.clear();
        (voiced_ms >= MIN_SPEECH_MS && !utt.is_empty()).then_some(utt)
    }
}

impl UtteranceSegmenter for Segmenter {
    fn push_events(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        Segmenter::push_events(self, samples)
    }
    fn finish(&mut self) -> Option<Vec<f32>> {
        Segmenter::finish(self)
    }
    fn reset(&mut self) {
        Segmenter::reset(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silence(ms: u32) -> Vec<f32> {
        vec![0.0; (SAMPLE_RATE * ms / 1000) as usize]
    }

    fn tone(ms: u32) -> Vec<f32> {
        (0..(SAMPLE_RATE * ms / 1000) as usize)
            .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / SAMPLE_RATE as f32).sin())
            .collect()
    }

    fn run(seg: &mut Segmenter, pcm: &[f32]) -> Vec<Vec<f32>> {
        // Feed in odd-sized chunks to exercise frame buffering.
        pcm.chunks(1_234).flat_map(|c| seg.push(c)).collect()
    }

    #[test]
    fn segments_tone_between_silence() {
        let mut seg = Segmenter::new(VadConfig::default());
        let mut pcm = silence(500);
        pcm.extend(tone(1_000));
        pcm.extend(silence(1_500));
        let out = run(&mut seg, &pcm);
        assert_eq!(out.len(), 1);
        let ms = out[0].len() as u32 * 1000 / SAMPLE_RATE;
        assert!((1_000..=2_300).contains(&ms), "utterance {ms} ms");
        assert!(seg.finish().is_none());
    }

    #[test]
    fn short_pause_does_not_split() {
        let mut seg = Segmenter::new(VadConfig::default());
        let mut pcm = tone(500);
        pcm.extend(silence(400));
        pcm.extend(tone(500));
        pcm.extend(silence(1_000));
        assert_eq!(run(&mut seg, &pcm).len(), 1);
    }

    #[test]
    fn long_pause_splits_in_two() {
        let mut seg = Segmenter::new(VadConfig {
            silence_ms: 400,
            ..VadConfig::default()
        });
        let mut pcm = tone(500);
        pcm.extend(silence(1_000));
        pcm.extend(tone(500));
        pcm.extend(silence(1_000));
        assert_eq!(run(&mut seg, &pcm).len(), 2);
    }

    #[test]
    fn pure_silence_and_clicks_yield_nothing() {
        let mut seg = Segmenter::new(VadConfig::default());
        let mut pcm = silence(2_000);
        pcm.extend(tone(40));
        pcm.extend(silence(2_000));
        assert!(run(&mut seg, &pcm).is_empty());
        assert!(seg.finish().is_none());
    }

    #[test]
    fn caps_utterance_length() {
        let mut seg = Segmenter::new(VadConfig {
            silence_ms: 800,
            max_utterance_ms: 2_000,
        });
        let out = run(&mut seg, &tone(5_000));
        assert!(!out.is_empty());
        assert!(
            out.iter()
                .all(|u| u.len() as u32 * 1000 / SAMPLE_RATE <= 2_100)
        );
    }

    #[test]
    fn max_length_split_carries_overlap() {
        let mut seg = Segmenter::new(VadConfig {
            silence_ms: 800,
            max_utterance_ms: 2_000,
        });
        // A ramp makes the repeated audio identifiable.
        let pcm: Vec<f32> = tone(5_000)
            .iter()
            .enumerate()
            .map(|(i, s)| s * (1.0 + i as f32 * 1e-6))
            .collect();
        let out = run(&mut seg, &pcm);
        assert!(out.len() >= 2);
        let n = (SAMPLE_RATE * OVERLAP_MS / 1000) as usize;
        assert_eq!(out[0][out[0].len() - n..], out[1][..n]);
    }

    #[test]
    fn finish_flushes_trailing_speech() {
        let mut seg = Segmenter::new(VadConfig::default());
        assert!(run(&mut seg, &tone(600)).is_empty());
        assert!(seg.finish().is_some());
    }
}
