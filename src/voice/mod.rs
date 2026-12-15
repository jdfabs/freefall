//! Spoken replies: local text-to-speech with streaming playback and instant interruption.

mod tts;

pub use tts::{Speaker, TtsConfig, guess_lang, split_sentences};
