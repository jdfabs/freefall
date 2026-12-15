//! Outcome labelling helpers: re-ask detection, voice ratings and frame differences.
use anyhow::Result;
use image::imageops::{self, FilterType};

/// Mean absolute grayscale difference (0..1) above which the screen counts as changed.
pub const CHANGE_THRESHOLD: f32 = 0.003;
const THUMB_W: u32 = 64;
const THUMB_H: u32 = 36;

/// A request repeated or rephrased soon after one that was not rated good.
#[derive(Debug, Clone, PartialEq)]
pub struct Reask {
    pub earlier: u64,
    pub secs: f64,
}

#[derive(Debug)]
struct Previous {
    id: u64,
    t_ms: u64,
    good: bool,
}

/// Rephrase heuristic: a new request within the window of the previous one, which did not
/// get an explicit good rating, means the earlier request failed to satisfy the user.
#[derive(Debug)]
pub struct ReaskTracker {
    window_ms: u64,
    previous: Option<Previous>,
}

impl ReaskTracker {
    pub fn new(window_secs: f64) -> Self {
        Self {
            window_ms: (window_secs * 1000.0) as u64,
            previous: None,
        }
    }

    /// Registers a new request at `now_ms`; returns the re-ask it implies, if any.
    pub fn new_request(&mut self, id: u64, now_ms: u64) -> Option<Reask> {
        let reask = self.previous.as_ref().and_then(|p| {
            let elapsed = now_ms.saturating_sub(p.t_ms);
            (!p.good && elapsed <= self.window_ms).then(|| Reask {
                earlier: p.id,
                secs: (elapsed as f64 / 100.0).round() / 10.0,
            })
        });
        self.previous = Some(Previous {
            id,
            t_ms: now_ms,
            good: false,
        });
        reask
    }

    pub fn rate(&mut self, id: u64, good: bool) {
        if let Some(p) = self.previous.as_mut().filter(|p| p.id == id) {
            p.good = good;
        }
    }
}

/// Maps a short spoken or typed reply to a rating: "good", "that was wrong", ...
pub fn parse_rating(text: &str) -> Option<bool> {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() || words.len() > 4 {
        return None;
    }
    let has = |set: &[&str]| words.iter().any(|w| set.contains(w));
    match (
        has(&["wrong", "bad", "incorrect", "nope"]),
        has(&["good", "correct", "right", "perfect", "great", "thanks"]),
    ) {
        (true, false) => Some(false),
        (false, true) if !has(&["not"]) => Some(true),
        _ => None,
    }
}

/// Grayscale thumbnail used for frame comparison.
pub fn thumb(image_bytes: &[u8]) -> Result<Vec<u8>> {
    let image = image::load_from_memory(image_bytes)?.to_luma8();
    Ok(imageops::resize(&image, THUMB_W, THUMB_H, FilterType::Triangle).into_raw())
}

pub fn thumb_diff(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    sum as f32 / (a.len() as f32 * 255.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reask_within_window_unless_rated_good() {
        let mut t = ReaskTracker::new(60.0);
        assert_eq!(t.new_request(0, 1_000), None);
        let r = t.new_request(1, 21_000).unwrap();
        assert_eq!(
            r,
            Reask {
                earlier: 0,
                secs: 20.0
            }
        );
        // Outside the window.
        assert_eq!(t.new_request(2, 21_000 + 61_000), None);
        // Rated good: a following request is a new task, not a re-ask.
        t.rate(2, true);
        assert_eq!(t.new_request(3, 21_000 + 65_000), None);
        // Rating a request other than the latest changes nothing.
        t.rate(1, true);
        assert!(t.new_request(4, 21_000 + 70_000).is_some());
    }

    #[test]
    fn bad_rating_still_counts_as_reask() {
        let mut t = ReaskTracker::new(10.0);
        t.new_request(0, 0);
        t.rate(0, false);
        assert!(t.new_request(1, 5_000).is_some());
        assert!(t.new_request(2, 5_000 + 10_001).is_none());
    }

    #[test]
    fn spoken_ratings() {
        assert_eq!(parse_rating("good"), Some(true));
        assert_eq!(parse_rating("Yes, that's right!"), Some(true));
        assert_eq!(parse_rating("wrong"), Some(false));
        assert_eq!(parse_rating("that was wrong"), Some(false));
        assert_eq!(parse_rating("open the browser"), None);
        assert_eq!(parse_rating("not good"), None);
        assert_eq!(parse_rating(""), None);
    }

    #[test]
    fn frame_difference() {
        let a = vec![10u8; 64 * 36];
        let mut b = a.clone();
        assert_eq!(thumb_diff(&a, &b), 0.0);
        for v in b.iter_mut().take(64 * 18) {
            *v = 250;
        }
        assert!(thumb_diff(&a, &b) > CHANGE_THRESHOLD);
        assert_eq!(thumb_diff(&a, &[1, 2]), 1.0);
    }
}
