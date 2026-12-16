//! Splitting of long audio into chunks at low-energy positions.
//!
//! This follows `CohereAsrFeatureExtractor._split_audio_chunks_energy` and
//! `_find_split_point_energy` of the official transformers implementation.
//! The energy is the mean of the squares in `f64`, so the order of additions of
//! the official `float32` computation is not reproduced. When the smallest and
//! the second smallest energies differ only by about the `float32` rounding
//! error, the split position can differ from the official one.

use std::ops::Range;

/// Settings of [`split_audio`].
#[derive(Debug, Clone, PartialEq)]
pub struct SplitConfig {
    /// Sampling rate of the samples in Hz.
    pub sampling_rate: u32,
    /// Maximum length of a chunk in seconds.
    pub max_audio_clip_s: f64,
    /// Length in seconds of the range, at the end of a chunk, searched for the split position.
    pub overlap_chunk_second: f64,
    /// Number of samples of the window in which the energy is measured.
    pub min_energy_window_samples: usize,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            sampling_rate: 16_000,
            max_audio_clip_s: 35.0,
            overlap_chunk_second: 5.0,
            min_energy_window_samples: 1600,
        }
    }
}

/// Error returned when [`SplitConfig`] cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum SplitError {
    /// The sampling rate is 0.
    #[error("sampling rate must not be 0")]
    ZeroSamplingRate,
    /// The energy window is 0 samples long.
    #[error("energy window must not be 0 samples")]
    ZeroWindow,
    /// A length in seconds is NaN or infinite.
    #[error("{name} must be finite (got {value})")]
    NonFiniteSeconds { name: &'static str, value: f64 },
}

/// Rounds half to even and clamps to at least 1, as `max(1, round(x))` in Python.
fn rounded_samples(seconds: f64, sampling_rate: u32) -> usize {
    let n = (seconds * f64::from(sampling_rate)).round_ties_even();
    if n < 1.0 { 1 } else { n as usize }
}

/// Returns the start of the window with the smallest mean square in `[start, end)`.
fn find_split_point(samples: &[f32], start: usize, end: usize, window: usize) -> usize {
    if end - start <= window {
        return (start + end) / 2;
    }
    let mut best = start;
    let mut best_energy = f64::INFINITY;
    let limit = (end - start) - window;
    let mut i = 0;
    while i < limit {
        let w = &samples[start + i..start + i + window];
        let energy = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / window as f64;
        if energy < best_energy {
            best_energy = energy;
            best = start + i;
        }
        i += window;
    }
    best
}

/// Splits `samples` into chunks, returning their sample ranges.
///
/// The ranges do not overlap, start at 0 and end at `samples.len()`.
pub fn split_audio(samples: &[f32], config: &SplitConfig) -> Result<Vec<Range<usize>>, SplitError> {
    if config.sampling_rate == 0 {
        return Err(SplitError::ZeroSamplingRate);
    }
    if config.min_energy_window_samples == 0 {
        return Err(SplitError::ZeroWindow);
    }
    for (name, value) in [
        ("max_audio_clip_s", config.max_audio_clip_s),
        ("overlap_chunk_second", config.overlap_chunk_second),
    ] {
        if !value.is_finite() {
            return Err(SplitError::NonFiniteSeconds { name, value });
        }
    }

    let n = samples.len();
    let sr = f64::from(config.sampling_rate);
    let early = (config.max_audio_clip_s - config.overlap_chunk_second).max(0.0);
    if n as f64 / sr <= early {
        return Ok(whole(n));
    }
    let chunk_size = rounded_samples(config.max_audio_clip_s, config.sampling_rate);
    if n <= chunk_size {
        return Ok(whole(n));
    }
    let context = rounded_samples(config.overlap_chunk_second, config.sampling_rate);

    let mut chunks = Vec::new();
    let mut idx = 0;
    loop {
        if idx + chunk_size >= n {
            if n > idx {
                chunks.push(idx..n);
            }
            break;
        }
        let search_start = idx.max((idx + chunk_size).saturating_sub(context));
        let search_end = (idx + chunk_size).min(n);
        let split = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point(
                samples,
                search_start,
                search_end,
                config.min_energy_window_samples,
            )
        };
        let split = (idx + 1).max(split.min(n));
        chunks.push(idx..split);
        idx = split;
    }
    Ok(chunks)
}

/// Returns the whole input as one chunk.
fn whole(n: usize) -> Vec<Range<usize>> {
    std::iter::once(0..n).collect()
}
