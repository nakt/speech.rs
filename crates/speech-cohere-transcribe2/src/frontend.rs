//! Mel front end of Cohere Transcribe 2.
//!
//! The procedure follows the official feature extractor: dither, pre-emphasis, STFT,
//! mel filter bank, logarithm and per-feature normalization. The computation from the
//! STFT to the normalization uses `f64`, and the output is `f32`.

use std::f64::consts::PI;

use realfft::RealFftPlanner;
use thiserror::Error;

use crate::torch_randn::{RandnError, torch_randn};

/// Constant added to the mel power before the logarithm (`2^-24`).
const LOG_GUARD: f64 = 1.0 / 16_777_216.0;
/// Constant added to the standard deviation in the normalization.
const NORM_EPS: f64 = 1e-5;

/// Settings of the mel front end. `Default` holds the values of `processor_config.json`.
///
/// Agreement with the official implementation is only verified for the default values.
#[derive(Debug, Clone, PartialEq)]
pub struct MelConfig {
    /// Sampling rate in Hz.
    pub sample_rate: u32,
    /// FFT size.
    pub n_fft: usize,
    /// Length of the analysis window, at most `n_fft`.
    pub win_length: usize,
    /// Hop length in samples.
    pub hop_length: usize,
    /// Number of mel bins.
    pub n_mels: usize,
    /// Pre-emphasis coefficient.
    pub preemphasis: f32,
    /// Scale of the dither noise. Noise is not added if this is 0 or less.
    pub dither: f32,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemphasis: 0.97,
            dither: 1e-5,
        }
    }
}

impl MelConfig {
    fn validate(&self) -> Result<(), FrontendError> {
        let reason = if self.sample_rate == 0 {
            "sample_rate must be positive"
        } else if self.n_fft == 0 {
            "n_fft must be positive"
        } else if !self.n_fft.is_multiple_of(2) {
            // The padding of n_fft / 2 on each side leaves the last frame one sample short.
            "n_fft must be even"
        } else if self.win_length == 0 {
            "win_length must be positive"
        } else if self.win_length > self.n_fft {
            "win_length must not exceed n_fft"
        } else if self.hop_length == 0 {
            "hop_length must be positive"
        } else if self.n_mels == 0 {
            "n_mels must be positive"
        } else {
            return Ok(());
        };
        Err(FrontendError::InvalidConfig(reason))
    }

    /// Number of zeros added before and after the signal.
    fn signal_pad(&self) -> usize {
        self.n_fft / 2
    }

    /// Number of zeros added on each side of the window.
    fn window_pad(&self) -> usize {
        (self.n_fft - self.win_length) / 2
    }

    /// Number of FFT bins.
    fn n_freqs(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Smallest number of samples that can be processed.
    pub fn min_samples(&self) -> usize {
        2 * self.hop_length
    }
}

/// Errors from the mel front end.
#[derive(Debug, Error)]
pub enum FrontendError {
    /// The settings cannot be used.
    #[error("invalid mel config: {0}")]
    InvalidConfig(&'static str),
    /// The input has fewer than two valid frames, so the normalization is undefined.
    #[error("input too short: {samples} samples (need at least {min})")]
    TooShort { samples: usize, min: usize },
    /// The noise given from outside does not have one value per sample.
    #[error("noise length {noise} does not match the number of samples {samples}")]
    NoiseLength { noise: usize, samples: usize },
    /// The dither noise could not be generated.
    #[error(transparent)]
    Randn(#[from] RandnError),
}

/// The normalized log mel features of one chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct MelFeatures {
    /// Row-major values of shape `(valid_frames + 1, n_mels)`. The last row is all zeros.
    pub mel: Vec<f32>,
    /// Number of valid frames, `samples / hop_length` rounded down.
    pub valid_frames: usize,
}

/// Computes the normalized log mel features of one chunk, with dither noise from
/// [`torch_randn`] seeded by the number of samples (as the official implementation does).
pub fn log_mel_spectrogram(
    samples: &[f32],
    config: &MelConfig,
) -> Result<MelFeatures, FrontendError> {
    config.validate()?;
    check_length(samples.len(), config)?;
    if config.dither > 0.0 {
        let noise = torch_randn(samples.len() as u64, samples.len())?;
        compute(samples, Some(&noise), config)
    } else {
        compute(samples, None, config)
    }
}

/// Like [`log_mel_spectrogram`] but with dither noise given from outside.
///
/// `noise` must have one value per sample. It is ignored if `config.dither` is 0 or less.
#[doc(hidden)]
pub fn log_mel_spectrogram_with_noise(
    samples: &[f32],
    noise: &[f32],
    config: &MelConfig,
) -> Result<MelFeatures, FrontendError> {
    config.validate()?;
    check_length(samples.len(), config)?;
    if config.dither > 0.0 {
        if noise.len() != samples.len() {
            return Err(FrontendError::NoiseLength {
                noise: noise.len(),
                samples: samples.len(),
            });
        }
        compute(samples, Some(noise), config)
    } else {
        compute(samples, None, config)
    }
}

fn check_length(samples: usize, config: &MelConfig) -> Result<(), FrontendError> {
    if samples / config.hop_length < 2 {
        return Err(FrontendError::TooShort {
            samples,
            min: config.min_samples(),
        });
    }
    Ok(())
}

/// Symmetric Hann window of `win_length` points (`torch.hann_window(periodic=False)`).
#[doc(hidden)]
pub fn hann_window(win_length: usize) -> Vec<f32> {
    hann_window_f64(win_length)
        .into_iter()
        .map(|w| w as f32)
        .collect()
}

fn hann_window_f64(win_length: usize) -> Vec<f64> {
    if win_length == 1 {
        return vec![1.0];
    }
    let denom = (win_length - 1) as f64;
    (0..win_length)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / denom).cos())
        .collect()
}

fn hz_to_mel(hz: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let log_step = 6.4_f64.ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / log_step
    } else {
        3.0 * hz / 200.0
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let log_step = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * log_step).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Mel filter bank with the Slaney scale and Slaney area normalization.
///
/// Returns row-major values of shape `(n_mels, n_fft / 2 + 1)`.
/// The settings must be valid (see [`MelConfig`]); this is not checked here.
#[doc(hidden)]
pub fn mel_filter_bank(config: &MelConfig) -> Vec<f32> {
    let n_freqs = config.n_freqs();
    let n_mels = config.n_mels;
    let nyquist = f64::from(config.sample_rate) / 2.0;
    let mel_max = hz_to_mel(nyquist);
    let n_points = n_mels + 2;
    let points: Vec<f64> = (0..n_points)
        .map(|i| mel_to_hz(mel_max * i as f64 / (n_points - 1) as f64))
        .collect();
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| {
            if n_freqs == 1 {
                0.0
            } else {
                nyquist * k as f64 / (n_freqs - 1) as f64
            }
        })
        .collect();
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let enorm = (2.0 / (points[m + 2] - points[m])) as f32;
        for (k, &f) in freqs.iter().enumerate() {
            let down = (f - points[m]) / (points[m + 1] - points[m]);
            let up = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
            let tri = down.min(up).max(0.0) as f32;
            fb[m * n_freqs + k] = tri * enorm;
        }
    }
    fb
}

fn compute(
    samples: &[f32],
    noise: Option<&[f32]>,
    config: &MelConfig,
) -> Result<MelFeatures, FrontendError> {
    let len = samples.len();
    let hop = config.hop_length;
    let n_fft = config.n_fft;
    let n_mels = config.n_mels;
    let n_freqs = config.n_freqs();
    let valid = len / hop;
    let n_frames = valid + 1;

    // Dither in f32, then pre-emphasis in f64.
    let x: Vec<f64> = match noise {
        Some(noise) => {
            let scale = config.dither;
            samples
                .iter()
                .zip(noise)
                .map(|(&s, &n)| f64::from(s + scale * n))
                .collect()
        }
        None => samples.iter().map(|&s| f64::from(s)).collect(),
    };
    let coef = f64::from(config.preemphasis);
    let pad = config.signal_pad();
    let mut padded = vec![0.0f64; len + 2 * pad];
    padded[pad] = x[0];
    for t in 1..len {
        padded[pad + t] = x[t] - coef * x[t - 1];
    }

    // Window padded to n_fft on both sides.
    let mut window = vec![0.0f64; n_fft];
    let win_pad = config.window_pad();
    for (i, w) in hann_window_f64(config.win_length).into_iter().enumerate() {
        window[win_pad + i] = f64::from(w as f32);
    }

    let fb: Vec<f64> = mel_filter_bank(config).into_iter().map(f64::from).collect();

    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let mut power = vec![0.0f64; n_freqs];

    let mut mel = vec![0.0f64; n_frames * n_mels];
    for t in 0..n_frames {
        let frame = &padded[t * hop..t * hop + n_fft];
        for ((dst, &s), &w) in input.iter_mut().zip(frame).zip(&window) {
            *dst = s * w;
        }
        fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .expect("buffer sizes come from the planner");
        for (p, c) in power.iter_mut().zip(&spectrum) {
            let magnitude = (c.re * c.re + c.im * c.im).sqrt();
            *p = magnitude * magnitude;
        }
        let row = &mut mel[t * n_mels..(t + 1) * n_mels];
        for (m, out) in row.iter_mut().enumerate() {
            let filter = &fb[m * n_freqs..(m + 1) * n_freqs];
            let sum: f64 = filter.iter().zip(&power).map(|(f, p)| f * p).sum();
            *out = (sum + LOG_GUARD).ln();
        }
    }

    // Normalize each mel bin over the valid frames with the unbiased variance.
    let count = valid as f64;
    let mut out = vec![0.0f32; n_frames * n_mels];
    for m in 0..n_mels {
        let mean = (0..valid).map(|t| mel[t * n_mels + m]).sum::<f64>() / count;
        let var = (0..valid)
            .map(|t| {
                let d = mel[t * n_mels + m] - mean;
                d * d
            })
            .sum::<f64>()
            / (count - 1.0);
        let denom = var.sqrt() + NORM_EPS;
        for t in 0..valid {
            out[t * n_mels + m] = ((mel[t * n_mels + m] - mean) / denom) as f32;
        }
    }
    Ok(MelFeatures {
        mel: out,
        valid_frames: valid,
    })
}
