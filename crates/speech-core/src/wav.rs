//! Reading of 16 kHz, mono, 16-bit integer wav files.

use std::path::Path;

use hound::{SampleFormat, WavReader};

/// Sampling rate accepted by [`read_wav_16k_mono`].
pub const SAMPLE_RATE: u32 = 16_000;

/// Error returned when a wav file cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum WavError {
    /// The file could not be opened or decoded as a wav file.
    #[error("failed to read wav file: {0}")]
    Read(#[from] hound::Error),
    /// The sampling rate is not 16000 Hz.
    #[error("unsupported sampling rate: {actual} Hz (expected {SAMPLE_RATE} Hz)")]
    SampleRate { actual: u32 },
    /// The wav file is not mono.
    #[error("unsupported channel count: {actual} (expected 1)")]
    Channels { actual: u16 },
    /// The samples are not 16-bit integers.
    #[error("unsupported sample format: {format:?} with {bits} bits (expected 16-bit integer)")]
    SampleFormat { format: SampleFormat, bits: u16 },
}

/// Reads a 16 kHz, mono, 16-bit integer wav file.
///
/// Each sample is converted to `f32` and divided by `32768.0`.
pub fn read_wav_16k_mono(path: impl AsRef<Path>) -> Result<Vec<f32>, WavError> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(WavError::SampleRate {
            actual: spec.sample_rate,
        });
    }
    if spec.channels != 1 {
        return Err(WavError::Channels {
            actual: spec.channels,
        });
    }
    if spec.sample_format != SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(WavError::SampleFormat {
            format: spec.sample_format,
            bits: spec.bits_per_sample,
        });
    }
    let samples = reader
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(samples)
}
