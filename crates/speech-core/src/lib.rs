//! Shared types and utilities for speech.rs.

pub mod long_audio;
pub mod wav;

pub use long_audio::{SplitConfig, SplitError, split_audio};
pub use wav::{WavError, read_wav_16k_mono};
