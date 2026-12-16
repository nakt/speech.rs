//! Shared types and utilities for speech.rs.

pub mod wav;

pub use wav::{WavError, read_wav_16k_mono};
