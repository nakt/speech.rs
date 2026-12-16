//! Shared types and utilities for speech.rs.

pub mod long_audio;
pub mod text_join;
mod unicode_letters;
pub mod wav;

pub use long_audio::{SplitConfig, SplitError, split_audio};
pub use text_join::{join_chunk_texts, strip_py_whitespace};
pub use wav::{WavError, read_wav_16k_mono};
