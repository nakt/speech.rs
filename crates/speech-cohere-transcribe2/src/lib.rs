//! Cohere Transcribe 2 model implementation.

pub mod config;
pub mod convert;
pub mod decoder;
pub mod encoder;
pub mod frontend;
pub mod gguf;
pub mod prompt;
pub mod testing;
pub mod tokenizer;
pub mod torch_randn;
pub mod transcriber;

pub use config::{
    ConfigError, EncoderConfig, configs_from_gguf, encoder_config_from_json, mel_config_from_json,
    split_config_from_json,
};
pub use convert::{ConvertError, Precision, convert_to_gguf};
pub use decoder::GenerationConfig;
pub use decoder::{Decoder, DecoderConfig, DecoderError, DecoderState};
pub use encoder::{Encoder, EncoderError, EncoderTrace};
pub use frontend::{FrontendError, MelConfig, MelFeatures, log_mel_spectrogram};
pub use gguf::{GgufError, GgufModel};
pub use prompt::{Language, PromptError, TranscriptMode, build_prompt};
pub use tokenizer::{Tokenizer, TokenizerError};
pub use torch_randn::{RandnError, torch_randn};
pub use transcriber::{
    ChunkTranscription, TranscribeError, TranscribeOptions, Transcriber, Transcription,
};
