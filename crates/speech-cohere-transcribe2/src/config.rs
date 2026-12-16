//! Model settings read from the metadata of a converted GGUF file.
//!
//! The encoder settings come from `encoder_config` in `config.json`, and the mel settings
//! come from `feature_extractor` in `processor_config.json`. Settings that differ from the
//! values this implementation is built for are rejected, because they would change the
//! weights that are read or the number of output frames and silently give wrong values.
//!
//! Agreement with the official implementation is only verified for the Nano settings.

use serde_json::Value;
use speech_core::SplitConfig;
use thiserror::Error;

use crate::frontend::MelConfig;
use crate::gguf::{GgufError, GgufModel, KEY_CONFIG_JSON, KEY_PROCESSOR_CONFIG_JSON};

/// Errors from building a configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read the GGUF metadata: {0}")]
    Gguf(#[from] GgufError),
    #[error("invalid JSON in {what}: {source}")]
    Json {
        what: &'static str,
        source: serde_json::Error,
    },
    #[error("key `{0}` is missing")]
    MissingKey(String),
    #[error("key `{key}` is not {expected}")]
    WrongType { key: String, expected: &'static str },
    #[error("unsupported value {value} for `{key}` (expected {expected})")]
    Unsupported {
        key: String,
        value: String,
        expected: &'static str,
    },
}

/// Encoder settings (`encoder_config` in `config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// Kernel size of the depthwise convolution in the conformer convolution module.
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub num_mel_bins: usize,
}

fn lookup<'a>(value: &'a Value, path: &str) -> Result<&'a Value, ConfigError> {
    let mut current = value;
    for part in path.split('.') {
        current = current
            .get(part)
            .ok_or_else(|| ConfigError::MissingKey(path.to_string()))?;
    }
    Ok(current)
}

fn wrong_type(path: &str, expected: &'static str) -> ConfigError {
    ConfigError::WrongType {
        key: path.to_string(),
        expected,
    }
}

fn get_usize(value: &Value, path: &str) -> Result<usize, ConfigError> {
    let n = lookup(value, path)?
        .as_u64()
        .ok_or_else(|| wrong_type(path, "a non-negative integer"))?;
    let n = usize::try_from(n).map_err(|_| wrong_type(path, "a non-negative integer"))?;
    if n == 0 {
        return Err(ConfigError::Unsupported {
            key: path.to_string(),
            value: "0".to_string(),
            expected: "a positive integer",
        });
    }
    Ok(n)
}

fn get_f64(value: &Value, path: &str) -> Result<f64, ConfigError> {
    lookup(value, path)?
        .as_f64()
        .ok_or_else(|| wrong_type(path, "a number"))
}

fn get_bool(value: &Value, path: &str) -> Result<bool, ConfigError> {
    lookup(value, path)?
        .as_bool()
        .ok_or_else(|| wrong_type(path, "a boolean"))
}

fn get_str<'a>(value: &'a Value, path: &str) -> Result<&'a str, ConfigError> {
    lookup(value, path)?
        .as_str()
        .ok_or_else(|| wrong_type(path, "a string"))
}

fn expect_str(value: &Value, path: &str, expected: &'static str) -> Result<(), ConfigError> {
    let found = get_str(value, path)?;
    if found == expected {
        Ok(())
    } else {
        Err(ConfigError::Unsupported {
            key: path.to_string(),
            value: format!("`{found}`"),
            expected,
        })
    }
}

fn expect_bool(value: &Value, path: &str, expected: bool) -> Result<(), ConfigError> {
    let found = get_bool(value, path)?;
    if found == expected {
        Ok(())
    } else {
        Err(ConfigError::Unsupported {
            key: path.to_string(),
            value: found.to_string(),
            expected: if expected { "true" } else { "false" },
        })
    }
}

fn expect_usize(
    value: &Value,
    path: &str,
    expected: usize,
    expected_text: &'static str,
) -> Result<usize, ConfigError> {
    let found = get_usize(value, path)?;
    if found == expected {
        Ok(found)
    } else {
        Err(ConfigError::Unsupported {
            key: path.to_string(),
            value: found.to_string(),
            expected: expected_text,
        })
    }
}

/// Builds the encoder settings from the text of `config.json`.
pub fn encoder_config_from_json(config_json: &str) -> Result<EncoderConfig, ConfigError> {
    let root: Value = serde_json::from_str(config_json).map_err(|source| ConfigError::Json {
        what: "config.json",
        source,
    })?;
    let section = lookup(&root, "encoder_config")?;
    let get = |key: &str| format!("encoder_config.{key}");

    expect_str(section, "hidden_act", "silu").map_err(|e| prefix(e, "encoder_config"))?;
    // The official configuration class defaults to `silu` when the key is absent.
    if section.get("subsampler_hidden_act").is_some() {
        expect_str(section, "subsampler_hidden_act", "silu")
            .map_err(|e| prefix(e, "encoder_config"))?;
    }
    expect_str(section, "rope_parameters.rope_type", "default")
        .map_err(|e| prefix(e, "encoder_config"))?;
    expect_bool(section, "attention_bias", false).map_err(|e| prefix(e, "encoder_config"))?;
    expect_bool(section, "mlp_bias", true).map_err(|e| prefix(e, "encoder_config"))?;
    expect_bool(section, "convolution_bias", true).map_err(|e| prefix(e, "encoder_config"))?;

    let read = |key: &str| get_usize(section, key).map_err(|e| prefix(e, "encoder_config"));
    let hidden_size = read("hidden_size")?;
    let num_attention_heads = read("num_attention_heads")?;
    if !hidden_size.is_multiple_of(num_attention_heads) {
        return Err(ConfigError::Unsupported {
            key: get("hidden_size"),
            value: hidden_size.to_string(),
            expected: "a multiple of `num_attention_heads`",
        });
    }
    let subsampling_factor = read("subsampling_factor")?;
    if subsampling_factor < 2 || !subsampling_factor.is_power_of_two() {
        return Err(ConfigError::Unsupported {
            key: get("subsampling_factor"),
            value: subsampling_factor.to_string(),
            expected: "a power of two of at least 2",
        });
    }
    let subsampling_conv_kernel_size =
        expect_usize(section, "subsampling_conv_kernel_size", 3, "3")
            .map_err(|e| prefix(e, "encoder_config"))?;
    let subsampling_conv_stride = expect_usize(section, "subsampling_conv_stride", 2, "2")
        .map_err(|e| prefix(e, "encoder_config"))?;

    Ok(EncoderConfig {
        hidden_size,
        num_hidden_layers: read("num_hidden_layers")?,
        num_attention_heads,
        intermediate_size: read("intermediate_size")?,
        rms_norm_eps: get_f64(section, "rms_norm_eps").map_err(|e| prefix(e, "encoder_config"))?,
        rope_theta: get_f64(section, "rope_parameters.rope_theta")
            .map_err(|e| prefix(e, "encoder_config"))?,
        conv_kernel_size: read("conv_kernel_size")?,
        subsampling_factor,
        subsampling_conv_channels: read("subsampling_conv_channels")?,
        subsampling_conv_kernel_size,
        subsampling_conv_stride,
        num_mel_bins: read("num_mel_bins")?,
    })
}

/// Adds the parent section to the key name in an error.
fn prefix(error: ConfigError, section: &str) -> ConfigError {
    match error {
        ConfigError::MissingKey(key) => ConfigError::MissingKey(format!("{section}.{key}")),
        ConfigError::WrongType { key, expected } => ConfigError::WrongType {
            key: format!("{section}.{key}"),
            expected,
        },
        ConfigError::Unsupported {
            key,
            value,
            expected,
        } => ConfigError::Unsupported {
            key: format!("{section}.{key}"),
            value,
            expected,
        },
        other => other,
    }
}

/// Builds the mel settings from the text of `processor_config.json`.
pub fn mel_config_from_json(processor_config_json: &str) -> Result<MelConfig, ConfigError> {
    let root: Value =
        serde_json::from_str(processor_config_json).map_err(|source| ConfigError::Json {
            what: "processor_config.json",
            source,
        })?;
    let section = lookup(&root, "feature_extractor")?;
    let read = |key: &str| get_usize(section, key).map_err(|e| prefix(e, "feature_extractor"));
    let float = |key: &str| get_f64(section, key).map_err(|e| prefix(e, "feature_extractor"));
    let sample_rate = u32::try_from(read("sampling_rate")?)
        .map_err(|_| wrong_type("feature_extractor.sampling_rate", "a 32-bit integer"))?;
    Ok(MelConfig {
        sample_rate,
        n_fft: read("n_fft")?,
        win_length: read("win_length")?,
        hop_length: read("hop_length")?,
        n_mels: read("feature_size")?,
        preemphasis: float("preemphasis")? as f32,
        dither: float("dither")? as f32,
    })
}

fn expect_f64(
    value: &Value,
    path: &str,
    expected: f64,
    expected_text: &'static str,
) -> Result<f64, ConfigError> {
    let found = get_f64(value, path)?;
    if found == expected {
        Ok(found)
    } else {
        Err(ConfigError::Unsupported {
            key: path.to_string(),
            value: found.to_string(),
            expected: expected_text,
        })
    }
}

/// Builds the settings for splitting long audio from the text of `processor_config.json`.
///
/// Only the Nano values are accepted (a sampling rate of 16000, chunks of at most 35 seconds,
/// and a search range of 5 seconds at the end of a chunk), because agreement with the official
/// implementation is not verified for other values. The energy window is the default of
/// [`SplitConfig`].
pub fn split_config_from_json(processor_config_json: &str) -> Result<SplitConfig, ConfigError> {
    let root: Value =
        serde_json::from_str(processor_config_json).map_err(|source| ConfigError::Json {
            what: "processor_config.json",
            source,
        })?;
    let section = lookup(&root, "feature_extractor")?;
    let in_section = |e| prefix(e, "feature_extractor");
    let sampling_rate =
        expect_usize(section, "sampling_rate", 16_000, "16000").map_err(in_section)?;
    let max_audio_clip_s =
        expect_f64(section, "max_audio_clip_s", 35.0, "35").map_err(in_section)?;
    let overlap_chunk_second =
        expect_f64(section, "overlap_chunk_second", 5.0, "5").map_err(in_section)?;
    Ok(SplitConfig {
        sampling_rate: sampling_rate as u32,
        max_audio_clip_s,
        overlap_chunk_second,
        ..SplitConfig::default()
    })
}

/// Builds the encoder settings and the mel settings from the metadata of a GGUF file.
pub fn configs_from_gguf(model: &GgufModel) -> Result<(EncoderConfig, MelConfig), ConfigError> {
    let encoder = encoder_config_from_json(model.string(KEY_CONFIG_JSON)?)?;
    let mel = mel_config_from_json(model.string(KEY_PROCESSOR_CONFIG_JSON)?)?;
    Ok((encoder, mel))
}
