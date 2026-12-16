//! Tests of building the encoder and mel settings from the JSON in the GGUF metadata.

mod common;

use serde_json::{Value, json};
use speech_cohere_transcribe2::{
    ConfigError, EncoderConfig, GgufModel, MelConfig, configs_from_gguf, encoder_config_from_json,
    mel_config_from_json,
};

/// The `config.json` of the Nano model.
const NANO_CONFIG_JSON: &str = r#"{
  "architectures": ["CohereAsrV2ForConditionalGeneration"],
  "encoder_config": {
    "model_type": "cohere_asr_v2_encoder",
    "hidden_size": 768,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "intermediate_size": 2304,
    "hidden_act": "silu",
    "attention_bias": false,
    "mlp_bias": true,
    "rms_norm_eps": 2.44140625e-10,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "convolution_bias": true,
    "conv_kernel_size": 9,
    "subsampling_factor": 8,
    "subsampling_conv_channels": 256,
    "subsampling_conv_kernel_size": 3,
    "subsampling_conv_stride": 2,
    "num_mel_bins": 128,
    "attention_output_bias": true,
    "feed_forward_residual_scale": 0.5,
    "qk_norm": true,
    "subsampling_act": "silu"
  },
  "decoder_config": {"hidden_size": 1024}
}"#;

const NANO_PROCESSOR_JSON: &str = r#"{
  "feature_extractor": {
    "feature_extractor_type": "CohereAsrFeatureExtractor",
    "feature_size": 128,
    "sampling_rate": 16000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "preemphasis": 0.97,
    "padding_value": 0.0,
    "dither": 1e-05
  },
  "subsampling_factor": 8
}"#;

fn nano_value() -> Value {
    serde_json::from_str(NANO_CONFIG_JSON).unwrap()
}

fn nano_expected() -> EncoderConfig {
    EncoderConfig {
        hidden_size: 768,
        num_hidden_layers: 24,
        num_attention_heads: 8,
        intermediate_size: 2304,
        rms_norm_eps: 2.44140625e-10,
        rope_theta: 10000.0,
        conv_kernel_size: 9,
        subsampling_factor: 8,
        subsampling_conv_channels: 256,
        subsampling_conv_kernel_size: 3,
        subsampling_conv_stride: 2,
        num_mel_bins: 128,
    }
}

fn encoder_with(edit: impl FnOnce(&mut Value)) -> Result<EncoderConfig, ConfigError> {
    let mut value = nano_value();
    edit(&mut value["encoder_config"]);
    encoder_config_from_json(&value.to_string())
}

fn unsupported(result: Result<EncoderConfig, ConfigError>, key: &str, value: &str) {
    match result {
        Err(ConfigError::Unsupported {
            key: k, value: v, ..
        }) => {
            assert_eq!(k, key);
            assert!(v.contains(value), "value `{v}` does not contain `{value}`");
        }
        other => panic!("expected Unsupported for {key}, got {other:?}"),
    }
}

#[test]
fn nano_config_matches_the_spec() {
    assert_eq!(
        encoder_config_from_json(NANO_CONFIG_JSON).unwrap(),
        nano_expected()
    );
}

#[test]
fn nano_processor_config_gives_the_default_mel_config() {
    assert_eq!(
        mel_config_from_json(NANO_PROCESSOR_JSON).unwrap(),
        MelConfig::default()
    );
}

#[test]
fn rejects_unsupported_activations_and_rope() {
    unsupported(
        encoder_with(|c| c["hidden_act"] = json!("gelu")),
        "encoder_config.hidden_act",
        "gelu",
    );
    unsupported(
        encoder_with(|c| c["subsampler_hidden_act"] = json!("relu")),
        "encoder_config.subsampler_hidden_act",
        "relu",
    );
    unsupported(
        encoder_with(|c| c["rope_parameters"]["rope_type"] = json!("yarn")),
        "encoder_config.rope_parameters.rope_type",
        "yarn",
    );
}

#[test]
fn rejects_unsupported_biases() {
    unsupported(
        encoder_with(|c| c["attention_bias"] = json!(true)),
        "encoder_config.attention_bias",
        "true",
    );
    unsupported(
        encoder_with(|c| c["mlp_bias"] = json!(false)),
        "encoder_config.mlp_bias",
        "false",
    );
    unsupported(
        encoder_with(|c| c["convolution_bias"] = json!(false)),
        "encoder_config.convolution_bias",
        "false",
    );
}

#[test]
fn rejects_unsupported_subsampling_and_sizes() {
    unsupported(
        encoder_with(|c| c["subsampling_conv_kernel_size"] = json!(5)),
        "encoder_config.subsampling_conv_kernel_size",
        "5",
    );
    unsupported(
        encoder_with(|c| c["subsampling_conv_stride"] = json!(1)),
        "encoder_config.subsampling_conv_stride",
        "1",
    );
    unsupported(
        encoder_with(|c| c["hidden_size"] = json!(770)),
        "encoder_config.hidden_size",
        "770",
    );
    unsupported(
        encoder_with(|c| c["subsampling_factor"] = json!(6)),
        "encoder_config.subsampling_factor",
        "6",
    );
}

#[test]
fn reports_the_name_of_a_missing_key() {
    for key in [
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "rms_norm_eps",
        "conv_kernel_size",
        "subsampling_factor",
        "subsampling_conv_channels",
        "subsampling_conv_kernel_size",
        "subsampling_conv_stride",
        "num_mel_bins",
        "hidden_act",
        "attention_bias",
        "mlp_bias",
        "convolution_bias",
    ] {
        match encoder_with(|c| {
            c.as_object_mut().unwrap().remove(key);
        }) {
            Err(ConfigError::MissingKey(k)) => assert_eq!(k, format!("encoder_config.{key}")),
            other => panic!("expected MissingKey for {key}, got {other:?}"),
        }
    }
    match encoder_with(|c| {
        c["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("rope_theta");
    }) {
        Err(ConfigError::MissingKey(k)) => {
            assert_eq!(k, "encoder_config.rope_parameters.rope_theta")
        }
        other => panic!("expected MissingKey, got {other:?}"),
    }
    let mut root = nano_value();
    root.as_object_mut().unwrap().remove("encoder_config");
    match encoder_config_from_json(&root.to_string()) {
        Err(ConfigError::MissingKey(k)) => assert_eq!(k, "encoder_config"),
        other => panic!("expected MissingKey, got {other:?}"),
    }
}

#[test]
fn reports_the_name_of_a_missing_mel_key() {
    for key in [
        "sampling_rate",
        "n_fft",
        "win_length",
        "hop_length",
        "feature_size",
        "preemphasis",
        "dither",
    ] {
        let mut value: Value = serde_json::from_str(NANO_PROCESSOR_JSON).unwrap();
        value["feature_extractor"]
            .as_object_mut()
            .unwrap()
            .remove(key);
        match mel_config_from_json(&value.to_string()) {
            Err(ConfigError::MissingKey(k)) => assert_eq!(k, format!("feature_extractor.{key}")),
            other => panic!("expected MissingKey for {key}, got {other:?}"),
        }
    }
}

#[test]
fn subsampler_act_defaults_to_silu_and_subsampling_act_is_ignored() {
    // `subsampler_hidden_act` is absent in the Nano file and is treated as `silu`.
    assert!(
        nano_value()["encoder_config"]
            .get("subsampler_hidden_act")
            .is_none()
    );
    assert_eq!(
        encoder_with(|c| c["subsampling_act"] = json!("gelu")).unwrap(),
        nano_expected()
    );
    assert_eq!(
        encoder_with(|c| {
            c.as_object_mut().unwrap().remove("subsampling_act");
        })
        .unwrap(),
        nano_expected()
    );
    assert_eq!(
        encoder_with(|c| c["subsampler_hidden_act"] = json!("silu")).unwrap(),
        nano_expected()
    );
}

#[test]
fn ignores_keys_the_implementation_does_not_read() {
    assert_eq!(
        encoder_with(|c| {
            c["qk_norm"] = json!(false);
            c["feed_forward_residual_scale"] = json!(1.0);
            c["attention_output_bias"] = json!(false);
        })
        .unwrap(),
        nano_expected()
    );
}

#[test]
fn rejects_invalid_json() {
    assert!(matches!(
        encoder_config_from_json("{"),
        Err(ConfigError::Json { .. })
    ));
    assert!(matches!(
        mel_config_from_json("{"),
        Err(ConfigError::Json { .. })
    ));
}

#[test]
fn rejects_a_value_of_the_wrong_type() {
    match encoder_with(|c| c["hidden_size"] = json!("768")) {
        Err(ConfigError::WrongType { key, .. }) => assert_eq!(key, "encoder_config.hidden_size"),
        other => panic!("expected WrongType, got {other:?}"),
    }
}

#[test]
fn configs_from_the_converted_gguf_match_the_spec() {
    let Some(path) = common::gguf_path() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let model = GgufModel::open(&path).unwrap();
    let (encoder, mel) = configs_from_gguf(&model).unwrap();
    assert_eq!(encoder, nano_expected());
    assert_eq!(mel, MelConfig::default());
}
