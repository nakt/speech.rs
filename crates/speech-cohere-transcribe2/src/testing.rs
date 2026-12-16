//! A small model with random weights, for tests of this crate and of the CLI.
//!
//! The model has the tensor names, the settings keys and the vocabulary of the real model but
//! small dimensions, so it can be converted to a GGUF file and loaded in a test within a
//! second. Its output text is meaningless.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;

/// Vocabulary size of the tokenizer of the real model.
const VOCAB: usize = 16384;
const MELS: usize = 128;
const ENC_HIDDEN: usize = 32;
const ENC_LAYERS: usize = 2;
const ENC_HEADS: usize = 4;
const ENC_FFN: usize = 64;
const ENC_CONV_KERNEL: usize = 9;
const SUB_CHANNELS: usize = 8;
const SUB_FACTOR: usize = 8;
const DEC_HIDDEN: usize = 32;
const DEC_LAYERS: usize = 2;
const DEC_HEADS: usize = 4;
const DEC_KV_HEADS: usize = 2;
const DEC_HEAD_DIM: usize = 8;
const DEC_FFN: usize = 64;
/// Maximum length of the decoder sequence. The random weights rarely produce the end token,
/// so a small value keeps the tests fast.
const MAX_LENGTH: usize = 16;
const WEIGHT_SCALE: f32 = 0.2;

/// A deterministic source of values in [-1, 1) (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // The top 24 bits give an exact f32 in [0, 1).
        ((z >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    }
}

struct Weights {
    rng: Rng,
    tensors: Vec<(String, Vec<usize>, Vec<u8>)>,
}

impl Weights {
    fn push(&mut self, name: &str, shape: &[usize], values: impl Iterator<Item = f32>) {
        let bytes = values.flat_map(f32::to_le_bytes).collect();
        self.tensors.push((name.to_string(), shape.to_vec(), bytes));
    }

    fn random(&mut self, name: &str, shape: &[usize]) {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count).map(|_| self.rng.next() * WEIGHT_SCALE).collect();
        self.push(name, shape, values.into_iter());
    }

    fn constant(&mut self, name: &str, shape: &[usize], value: f32) {
        let count: usize = shape.iter().product();
        self.push(name, shape, std::iter::repeat_n(value, count));
    }
}

fn encoder_weights(w: &mut Weights) {
    let (h, c, m) = (ENC_HIDDEN, SUB_CHANNELS, ENC_FFN);
    let head_dim = h / ENC_HEADS;
    let mut width = MELS;
    for _ in 0..SUB_FACTOR.trailing_zeros() {
        width = (width - 1) / 2 + 1;
    }
    for (index, shape) in [
        (0, [c, 1, 3, 3]),
        (2, [c, 1, 3, 3]),
        (3, [c, c, 1, 1]),
        (5, [c, 1, 3, 3]),
        (6, [c, c, 1, 1]),
    ] {
        w.random(&format!("encoder.pre_encode.conv.{index}.weight"), &shape);
        w.random(&format!("encoder.pre_encode.conv.{index}.bias"), &[c]);
    }
    w.random("encoder.pre_encode.out.weight", &[h, c * width]);
    w.random("encoder.pre_encode.out.bias", &[h]);
    for i in 0..ENC_LAYERS {
        let p = format!("encoder.layers.{i}");
        for norm in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ] {
            w.constant(&format!("{p}.{norm}.weight"), &[h], 1.0);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            for (name, out, input) in [("gate_proj", m, h), ("up_proj", m, h), ("down_proj", h, m)]
            {
                w.random(&format!("{p}.{ff}.{name}.weight"), &[out, input]);
                w.random(&format!("{p}.{ff}.{name}.bias"), &[out]);
            }
        }
        for name in ["linear_q", "linear_k", "linear_v", "linear_out"] {
            w.random(&format!("{p}.self_attn.{name}.weight"), &[h, h]);
        }
        w.random(&format!("{p}.self_attn.linear_out.bias"), &[h]);
        for name in ["q_norm", "k_norm"] {
            w.constant(&format!("{p}.self_attn.{name}.weight"), &[head_dim], 1.0);
        }
        w.random(&format!("{p}.conv.pointwise_conv1.weight"), &[2 * h, h, 1]);
        w.random(&format!("{p}.conv.pointwise_conv1.bias"), &[2 * h]);
        w.random(
            &format!("{p}.conv.depthwise_conv.weight"),
            &[h, 1, ENC_CONV_KERNEL],
        );
        w.random(&format!("{p}.conv.depthwise_conv.bias"), &[h]);
        w.constant(&format!("{p}.conv.batch_norm.weight"), &[h], 1.0);
        w.constant(&format!("{p}.conv.batch_norm.bias"), &[h], 0.0);
        w.constant(&format!("{p}.conv.batch_norm.running_mean"), &[h], 0.0);
        w.constant(&format!("{p}.conv.batch_norm.running_var"), &[h], 1.0);
        w.random(&format!("{p}.conv.pointwise_conv2.weight"), &[h, h, 1]);
        w.random(&format!("{p}.conv.pointwise_conv2.bias"), &[h]);
    }
    w.constant("encoder.final_norm.weight", &[h], 1.0);
}

fn decoder_weights(w: &mut Weights) {
    let h = DEC_HIDDEN;
    let q_dim = DEC_HEADS * DEC_HEAD_DIM;
    let kv_dim = DEC_KV_HEADS * DEC_HEAD_DIM;
    let prefix = "transf_decoder._decoder";
    w.random(
        &format!("{prefix}.embedding.token_embedding.weight"),
        &[VOCAB, h],
    );
    w.random(&format!("{prefix}.encoder_bridge.weight"), &[h, ENC_HIDDEN]);
    for i in 0..DEC_LAYERS {
        let p = format!("{prefix}.layers.{i}");
        for (attention, kv) in [("self_attention", kv_dim), ("cross_attention", q_dim)] {
            w.random(&format!("{p}.{attention}.q_proj.weight"), &[q_dim, h]);
            w.random(&format!("{p}.{attention}.k_proj.weight"), &[kv, h]);
            w.random(&format!("{p}.{attention}.v_proj.weight"), &[kv, h]);
            w.random(&format!("{p}.{attention}.o_proj.weight"), &[h, q_dim]);
            for norm in ["q_norm", "k_norm"] {
                w.constant(
                    &format!("{p}.{attention}.{norm}.weight"),
                    &[DEC_HEAD_DIM],
                    1.0,
                );
            }
        }
        for norm in ["self_norm", "cross_norm", "ffn_norm"] {
            w.constant(&format!("{p}.{norm}.weight"), &[h], 1.0);
        }
        w.random(&format!("{p}.ffn.gate_proj.weight"), &[DEC_FFN, h]);
        w.random(&format!("{p}.ffn.up_proj.weight"), &[DEC_FFN, h]);
        w.random(&format!("{p}.ffn.down_proj.weight"), &[h, DEC_FFN]);
    }
    w.constant(&format!("{prefix}.final_norm.weight"), &[h], 1.0);
}

fn config_json() -> serde_json::Value {
    json!({
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "float32",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": ENC_HIDDEN,
            "num_hidden_layers": ENC_LAYERS,
            "num_attention_heads": ENC_HEADS,
            "intermediate_size": ENC_FFN,
            "hidden_act": "silu",
            "attention_bias": false,
            "mlp_bias": true,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": true,
            "conv_kernel_size": ENC_CONV_KERNEL,
            "subsampling_factor": SUB_FACTOR,
            "subsampling_conv_channels": SUB_CHANNELS,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": MELS,
            "attention_output_bias": true,
            "feed_forward_residual_scale": 0.5,
            "qk_norm": true,
            "subsampling_act": "silu"
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": VOCAB,
            "hidden_size": DEC_HIDDEN,
            "num_hidden_layers": DEC_LAYERS,
            "num_attention_heads": DEC_HEADS,
            "num_key_value_heads": DEC_KV_HEADS,
            "head_dim": DEC_HEAD_DIM,
            "intermediate_size": DEC_FFN,
            "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false,
            "mlp_bias": false,
            "max_position_embeddings": 4096,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "encoder_hidden_size": ENC_HIDDEN
        },
        "vocab_size": VOCAB,
        "tie_word_embeddings": true,
        "is_encoder_decoder": true,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 13764
    })
}

fn processor_config_json() -> serde_json::Value {
    json!({
        "feature_extractor": {
            "feature_extractor_type": "CohereAsrFeatureExtractor",
            "feature_size": MELS,
            "sampling_rate": 16000,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "preemphasis": 0.97,
            "padding_value": 0.0,
            "dither": 1e-05,
            "max_audio_clip_s": 35,
            "overlap_chunk_second": 5,
            "padding_side": "right",
            "return_attention_mask": true
        },
        "processor_class": "CohereAsrV2Processor",
        "subsampling_factor": SUB_FACTOR
    })
}

fn generation_config_json() -> serde_json::Value {
    json!({
        "bos_token_id": 4,
        "decoder_start_token_id": 13764,
        "eos_token_id": 3,
        "pad_token_id": 2,
        "max_length": MAX_LENGTH
    })
}

fn write_json(path: &Path, value: &serde_json::Value) -> io::Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(value)?)
}

/// Writes a small model with random weights in the layout of the official model directory.
///
/// `dir` receives `model.safetensors` (float32), `config.json`, `processor_config.json`,
/// `generation_config.json` and a copy of `tokenizer_json`. The result can be passed to
/// [`crate::convert_to_gguf`]. The vocabulary must be the one of the real model (16384 tokens),
/// for example `fixtures/cohere-transcribe2/tokenizer.json` of the repository.
///
/// The weights are the same on every call. The model has 128 mel bins, the splitting settings
/// of the real model and a maximum decoder length of 16, and its text is meaningless.
#[doc(hidden)]
pub fn write_tiny_model(dir: &Path, tokenizer_json: &Path) -> io::Result<()> {
    let mut weights = Weights {
        rng: Rng(0x5EED_0001),
        tensors: Vec::new(),
    };
    encoder_weights(&mut weights);
    decoder_weights(&mut weights);
    let mut views: HashMap<String, TensorView> = HashMap::new();
    for (name, shape, bytes) in &weights.tensors {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes)
            .map_err(|e| io::Error::other(e.to_string()))?;
        views.insert(name.clone(), view);
    }
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))
        .map_err(|e| io::Error::other(e.to_string()))?;
    write_json(&dir.join("config.json"), &config_json())?;
    write_json(&dir.join("processor_config.json"), &processor_config_json())?;
    write_json(
        &dir.join("generation_config.json"),
        &generation_config_json(),
    )?;
    std::fs::copy(tokenizer_json, dir.join("tokenizer.json"))?;
    Ok(())
}
