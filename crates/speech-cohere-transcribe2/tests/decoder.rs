mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use candle_core::{Device, Tensor};
use safetensors::{Dtype, SafeTensors};
use speech_cohere_transcribe2::gguf::{KEY_CONFIG_JSON, KEY_TOKENIZER_JSON};
use speech_cohere_transcribe2::{
    Decoder, DecoderConfig, DecoderError, Encoder, GenerationConfig, GgufModel, Language,
    Precision, Tokenizer, TranscriptMode, build_prompt, configs_from_gguf, convert_to_gguf,
    log_mel_spectrogram,
};

const AUDIOS: [&str; 3] = ["ja_verbatim_short", "en_clean_short", "ja_verbatim_long"];
const MODEL_SUBDIR: &str = "models/cohere-transcribe-2.0-nano/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/gguf/model-f32.gguf";
const MAX_TOLERANCE: f32 = 2e-4;
const MEAN_TOLERANCE: f64 = 1e-5;
const PREFIX: &str = "transf_decoder._decoder.";
const Q8_MODEL_SUBDIR: &str = "models/cohere-transcribe-2.0-nano/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/gguf/model-q8_0.gguf";

const NANO_CONFIG: &str = r#"{
  "decoder_config": {
    "model_type": "cohere_asr_v2_decoder",
    "vocab_size": 16384,
    "hidden_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 3072,
    "hidden_act": "silu",
    "rms_norm_eps": 2.44140625e-10,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "attention_bias": false,
    "mlp_bias": false,
    "max_position_embeddings": 4096,
    "encoder_hidden_size": 768
  }
}"#;

type ConfigEdit = Box<dyn FnOnce(&mut serde_json::Value)>;

fn config_with(edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut v: serde_json::Value = serde_json::from_str(NANO_CONFIG).unwrap();
    edit(&mut v["decoder_config"]);
    v.to_string()
}

// ---- configuration ----

#[test]
fn reads_the_nano_config() {
    let c = DecoderConfig::from_config_json(NANO_CONFIG).unwrap();
    assert_eq!(c.vocab_size, 16384);
    assert_eq!(c.hidden_size, 1024);
    assert_eq!(c.num_hidden_layers, 4);
    assert_eq!(c.num_attention_heads, 8);
    assert_eq!(c.num_key_value_heads, 4);
    assert_eq!(c.head_dim, 128);
    assert_eq!(c.intermediate_size, 3072);
    assert_eq!(c.rms_norm_eps, 2.44140625e-10);
    assert_eq!(c.rope_theta, 10000.0);
}

#[test]
fn rejects_unsupported_config_values() {
    let cases: Vec<(&str, ConfigEdit)> = vec![
        ("hidden_act", Box::new(|d| d["hidden_act"] = "gelu".into())),
        (
            "rope_type",
            Box::new(|d| d["rope_parameters"]["rope_type"] = "linear".into()),
        ),
        (
            "attention_bias",
            Box::new(|d| d["attention_bias"] = true.into()),
        ),
        ("mlp_bias", Box::new(|d| d["mlp_bias"] = true.into())),
        (
            "heads not divisible",
            Box::new(|d| d["num_key_value_heads"] = 3.into()),
        ),
    ];
    for (name, edit) in cases {
        let err = DecoderConfig::from_config_json(&config_with(edit)).unwrap_err();
        assert!(
            matches!(err, DecoderError::UnsupportedConfig { .. }),
            "{name}: {err}"
        );
    }
}

#[test]
fn rejects_missing_config_keys() {
    let keys = [
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "hidden_act",
        "rms_norm_eps",
        "rope_parameters",
        "attention_bias",
        "mlp_bias",
    ];
    for key in keys {
        let json = config_with(|d| {
            d.as_object_mut().unwrap().remove(key);
        });
        let err = DecoderConfig::from_config_json(&json).unwrap_err();
        assert!(
            matches!(err, DecoderError::MissingConfigKey(_)),
            "{key}: {err}"
        );
    }
    for key in ["rope_type", "rope_theta"] {
        let json = config_with(|d| {
            d["rope_parameters"].as_object_mut().unwrap().remove(key);
        });
        let err = DecoderConfig::from_config_json(&json).unwrap_err();
        assert!(
            matches!(err, DecoderError::MissingConfigKey(_)),
            "{key}: {err}"
        );
    }
    let err = DecoderConfig::from_config_json("{}").unwrap_err();
    assert!(matches!(err, DecoderError::MissingConfigKey(_)));
    let err = DecoderConfig::from_config_json("not json").unwrap_err();
    assert!(matches!(err, DecoderError::Json(_)));
}

// ---- small random decoder ----

struct Lcg(u64);

impl Lcg {
    /// Uniform in [-0.5, 0.5).
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn tensor(&mut self, shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| self.next()).collect();
        Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap()
    }
}

fn small_config() -> DecoderConfig {
    DecoderConfig {
        vocab_size: 32,
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        intermediate_size: 24,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
    }
}

fn small_weights(c: &DecoderConfig, seed: u64) -> HashMap<String, Tensor> {
    let mut rng = Lcg(seed);
    let (h, hd) = (c.hidden_size, c.head_dim);
    let q_dim = c.num_attention_heads * hd;
    let kv_dim = c.num_key_value_heads * hd;
    let mut w = HashMap::new();
    let mut put = |name: String, t: Tensor| {
        w.insert(name, t);
    };
    let ones = |n: usize| Tensor::ones(n, candle_core::DType::F32, &Device::Cpu).unwrap();
    put(
        format!("{PREFIX}embedding.token_embedding.weight"),
        rng.tensor(&[c.vocab_size, h]),
    );
    put(format!("{PREFIX}final_norm.weight"), ones(h));
    for i in 0..c.num_hidden_layers {
        let p = format!("{PREFIX}layers.{i}.");
        for (name, kv) in [("self_attention", kv_dim), ("cross_attention", q_dim)] {
            put(format!("{p}{name}.q_proj.weight"), rng.tensor(&[q_dim, h]));
            put(format!("{p}{name}.k_proj.weight"), rng.tensor(&[kv, h]));
            put(format!("{p}{name}.v_proj.weight"), rng.tensor(&[kv, h]));
            put(format!("{p}{name}.o_proj.weight"), rng.tensor(&[h, q_dim]));
            put(format!("{p}{name}.q_norm.weight"), ones(hd));
            put(format!("{p}{name}.k_norm.weight"), ones(hd));
        }
        for n in ["self_norm", "cross_norm", "ffn_norm"] {
            put(format!("{p}{n}.weight"), ones(h));
        }
        let f = c.intermediate_size;
        put(format!("{p}ffn.gate_proj.weight"), rng.tensor(&[f, h]));
        put(format!("{p}ffn.up_proj.weight"), rng.tensor(&[f, h]));
        put(format!("{p}ffn.down_proj.weight"), rng.tensor(&[h, f]));
    }
    w
}

fn small_decoder(seed: u64) -> Decoder {
    let c = small_config();
    let w = small_weights(&c, seed);
    Decoder::from_tensors(c, |name| w.get(name).cloned()).unwrap()
}

fn rows(t: &Tensor) -> Vec<Vec<f32>> {
    t.to_vec2::<f32>().unwrap()
}

#[test]
fn kv_cache_matches_feeding_all_tokens_at_once() {
    let decoder = small_decoder(1);
    let encoder = Lcg(2).tensor(&[7, 16]);
    let tokens: [u32; 8] = [3, 17, 0, 31, 9, 9, 22, 5];

    let mut all = decoder.start(&encoder).unwrap();
    let at_once = rows(&decoder.forward(&mut all, &tokens).unwrap());
    assert_eq!(at_once.len(), 8);
    assert_eq!(at_once[0].len(), 32);

    let mut one = decoder.start(&encoder).unwrap();
    let mut stepwise = Vec::new();
    for t in tokens {
        stepwise.extend(rows(&decoder.forward(&mut one, &[t]).unwrap()));
    }
    assert_eq!(one.cached_tokens(), 8);

    let max_abs = at_once.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    let max_diff = at_once
        .iter()
        .flatten()
        .zip(stepwise.iter().flatten())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_diff <= max_abs * 1e-5,
        "max diff {max_diff} vs max |logit| {max_abs}"
    );

    // A prompt followed by single tokens (the production path) also agrees.
    let mut mixed = decoder.start(&encoder).unwrap();
    let mut out = rows(&decoder.forward(&mut mixed, &tokens[..3]).unwrap());
    for t in &tokens[3..] {
        out.extend(rows(&decoder.forward(&mut mixed, &[*t]).unwrap()));
    }
    let max_diff = out
        .iter()
        .flatten()
        .zip(at_once.iter().flatten())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_diff <= max_abs * 1e-5, "mixed path diff {max_diff}");
}

#[test]
fn logits_depend_on_the_encoder_output_and_the_position() {
    let decoder = small_decoder(1);
    let mut a = decoder.start(&Lcg(2).tensor(&[7, 16])).unwrap();
    let mut b = decoder.start(&Lcg(3).tensor(&[7, 16])).unwrap();
    let la = rows(&decoder.forward(&mut a, &[4, 4]).unwrap());
    let lb = rows(&decoder.forward(&mut b, &[4, 4]).unwrap());
    assert_ne!(la[0], lb[0]);
    assert_ne!(la[0], la[1]);
}

#[test]
fn rejects_bad_encoder_output_and_token_ids() {
    let decoder = small_decoder(1);
    let empty = Tensor::zeros((0, 16), candle_core::DType::F32, &Device::Cpu).unwrap();
    assert!(matches!(
        decoder.start(&empty),
        Err(DecoderError::EncoderOutputShape { .. })
    ));
    let wrong_width = Lcg(2).tensor(&[5, 15]);
    assert!(matches!(
        decoder.start(&wrong_width),
        Err(DecoderError::EncoderOutputShape { .. })
    ));
    let three_dim = Lcg(2).tensor(&[1, 5, 16]);
    assert!(matches!(
        decoder.start(&three_dim),
        Err(DecoderError::EncoderOutputShape { .. })
    ));

    let mut state = decoder.start(&Lcg(2).tensor(&[5, 16])).unwrap();
    assert!(matches!(
        decoder.forward(&mut state, &[1, 32]),
        Err(DecoderError::TokenOutOfRange {
            id: 32,
            vocab_size: 32
        })
    ));
    assert_eq!(state.cached_tokens(), 0);
    assert!(matches!(
        decoder.forward(&mut state, &[]),
        Err(DecoderError::EmptyTokens)
    ));
}

#[test]
fn rejects_missing_and_misshapen_tensors() {
    let c = small_config();
    let mut w = small_weights(&c, 1);
    let name = format!("{PREFIX}layers.1.ffn.up_proj.weight");
    let removed = w.remove(&name).unwrap();
    let err = Decoder::from_tensors(c.clone(), |n| w.get(n).cloned())
        .err()
        .unwrap();
    assert!(
        matches!(err, DecoderError::MissingTensor(ref n) if *n == name),
        "{err}"
    );

    w.insert(name.clone(), removed.narrow(0, 0, 23).unwrap());
    let err = Decoder::from_tensors(c, |n| w.get(n).cloned())
        .err()
        .unwrap();
    assert!(matches!(err, DecoderError::TensorShape { .. }), "{err}");
}

// ---- greedy generation with the small random decoder ----

#[test]
fn generation_stops_at_the_maximum_length() {
    let decoder = small_decoder(1);
    let encoder = Lcg(2).tensor(&[7, 16]);
    let prompt: [u32; 3] = [1, 2, 3];
    // 32 is outside the vocabulary, so no generated token can be the end token.
    let out = decoder
        .generate(&encoder, &prompt, prompt.len() + 3, 32)
        .unwrap();
    assert_eq!(out.len(), 3);
    assert!(out.iter().all(|&t| t < 32));
}

#[test]
fn generation_stops_after_the_end_token_and_keeps_it() {
    let encoder = Lcg(2).tensor(&[7, 16]);
    let prompt: [u32; 3] = [1, 2, 3];
    let max_length = prompt.len() + 12;
    for seed in 1..200u64 {
        let decoder = small_decoder(seed);
        let full = decoder.generate(&encoder, &prompt, max_length, 32).unwrap();
        assert_eq!(full.len(), 12);
        // An id whose first occurrence is at index k - 1 (k >= 2).
        let Some(k) = (2..=12usize).find(|&k| !full[..k - 1].contains(&full[k - 1])) else {
            continue;
        };
        let eos = full[k - 1];
        let out = decoder
            .generate(&encoder, &prompt, max_length, eos)
            .unwrap();
        assert_eq!(out.len(), k, "seed {seed}");
        assert_eq!(out.last(), Some(&eos));
        assert_eq!(out[..], full[..k]);
        return;
    }
    panic!("no weight seed produced a new id after the first token");
}

#[test]
fn generation_rejects_empty_and_too_long_prompts() {
    let decoder = small_decoder(1);
    let encoder = Lcg(2).tensor(&[7, 16]);
    assert!(matches!(
        decoder.generate(&encoder, &[], 10, 3),
        Err(DecoderError::EmptyPrompt)
    ));
    assert!(matches!(
        decoder.generate(&encoder, &[1, 2, 3], 3, 3),
        Err(DecoderError::PromptTooLong {
            prompt_len: 3,
            max_length: 3
        })
    ));
    assert!(matches!(
        decoder.generate(&encoder, &[1, 2, 3], 2, 3),
        Err(DecoderError::PromptTooLong { .. })
    ));
}

#[test]
fn reads_the_generation_config() {
    let c = GenerationConfig::from_json(
        r#"{"max_length": 512, "eos_token_id": 3, "decoder_start_token_id": 13764, "pad_token_id": 2}"#,
    )
    .unwrap();
    assert_eq!(
        c,
        GenerationConfig {
            max_length: 512,
            eos_token_id: 3,
            decoder_start_token_id: 13764
        }
    );
    for key in ["max_length", "eos_token_id", "decoder_start_token_id"] {
        let mut v: serde_json::Value = serde_json::from_str(
            r#"{"max_length": 512, "eos_token_id": 3, "decoder_start_token_id": 13764}"#,
        )
        .unwrap();
        v.as_object_mut().unwrap().remove(key);
        let err = GenerationConfig::from_json(&v.to_string()).unwrap_err();
        assert!(
            matches!(err, DecoderError::MissingGenerationKey(ref k) if k == key),
            "{key}: {err}"
        );
    }
    assert!(matches!(
        GenerationConfig::from_json("nope"),
        Err(DecoderError::GenerationJson(_))
    ));
    assert!(matches!(
        GenerationConfig::from_json(
            r#"{"max_length": "x", "eos_token_id": 3, "decoder_start_token_id": 1}"#
        ),
        Err(DecoderError::InvalidGenerationKey { .. })
    ));
}

// ---- official reference (needs the GGUF and the large reference data) ----

fn home_dir() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map(PathBuf::from)
}

fn gguf_path() -> Option<PathBuf> {
    let base = match std::env::var_os("SPEECH_RS_DATA_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => home_dir()?.join(".cache/speech-rs"),
    };
    let path = base.join(MODEL_SUBDIR);
    path.is_file().then_some(path)
}

fn gguf() -> Option<&'static GgufModel> {
    static MODEL: OnceLock<Option<GgufModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| gguf_path().map(|p| GgufModel::open(&p).expect("open the GGUF")))
        .as_ref()
}

fn read_int_tensor(path: &Path, name: &str) -> Vec<i64> {
    let bytes = std::fs::read(path).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensors.tensor(name).unwrap();
    match view.dtype() {
        Dtype::I64 => view
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect(),
        Dtype::I32 => view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as i64)
            .collect(),
        other => panic!("tensor {name} has unexpected dtype {other:?}"),
    }
}

#[test]
fn nano_config_in_the_gguf_is_readable() {
    let Some(model) = gguf() else {
        eprintln!("skipped: the GGUF is not available");
        return;
    };
    let c = DecoderConfig::from_config_json(model.string(KEY_CONFIG_JSON).unwrap()).unwrap();
    assert_eq!(c, DecoderConfig::from_config_json(NANO_CONFIG).unwrap());
    Decoder::from_gguf(model).unwrap();
}

#[test]
fn logits_match_the_official_decoder() {
    let Some(model) = gguf() else {
        eprintln!("skipped: the GGUF is not available");
        return;
    };
    let Some(data_dir) = common::large_data_dir() else {
        eprintln!("skipped: the large reference data is not available");
        return;
    };
    let decoder = Decoder::from_gguf(model).unwrap();
    let fixtures = common::fixtures_dir();
    let device = Device::Cpu;
    let mut compared = 0;
    for audio in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join(format!("{audio}.json"))).unwrap())
                .unwrap();
        let chunks = meta["chunks"].as_array().unwrap().len();
        let path = data_dir.join(format!("{audio}.safetensors"));
        for c in 0..chunks {
            let mask = read_int_tensor(&path, &format!("chunk{c}.encoder.attention_mask"));
            let valid = mask.iter().filter(|&&m| m == 1).count();
            assert!(
                mask[..valid].iter().all(|&m| m == 1) && mask[valid..].iter().all(|&m| m == 0),
                "{audio} chunk {c}: attention mask is not contiguous from the start"
            );
            let (bridge, shape) =
                common::read_f32_tensor(&path, &format!("chunk{c}.encoder_bridge"));
            let encoder = Tensor::from_vec(bridge, (shape[0], shape[1]), &device)
                .unwrap()
                .narrow(0, 0, valid)
                .unwrap();
            let prompt: Vec<u32> = read_int_tensor(&path, &format!("chunk{c}.decoder.prompt_ids"))
                .iter()
                .map(|&v| v as u32)
                .collect();
            let generated: Vec<u32> =
                read_int_tensor(&path, &format!("chunk{c}.decoder.generated_ids"))
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
            let (expected, eshape) =
                common::read_f32_tensor(&path, &format!("chunk{c}.decoder.logits"));
            assert_eq!(eshape, [generated.len(), 16384]);

            let mut state = decoder.start(&encoder).unwrap();
            let mut ours: Vec<f32> = Vec::with_capacity(expected.len());
            let first = decoder.forward(&mut state, &prompt).unwrap();
            let last = first.dim(0).unwrap() - 1;
            ours.extend(first.get(last).unwrap().to_vec1::<f32>().unwrap());
            for &t in &generated[..generated.len() - 1] {
                let l = decoder.forward(&mut state, &[t]).unwrap();
                ours.extend(l.get(0).unwrap().to_vec1::<f32>().unwrap());
            }
            assert_eq!(ours.len(), expected.len());
            let (mut max, mut sum) = (0f32, 0f64);
            for (a, b) in ours.iter().zip(&expected) {
                let d = (a - b).abs();
                max = max.max(d);
                sum += d as f64;
            }
            let mean = sum / ours.len() as f64;
            println!(
                "{audio} chunk {c}: encoder frames {valid}, steps {}, max abs diff {max:e}, mean abs diff {mean:e}",
                generated.len()
            );
            assert!(max <= MAX_TOLERANCE, "{audio} chunk {c}: max diff {max}");
            assert!(
                mean <= MEAN_TOLERANCE,
                "{audio} chunk {c}: mean diff {mean}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
}

#[test]
fn greedy_generation_matches_the_official_tokens_and_text() {
    let Some(model) = gguf() else {
        eprintln!("skipped: the GGUF is not available");
        return;
    };
    let Some(data_dir) = common::large_data_dir() else {
        eprintln!("skipped: the large reference data is not available");
        return;
    };
    let generation = GenerationConfig::from_gguf(model).unwrap();
    assert_eq!(generation.max_length, 512);
    assert_eq!(generation.eos_token_id, 3);
    assert_eq!(generation.decoder_start_token_id, 13764);
    let tokenizer = Tokenizer::from_json(model.string(KEY_TOKENIZER_JSON).unwrap()).unwrap();
    let decoder = Decoder::from_gguf(model).unwrap();
    let fixtures = common::fixtures_dir();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let mut compared = 0;
    for audio in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join(format!("{audio}.json"))).unwrap())
                .unwrap();
        let language = Language::from_code(meta["language"].as_str().unwrap()).unwrap();
        let mode: TranscriptMode = meta["mode"].as_str().unwrap().parse().unwrap();
        let path = data_dir.join(format!("{audio}.safetensors"));
        for (c, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let prompt = build_prompt(
                &tokenizer,
                generation.decoder_start_token_id,
                Some(language),
                mode,
            )
            .unwrap();
            assert_eq!(
                prompt.to_vec(),
                ids(&chunk["prompt_ids"]),
                "{audio} chunk {c}: prompt"
            );

            let mask = read_int_tensor(&path, &format!("chunk{c}.encoder.attention_mask"));
            let valid = mask.iter().filter(|&&m| m == 1).count();
            let (bridge, shape) =
                common::read_f32_tensor(&path, &format!("chunk{c}.encoder_bridge"));
            let encoder = Tensor::from_vec(bridge, (shape[0], shape[1]), &Device::Cpu)
                .unwrap()
                .narrow(0, 0, valid)
                .unwrap();

            let generated = decoder
                .generate(
                    &encoder,
                    &prompt,
                    generation.max_length,
                    generation.eos_token_id,
                )
                .unwrap();
            let expected = ids(&chunk["generated_ids"]);
            assert_eq!(generated, expected, "{audio} chunk {c}: generated ids");

            let all: Vec<u32> = prompt
                .iter()
                .copied()
                .chain(generated.iter().copied())
                .collect();
            let text = tokenizer.decode(&all).unwrap().trim().to_string();
            assert_eq!(
                text,
                chunk["text"].as_str().unwrap(),
                "{audio} chunk {c}: text"
            );
            println!(
                "{audio} chunk {c}: {} tokens generated, ids and text match: {text}",
                generated.len()
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
}

// ---- Send + Sync ----

#[test]
fn decoder_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Decoder>();
}

// ---- small model through the converter, f32 and q8 ----

/// Sizes of the small model. Every input dimension of a linear layer is a multiple of 32 and
/// below 256, so the quantized product takes the same path on every CPU.
const SMALL_HIDDEN: usize = 32;
const SMALL_HEADS: usize = 2;
const SMALL_ENCODER_FF: usize = 64;
const SMALL_CONV_KERNEL: usize = 5;
const SMALL_CHANNELS: usize = 8;
const SMALL_MELS: usize = 32;
const SMALL_VOCAB: usize = 64;

struct NamedTensor {
    name: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

struct SmallModel {
    rng: Lcg,
    tensors: Vec<NamedTensor>,
}

impl SmallModel {
    fn random(&mut self, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        let data = (0..n)
            .flat_map(|_| (self.rng.next() * scale).to_le_bytes())
            .collect();
        self.push(name, shape, data);
    }

    fn constant(&mut self, name: &str, shape: &[usize], value: f32) {
        let n: usize = shape.iter().product();
        let data = (0..n).flat_map(|_| value.to_le_bytes()).collect();
        self.push(name, shape, data);
    }

    fn push(&mut self, name: &str, shape: &[usize], data: Vec<u8>) {
        self.tensors.push(NamedTensor {
            name: name.to_string(),
            shape: shape.to_vec(),
            data,
        });
    }

    /// A linear weight of shape (out, input) with values of the scale `1 / sqrt(input)`.
    fn linear(&mut self, name: &str, out: usize, input: usize) {
        self.random(name, &[out, input], 2.0 / (input as f32).sqrt());
    }
}

fn small_model_dir(dir: &Path) {
    let h = SMALL_HIDDEN;
    let c = SMALL_CHANNELS;
    let mut m = SmallModel {
        rng: Lcg(7),
        tensors: Vec::new(),
    };
    // Subsampling: three halvings of 32 mel bins leave a width of 4.
    let width = SMALL_MELS / 8;
    for (index, shape) in [
        (0, vec![c, 1, 3, 3]),
        (2, vec![c, 1, 3, 3]),
        (3, vec![c, c, 1, 1]),
        (5, vec![c, 1, 3, 3]),
        (6, vec![c, c, 1, 1]),
    ] {
        m.random(
            &format!("encoder.pre_encode.conv.{index}.weight"),
            &shape,
            0.8,
        );
        m.random(&format!("encoder.pre_encode.conv.{index}.bias"), &[c], 0.2);
    }
    m.linear("encoder.pre_encode.out.weight", h, c * width);
    m.random("encoder.pre_encode.out.bias", &[h], 0.2);
    let head_dim = h / SMALL_HEADS;
    for i in 0..2 {
        let p = format!("encoder.layers.{i}");
        for norm in [
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_self_att",
            "norm_conv",
        ] {
            m.constant(&format!("{p}.{norm}.weight"), &[h], 1.0);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            m.linear(&format!("{p}.{ff}.gate_proj.weight"), SMALL_ENCODER_FF, h);
            m.random(
                &format!("{p}.{ff}.gate_proj.bias"),
                &[SMALL_ENCODER_FF],
                0.2,
            );
            m.linear(&format!("{p}.{ff}.up_proj.weight"), SMALL_ENCODER_FF, h);
            m.random(&format!("{p}.{ff}.up_proj.bias"), &[SMALL_ENCODER_FF], 0.2);
            m.linear(&format!("{p}.{ff}.down_proj.weight"), h, SMALL_ENCODER_FF);
            m.random(&format!("{p}.{ff}.down_proj.bias"), &[h], 0.2);
        }
        for proj in ["linear_q", "linear_k", "linear_v", "linear_out"] {
            m.linear(&format!("{p}.self_attn.{proj}.weight"), h, h);
        }
        m.random(&format!("{p}.self_attn.linear_out.bias"), &[h], 0.2);
        m.constant(&format!("{p}.self_attn.q_norm.weight"), &[head_dim], 1.0);
        m.constant(&format!("{p}.self_attn.k_norm.weight"), &[head_dim], 1.0);
        m.random(
            &format!("{p}.conv.pointwise_conv1.weight"),
            &[2 * h, h, 1],
            0.4,
        );
        m.random(&format!("{p}.conv.pointwise_conv1.bias"), &[2 * h], 0.2);
        m.random(
            &format!("{p}.conv.depthwise_conv.weight"),
            &[h, 1, SMALL_CONV_KERNEL],
            0.8,
        );
        m.random(&format!("{p}.conv.depthwise_conv.bias"), &[h], 0.2);
        m.random(&format!("{p}.conv.pointwise_conv2.weight"), &[h, h, 1], 0.4);
        m.random(&format!("{p}.conv.pointwise_conv2.bias"), &[h], 0.2);
        m.constant(&format!("{p}.conv.batch_norm.weight"), &[h], 1.0);
        m.random(&format!("{p}.conv.batch_norm.bias"), &[h], 0.2);
        m.random(&format!("{p}.conv.batch_norm.running_mean"), &[h], 0.2);
        m.constant(&format!("{p}.conv.batch_norm.running_var"), &[h], 1.0);
    }
    m.constant("encoder.final_norm.weight", &[h], 1.0);

    // The decoder.
    let dc = small_decoder_config();
    let (dh, hd) = (dc.hidden_size, dc.head_dim);
    let q_dim = dc.num_attention_heads * hd;
    let kv_dim = dc.num_key_value_heads * hd;
    m.linear("transf_decoder._decoder.encoder_bridge.weight", dh, h);
    m.linear(
        &format!("{PREFIX}embedding.token_embedding.weight"),
        dc.vocab_size,
        dh,
    );
    m.constant(&format!("{PREFIX}final_norm.weight"), &[dh], 1.0);
    for i in 0..dc.num_hidden_layers {
        let p = format!("{PREFIX}layers.{i}.");
        for (name, kv) in [("self_attention", kv_dim), ("cross_attention", q_dim)] {
            m.linear(&format!("{p}{name}.q_proj.weight"), q_dim, dh);
            m.linear(&format!("{p}{name}.k_proj.weight"), kv, dh);
            m.linear(&format!("{p}{name}.v_proj.weight"), kv, dh);
            m.linear(&format!("{p}{name}.o_proj.weight"), dh, q_dim);
            m.constant(&format!("{p}{name}.q_norm.weight"), &[hd], 1.0);
            m.constant(&format!("{p}{name}.k_norm.weight"), &[hd], 1.0);
        }
        for n in ["self_norm", "cross_norm", "ffn_norm"] {
            m.constant(&format!("{p}{n}.weight"), &[dh], 1.0);
        }
        let f = dc.intermediate_size;
        m.linear(&format!("{p}ffn.gate_proj.weight"), f, dh);
        m.linear(&format!("{p}ffn.up_proj.weight"), f, dh);
        m.linear(&format!("{p}ffn.down_proj.weight"), dh, f);
    }

    let views: HashMap<String, safetensors::tensor::TensorView> = m
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                safetensors::tensor::TensorView::new(Dtype::F32, t.shape.clone(), &t.data).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();

    let config = serde_json::json!({
        "encoder_config": {
            "hidden_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false,
            "mlp_bias": true,
            "convolution_bias": true,
            "hidden_size": h,
            "num_attention_heads": SMALL_HEADS,
            "num_hidden_layers": 2,
            "intermediate_size": SMALL_ENCODER_FF,
            "rms_norm_eps": 1e-6,
            "conv_kernel_size": SMALL_CONV_KERNEL,
            "subsampling_factor": 8,
            "subsampling_conv_channels": c,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": SMALL_MELS
        },
        "decoder_config": {
            "vocab_size": dc.vocab_size,
            "hidden_size": dc.hidden_size,
            "num_hidden_layers": dc.num_hidden_layers,
            "num_attention_heads": dc.num_attention_heads,
            "num_key_value_heads": dc.num_key_value_heads,
            "head_dim": dc.head_dim,
            "intermediate_size": dc.intermediate_size,
            "hidden_act": "silu",
            "rms_norm_eps": dc.rms_norm_eps,
            "rope_parameters": {"rope_type": "default", "rope_theta": dc.rope_theta},
            "attention_bias": false,
            "mlp_bias": false
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let processor = serde_json::json!({
        "feature_extractor": {
            "sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
            "feature_size": SMALL_MELS, "preemphasis": 0.97, "dither": 0.0
        }
    });
    std::fs::write(dir.join("processor_config.json"), processor.to_string()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"max_length": 12, "eos_token_id": 3, "decoder_start_token_id": 1}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), r#"{"model": {"type": "BPE"}}"#).unwrap();
}

fn small_decoder_config() -> DecoderConfig {
    DecoderConfig {
        vocab_size: SMALL_VOCAB,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        intermediate_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
    }
}

/// sqrt(sum((a - b)^2)) / sqrt(sum(a^2))
fn relative_error(reference: &Tensor, other: &Tensor) -> f64 {
    assert_eq!(reference.dims(), other.dims());
    let a = reference.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = other.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(a.iter().chain(&b).all(|v| v.is_finite()));
    let diff: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| ((x - y) as f64).powi(2))
        .sum();
    let norm: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    (diff / norm).sqrt()
}

#[test]
fn small_model_q8_is_close_to_f32() {
    let dir = tempfile::tempdir().unwrap();
    small_model_dir(dir.path());
    let f32_path = dir.path().join("model-f32.gguf");
    let q8_path = dir.path().join("model-q8_0.gguf");
    convert_to_gguf(dir.path(), &f32_path, Precision::F32).unwrap();
    convert_to_gguf(dir.path(), &q8_path, Precision::Q8_0).unwrap();
    let f32_model = GgufModel::open(&f32_path).unwrap();
    let q8_model = GgufModel::open(&q8_path).unwrap();

    // The q8 file keeps the linear weights and the embedding quantized.
    use candle_core::quantized::GgmlDType;
    for name in [
        "encoder.pre_encode.out.weight",
        "encoder.layers.1.self_attn.linear_q.weight",
        "transf_decoder._decoder.encoder_bridge.weight",
        "transf_decoder._decoder.embedding.token_embedding.weight",
        "transf_decoder._decoder.layers.0.cross_attention.k_proj.weight",
    ] {
        assert_eq!(
            q8_model.tensor_dtype(name).unwrap(),
            GgmlDType::Q8_0,
            "{name}"
        );
        assert_eq!(
            f32_model.tensor_dtype(name).unwrap(),
            GgmlDType::F32,
            "{name}"
        );
    }
    for name in [
        "encoder.layers.0.conv.pointwise_conv1.weight",
        "encoder.pre_encode.conv.3.weight",
    ] {
        assert_eq!(
            q8_model.tensor_dtype(name).unwrap(),
            GgmlDType::F32,
            "{name}"
        );
    }

    let (encoder_config, _) = configs_from_gguf(&f32_model).unwrap();
    let encoder_f32 = Encoder::from_gguf(&f32_model, &encoder_config).unwrap();
    let encoder_q8 = Encoder::from_gguf(&q8_model, &encoder_config).unwrap();
    let decoder_f32 = Decoder::from_gguf(&f32_model).unwrap();
    let decoder_q8 = Decoder::from_gguf(&q8_model).unwrap();

    // 40 valid frames and one extra row give 5 encoder frames.
    let valid_frames = 40;
    let mut rng = Lcg(99);
    let mel: Vec<f32> = (0..(valid_frames + 1) * SMALL_MELS)
        .map(|_| rng.next() * 4.0)
        .collect();
    let out_f32 = encoder_f32.encode(&mel, valid_frames, SMALL_MELS).unwrap();
    let out_q8 = encoder_q8.encode(&mel, valid_frames, SMALL_MELS).unwrap();
    assert_eq!(out_f32.dims(), &[5, 32]);
    let encoder_error = relative_error(&out_f32, &out_q8);
    println!("small model encoder relative error: {encoder_error:e}");
    assert!(encoder_error > 0.0, "q8 gave exactly the f32 values");
    assert!(
        encoder_error <= 0.10,
        "encoder relative error {encoder_error}"
    );

    // The decoder logits for the same encoder output and tokens.
    let tokens = [1u32, 5, 9, 2, 40];
    let logits = |decoder: &Decoder, encoder_output: &Tensor| {
        let mut state = decoder.start(encoder_output).unwrap();
        decoder.forward(&mut state, &tokens).unwrap()
    };
    let logits_f32 = logits(&decoder_f32, &out_f32);
    let logits_q8 = logits(&decoder_q8, &out_f32);
    assert_eq!(logits_f32.dims(), &[5, SMALL_VOCAB]);
    let decoder_error = relative_error(&logits_f32, &logits_q8);
    println!("small model decoder relative error: {decoder_error:e}");
    assert!(decoder_error > 0.0, "q8 gave exactly the f32 values");
    assert!(
        decoder_error <= 0.10,
        "decoder relative error {decoder_error}"
    );

    // The whole chain from the q8 encoder, and generation to the end.
    let chain_error = relative_error(&logits_f32, &logits(&decoder_q8, &out_q8));
    println!("small model chain relative error: {chain_error:e}");
    assert!(chain_error <= 0.10, "chain relative error {chain_error}");
    let generation = GenerationConfig::from_gguf(&q8_model).unwrap();
    let generated = decoder_q8
        .generate(
            &out_q8,
            &[generation.decoder_start_token_id],
            generation.max_length,
            generation.eos_token_id,
        )
        .unwrap();
    assert!(!generated.is_empty() && generated.len() < generation.max_length);
    assert!(generated.iter().all(|&id| (id as usize) < SMALL_VOCAB));

    // The f32 file gives the same logits as building the decoder from the tensors directly.
    let direct =
        Decoder::from_tensors(small_decoder_config(), |name| f32_model.tensor(name).ok()).unwrap();
    assert_eq!(
        rows(&logits(&direct, &out_f32)),
        rows(&logits_f32),
        "f32 GGUF and direct tensors differ"
    );
}

// ---- q8 GGUF of the Nano model (needs the q8 GGUF and the fixtures) ----

fn q8_gguf_path() -> Option<PathBuf> {
    let base = match std::env::var_os("SPEECH_RS_DATA_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => home_dir()?.join(".cache/speech-rs"),
    };
    let path = base.join(Q8_MODEL_SUBDIR);
    if !path.is_file() && std::env::var("SPEECH_RS_REQUIRE_DATA").as_deref() == Ok("1") {
        panic!(
            "SPEECH_RS_REQUIRE_DATA=1 but the q8 GGUF is missing ({})",
            path.display()
        );
    }
    path.is_file().then_some(path)
}

#[test]
fn q8_gguf_generates_text_for_ja_verbatim_short() {
    let Some(path) = q8_gguf_path() else {
        eprintln!("skipped: the q8 GGUF is not available");
        return;
    };
    let model = GgufModel::open(&path).unwrap();
    let (encoder_config, mel_config) = configs_from_gguf(&model).unwrap();
    let encoder = Encoder::from_gguf(&model, &encoder_config).unwrap();
    let decoder = Decoder::from_gguf(&model).unwrap();
    let generation = GenerationConfig::from_gguf(&model).unwrap();
    let tokenizer = Tokenizer::from_json(model.string(KEY_TOKENIZER_JSON).unwrap()).unwrap();

    let audio = "ja_verbatim_short";
    let dir = common::fixtures_dir();
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(format!("{audio}.json"))).unwrap()).unwrap();
    let wav =
        speech_core::read_wav_16k_mono(dir.join(meta["audio_file"].as_str().unwrap())).unwrap();
    let chunk = &meta["chunks"][0];
    let start = chunk["start_sample"].as_u64().unwrap() as usize;
    let end = chunk["end_sample"].as_u64().unwrap() as usize;
    let features = log_mel_spectrogram(&wav[start..end], &mel_config).unwrap();
    let encoded = encoder.encode_features(&features).unwrap();
    let prompt = build_prompt(
        &tokenizer,
        generation.decoder_start_token_id,
        Some(Language::from_code(meta["language"].as_str().unwrap()).unwrap()),
        meta["mode"].as_str().unwrap().parse().unwrap(),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let generated = decoder
        .generate(
            &encoded,
            &prompt,
            generation.max_length,
            generation.eos_token_id,
        )
        .unwrap();
    assert_eq!(generated.last(), Some(&generation.eos_token_id));
    let all: Vec<u32> = prompt
        .iter()
        .copied()
        .chain(generated.iter().copied())
        .collect();
    let text = tokenizer.decode(&all).unwrap().trim().to_string();
    let expected: Vec<u64> = chunk["generated_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let ids: Vec<u64> = generated.iter().map(|&x| x as u64).collect();
    println!(
        "q8 {audio}: {} tokens in {:?}, ids match the official ids: {}, text: {text}",
        generated.len(),
        started.elapsed(),
        ids == expected
    );
    println!("official text: {}", chunk["text"].as_str().unwrap());
}
