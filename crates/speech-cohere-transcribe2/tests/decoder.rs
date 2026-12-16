mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use candle_core::{Device, Tensor};
use safetensors::{Dtype, SafeTensors};
use speech_cohere_transcribe2::gguf::{KEY_CONFIG_JSON, KEY_TOKENIZER_JSON};
use speech_cohere_transcribe2::{
    Decoder, DecoderConfig, DecoderError, GenerationConfig, GgufModel, Language, Tokenizer,
    TranscriptMode, build_prompt,
};

const AUDIOS: [&str; 3] = ["ja_verbatim_short", "en_clean_short", "ja_verbatim_long"];
const MODEL_SUBDIR: &str = "models/cohere-transcribe-2.0-nano/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/gguf/model-f32.gguf";
const MAX_TOLERANCE: f32 = 2e-4;
const MEAN_TOLERANCE: f64 = 1e-5;
const PREFIX: &str = "transf_decoder._decoder.";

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
