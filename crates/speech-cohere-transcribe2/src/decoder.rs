//! Decoder of Cohere Transcribe 2: configuration, weights and the forward pass with a KV cache.
//!
//! The computation follows `CohereAsrV2Decoder` of the official implementation and
//! `docs/models/cohere-transcribe2.md` ("Decoder").
//! Everything is computed in f32 with `candle-core` only.

use std::sync::Arc;

use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{D, DType, Device, Tensor};

use crate::encoder::Matrix;
use crate::gguf::{GgufError, GgufModel, KEY_CONFIG_JSON, KEY_GENERATION_CONFIG_JSON};

const PREFIX: &str = "transf_decoder._decoder.";

/// Errors from building or running the decoder.
#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    #[error("failed to read the model file: {0}")]
    Gguf(#[from] GgufError),
    #[error("tensor operation failed: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("config is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("config key `{0}` is missing")]
    MissingConfigKey(String),
    #[error("config key `{key}` has an unusable value: {message}")]
    InvalidConfig { key: String, message: String },
    #[error("config key `{key}` has the value {value}, which this implementation does not support")]
    UnsupportedConfig { key: String, value: String },
    #[error("tensor `{0}` is missing")]
    MissingTensor(String),
    #[error("tensor `{name}` has shape {found:?}, expected {expected:?}")]
    TensorShape {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    #[error("encoder output has shape {found:?}, expected (frames > 0, {hidden})")]
    EncoderOutputShape { found: Vec<usize>, hidden: usize },
    #[error("token id {id} is outside the vocabulary of {vocab_size} tokens")]
    TokenOutOfRange { id: u32, vocab_size: usize },
    #[error("no token ids were given")]
    EmptyTokens,
    #[error("generation config is not valid JSON: {0}")]
    GenerationJson(serde_json::Error),
    #[error("generation config key `{0}` is missing")]
    MissingGenerationKey(String),
    #[error("generation config key `{key}` has an unusable value: {message}")]
    InvalidGenerationKey { key: String, message: String },
    #[error("the prompt is empty")]
    EmptyPrompt,
    #[error(
        "the prompt has {prompt_len} tokens, which is not below the maximum length {max_length}"
    )]
    PromptTooLong {
        prompt_len: usize,
        max_length: usize,
    },
}

/// Settings of greedy decoding (`generation_config.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationConfig {
    /// Maximum length of the decoder sequence, including the prompt.
    pub max_length: usize,
    /// Token id that ends the generation.
    pub eos_token_id: u32,
    /// First token of the prompt.
    pub decoder_start_token_id: u32,
}

impl GenerationConfig {
    /// Reads the generation settings from the text of `generation_config.json`.
    pub fn from_json(json: &str) -> Result<Self, DecoderError> {
        let root: serde_json::Value =
            serde_json::from_str(json).map_err(DecoderError::GenerationJson)?;
        let get = |key: &str| -> Result<u64, DecoderError> {
            let value = root
                .get(key)
                .ok_or_else(|| DecoderError::MissingGenerationKey(key.to_string()))?;
            value
                .as_u64()
                .ok_or_else(|| DecoderError::InvalidGenerationKey {
                    key: key.to_string(),
                    message: format!("expected a non-negative integer, found {value}"),
                })
        };
        let id = |key: &str| -> Result<u32, DecoderError> {
            let n = get(key)?;
            u32::try_from(n).map_err(|_| DecoderError::InvalidGenerationKey {
                key: key.to_string(),
                message: format!("{n} does not fit in a token id"),
            })
        };
        let max_length = get("max_length")?;
        Ok(Self {
            max_length: max_length as usize,
            eos_token_id: id("eos_token_id")?,
            decoder_start_token_id: id("decoder_start_token_id")?,
        })
    }

    /// Reads the generation settings stored in a converted GGUF file.
    pub fn from_gguf(model: &GgufModel) -> Result<Self, DecoderError> {
        Self::from_json(model.string(KEY_GENERATION_CONFIG_JSON)?)
    }
}

/// Hyperparameters of the decoder (`decoder_config` of the model's `config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}

fn config_usize(section: &serde_json::Value, key: &str) -> Result<usize, DecoderError> {
    let path = format!("decoder_config.{key}");
    let value = section
        .get(key)
        .ok_or_else(|| DecoderError::MissingConfigKey(path.clone()))?;
    let n = value
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| DecoderError::InvalidConfig {
            key: path,
            message: format!("expected a positive integer, found {value}"),
        })?;
    Ok(n as usize)
}

fn config_f64(value: &serde_json::Value, path: &str) -> Result<f64, DecoderError> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| DecoderError::InvalidConfig {
            key: path.to_string(),
            message: format!("expected a positive number, found {value}"),
        })
}

fn config_get<'a>(
    section: &'a serde_json::Value,
    key: &str,
) -> Result<&'a serde_json::Value, DecoderError> {
    section
        .get(key)
        .ok_or_else(|| DecoderError::MissingConfigKey(format!("decoder_config.{key}")))
}

impl DecoderConfig {
    /// Reads the decoder hyperparameters from the text of `config.json`.
    ///
    /// Values that this implementation does not support (an activation other than `silu`,
    /// a rope type other than `default`, biases, query heads that do not divide into
    /// key-value heads) and missing keys are errors.
    pub fn from_config_json(json: &str) -> Result<Self, DecoderError> {
        let root: serde_json::Value = serde_json::from_str(json)?;
        let section = root
            .get("decoder_config")
            .ok_or_else(|| DecoderError::MissingConfigKey("decoder_config".to_string()))?;

        let act = config_get(section, "hidden_act")?;
        if act.as_str() != Some("silu") {
            return Err(DecoderError::UnsupportedConfig {
                key: "decoder_config.hidden_act".to_string(),
                value: act.to_string(),
            });
        }
        for key in ["attention_bias", "mlp_bias"] {
            let v = config_get(section, key)?;
            if v.as_bool() != Some(false) {
                return Err(DecoderError::UnsupportedConfig {
                    key: format!("decoder_config.{key}"),
                    value: v.to_string(),
                });
            }
        }
        let rope = section.get("rope_parameters").ok_or_else(|| {
            DecoderError::MissingConfigKey("decoder_config.rope_parameters".into())
        })?;
        let rope_type = rope.get("rope_type").ok_or_else(|| {
            DecoderError::MissingConfigKey("decoder_config.rope_parameters.rope_type".into())
        })?;
        if rope_type.as_str() != Some("default") {
            return Err(DecoderError::UnsupportedConfig {
                key: "decoder_config.rope_parameters.rope_type".to_string(),
                value: rope_type.to_string(),
            });
        }
        let theta = rope.get("rope_theta").ok_or_else(|| {
            DecoderError::MissingConfigKey("decoder_config.rope_parameters.rope_theta".into())
        })?;
        let rope_theta = config_f64(theta, "decoder_config.rope_parameters.rope_theta")?;
        let eps = config_get(section, "rms_norm_eps")?;
        let rms_norm_eps = config_f64(eps, "decoder_config.rms_norm_eps")?;

        let config = Self {
            vocab_size: config_usize(section, "vocab_size")?,
            hidden_size: config_usize(section, "hidden_size")?,
            num_hidden_layers: config_usize(section, "num_hidden_layers")?,
            num_attention_heads: config_usize(section, "num_attention_heads")?,
            num_key_value_heads: config_usize(section, "num_key_value_heads")?,
            head_dim: config_usize(section, "head_dim")?,
            intermediate_size: config_usize(section, "intermediate_size")?,
            rms_norm_eps,
            rope_theta,
        };
        if !config
            .num_attention_heads
            .is_multiple_of(config.num_key_value_heads)
        {
            return Err(DecoderError::UnsupportedConfig {
                key: "decoder_config.num_attention_heads".to_string(),
                value: format!(
                    "{} (not divisible by num_key_value_heads {})",
                    config.num_attention_heads, config.num_key_value_heads
                ),
            });
        }
        if !config.head_dim.is_multiple_of(2) {
            return Err(DecoderError::UnsupportedConfig {
                key: "decoder_config.head_dim".to_string(),
                value: format!("{} (must be even for rotary embeddings)", config.head_dim),
            });
        }
        Ok(config)
    }
}

struct Attention {
    q_proj: Matrix,
    k_proj: Matrix,
    v_proj: Matrix,
    o_proj: Matrix,
    q_norm: Tensor,
    k_norm: Tensor,
}

struct Layer {
    self_norm: Tensor,
    self_attention: Attention,
    cross_norm: Tensor,
    cross_attention: Attention,
    ffn_norm: Tensor,
    gate_proj: Matrix,
    up_proj: Matrix,
    down_proj: Matrix,
}

/// The token embedding, looked up by token id.
enum Embedding {
    F32(Tensor),
    Quantized(QMatMul),
}

impl Embedding {
    /// Rows for `ids`, shape (ids, hidden size).
    fn lookup(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::F32(table) => table.index_select(ids, 0),
            Self::Quantized(table) => table.embedding(ids),
        }
    }
}

/// A weight handed to the decoder: f32 values, or a Q8_0 tensor kept quantized.
#[doc(hidden)]
pub enum Weight {
    F32(Tensor),
    Quantized(Arc<QTensor>),
}

impl Weight {
    fn dims(&self) -> Vec<usize> {
        match self {
            Self::F32(t) => t.dims().to_vec(),
            Self::Quantized(q) => q.shape().dims().to_vec(),
        }
    }

    fn into_f32(self) -> candle_core::Result<Tensor> {
        match self {
            Self::F32(t) => t.to_dtype(DType::F32),
            Self::Quantized(q) => q.dequantize(&Device::Cpu),
        }
    }
}

/// The decoder weights and hyperparameters.
pub struct Decoder {
    config: DecoderConfig,
    embedding: Embedding,
    /// The embedding as the output projection, (vocabulary size, hidden size).
    logits: Matrix,
    layers: Vec<Layer>,
    final_norm: Tensor,
}

/// State of one generation: cross-attention keys and values of every layer, computed once
/// from the encoder output, and the self-attention KV cache.
///
/// Every key is stored transposed and contiguous, (heads, head size, frames or tokens), so
/// that the attention matrix product needs no copy per step.
pub struct DecoderState {
    cross: Vec<(Tensor, Tensor)>,
    self_kv: Vec<Option<(Tensor, Tensor)>>,
    cached_tokens: usize,
}

impl DecoderState {
    /// Number of tokens already fed to the decoder.
    pub fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }
}

fn fetch_weight<F>(get: &mut F, name: &str, shape: &[usize]) -> Result<Weight, DecoderError>
where
    F: FnMut(&str) -> Option<Weight>,
{
    let weight = get(name).ok_or_else(|| DecoderError::MissingTensor(name.to_string()))?;
    if weight.dims() != shape {
        return Err(DecoderError::TensorShape {
            name: name.to_string(),
            expected: shape.to_vec(),
            found: weight.dims(),
        });
    }
    Ok(weight)
}

/// Fetches a weight that is always computed in f32 (norms).
fn fetch<F>(get: &mut F, name: &str, shape: &[usize]) -> Result<Tensor, DecoderError>
where
    F: FnMut(&str) -> Option<Weight>,
{
    Ok(fetch_weight(get, name, shape)?.into_f32()?)
}

/// Fetches a 2-D weight of a linear layer as a [`Matrix`].
fn fetch_matrix<F>(get: &mut F, name: &str, shape: &[usize]) -> Result<Matrix, DecoderError>
where
    F: FnMut(&str) -> Option<Weight>,
{
    Ok(match fetch_weight(get, name, shape)? {
        Weight::F32(t) => Matrix::F32(t.to_dtype(DType::F32)?.t()?),
        Weight::Quantized(q) => Matrix::Quantized(QMatMul::from_arc(q)?),
    })
}

impl Decoder {
    /// Builds the decoder from a converted GGUF file.
    pub fn from_gguf(model: &GgufModel) -> Result<Self, DecoderError> {
        let config = DecoderConfig::from_config_json(model.string(KEY_CONFIG_JSON)?)?;
        Self::from_weights(config, |name| match model.qtensor(name) {
            Ok(Some(q)) => Some(Weight::Quantized(q)),
            _ => model.tensor(name).ok().map(Weight::F32),
        })
    }

    /// Builds the decoder from a configuration and a lookup from official tensor names to tensors.
    #[doc(hidden)]
    pub fn from_tensors<F>(config: DecoderConfig, mut get: F) -> Result<Self, DecoderError>
    where
        F: FnMut(&str) -> Option<Tensor>,
    {
        Self::from_weights(config, |name| get(name).map(Weight::F32))
    }

    /// Like [`Decoder::from_tensors`], where a weight may be a quantized tensor.
    #[doc(hidden)]
    pub fn from_weights<F>(config: DecoderConfig, mut get: F) -> Result<Self, DecoderError>
    where
        F: FnMut(&str) -> Option<Weight>,
    {
        let h = config.hidden_size;
        let hd = config.head_dim;
        let q_dim = config.num_attention_heads * hd;
        let kv_dim = config.num_key_value_heads * hd;
        let get = &mut get;
        let (embedding, logits) = match fetch_weight(
            get,
            &format!("{PREFIX}embedding.token_embedding.weight"),
            &[config.vocab_size, h],
        )? {
            Weight::F32(t) => {
                let table = t.to_dtype(DType::F32)?;
                let logits = Matrix::F32(table.t()?);
                (Embedding::F32(table), logits)
            }
            Weight::Quantized(q) => (
                Embedding::Quantized(QMatMul::from_arc(q.clone())?),
                Matrix::Quantized(QMatMul::from_arc(q)?),
            ),
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("{PREFIX}layers.{i}.");
            let mut attention = |name: &str, kv: usize| -> Result<Attention, DecoderError> {
                Ok(Attention {
                    q_proj: fetch_matrix(get, &format!("{p}{name}.q_proj.weight"), &[q_dim, h])?,
                    k_proj: fetch_matrix(get, &format!("{p}{name}.k_proj.weight"), &[kv, h])?,
                    v_proj: fetch_matrix(get, &format!("{p}{name}.v_proj.weight"), &[kv, h])?,
                    o_proj: fetch_matrix(get, &format!("{p}{name}.o_proj.weight"), &[h, q_dim])?,
                    q_norm: fetch(get, &format!("{p}{name}.q_norm.weight"), &[hd])?,
                    k_norm: fetch(get, &format!("{p}{name}.k_norm.weight"), &[hd])?,
                })
            };
            let self_attention = attention("self_attention", kv_dim)?;
            let cross_attention = attention("cross_attention", q_dim)?;
            let ffn = config.intermediate_size;
            layers.push(Layer {
                self_norm: fetch(get, &format!("{p}self_norm.weight"), &[h])?,
                self_attention,
                cross_norm: fetch(get, &format!("{p}cross_norm.weight"), &[h])?,
                cross_attention,
                ffn_norm: fetch(get, &format!("{p}ffn_norm.weight"), &[h])?,
                gate_proj: fetch_matrix(get, &format!("{p}ffn.gate_proj.weight"), &[ffn, h])?,
                up_proj: fetch_matrix(get, &format!("{p}ffn.up_proj.weight"), &[ffn, h])?,
                down_proj: fetch_matrix(get, &format!("{p}ffn.down_proj.weight"), &[h, ffn])?,
            });
        }
        let final_norm = fetch(get, &format!("{PREFIX}final_norm.weight"), &[h])?;
        Ok(Self {
            config,
            embedding,
            logits,
            layers,
            final_norm,
        })
    }

    /// Generates tokens greedily from `prompt` and the valid encoder frames, shape
    /// (frames, hidden size).
    ///
    /// `max_length` counts the prompt too. Generation stops after `eos_token_id` is produced
    /// (it is kept in the result) or when prompt and generated tokens reach `max_length`.
    /// Among equal logits the smallest token id is chosen.
    pub fn generate(
        &self,
        encoder_output: &Tensor,
        prompt: &[u32],
        max_length: usize,
        eos_token_id: u32,
    ) -> Result<Vec<u32>, DecoderError> {
        if prompt.is_empty() {
            return Err(DecoderError::EmptyPrompt);
        }
        if prompt.len() >= max_length {
            return Err(DecoderError::PromptTooLong {
                prompt_len: prompt.len(),
                max_length,
            });
        }
        let mut state = self.start(encoder_output)?;
        let mut generated = Vec::new();
        let mut logits = self.forward(&mut state, prompt)?;
        loop {
            let last = logits.dim(0)? - 1;
            let next = argmax_first(&logits.get(last)?.to_vec1::<f32>()?);
            generated.push(next);
            if next == eos_token_id || prompt.len() + generated.len() >= max_length {
                return Ok(generated);
            }
            logits = self.forward(&mut state, &[next])?;
        }
    }

    /// The hyperparameters of this decoder.
    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    /// Starts a generation from the valid frames of the encoder output, shape (frames, hidden size).
    ///
    /// The cross-attention keys and values of every layer are computed here, once.
    pub fn start(&self, encoder_output: &Tensor) -> Result<DecoderState, DecoderError> {
        let c = &self.config;
        let dims = encoder_output.dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] != c.hidden_size {
            return Err(DecoderError::EncoderOutputShape {
                found: dims.to_vec(),
                hidden: c.hidden_size,
            });
        }
        let enc = encoder_output.to_dtype(DType::F32)?.contiguous()?;
        let frames = dims[0];
        let mut cross = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let a = &layer.cross_attention;
            let k = a
                .k_proj
                .forward(&enc)?
                .reshape((frames, c.num_attention_heads, c.head_dim))?;
            let k = rms_norm(&k, &a.k_norm, c.rms_norm_eps)?
                .transpose(0, 1)?
                .transpose(1, 2)?
                .contiguous()?;
            let v = a
                .v_proj
                .forward(&enc)?
                .reshape((frames, c.num_attention_heads, c.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            cross.push((k, v));
        }
        Ok(DecoderState {
            cross,
            self_kv: vec![None; self.layers.len()],
            cached_tokens: 0,
        })
    }

    /// Feeds `tokens` to the decoder and returns the logits of each of them, shape
    /// (tokens, vocabulary size).
    ///
    /// The positions continue after the tokens already in the cache, and the keys and
    /// values of `tokens` are added to the cache.
    /// The state is left unchanged if an error is returned for a token id.
    pub fn forward(
        &self,
        state: &mut DecoderState,
        tokens: &[u32],
    ) -> Result<Tensor, DecoderError> {
        let c = &self.config;
        if tokens.is_empty() {
            return Err(DecoderError::EmptyTokens);
        }
        if let Some(&id) = tokens.iter().find(|&&id| id as usize >= c.vocab_size) {
            return Err(DecoderError::TokenOutOfRange {
                id,
                vocab_size: c.vocab_size,
            });
        }
        let n = tokens.len();
        let past = state.cached_tokens;
        let device = &Device::Cpu;
        let ids = Tensor::from_slice(tokens, n, device)?;
        let mut x = self.embedding.lookup(&ids)?;
        let (cos, sin) = rope_tables(c, past, n, device)?;
        let mask = causal_mask(past, n, device)?;
        let rep = c.num_attention_heads / c.num_key_value_heads;
        let mut new_kv = Vec::with_capacity(self.layers.len());

        for (i, layer) in self.layers.iter().enumerate() {
            // Self-attention.
            let a = &layer.self_attention;
            let normed = rms_norm(&x, &layer.self_norm, c.rms_norm_eps)?;
            let q = a
                .q_proj
                .forward(&normed)?
                .reshape((n, c.num_attention_heads, c.head_dim))?;
            let k = a
                .k_proj
                .forward(&normed)?
                .reshape((n, c.num_key_value_heads, c.head_dim))?;
            let v = a
                .v_proj
                .forward(&normed)?
                .reshape((n, c.num_key_value_heads, c.head_dim))?;
            let q = apply_rope(&rms_norm(&q, &a.q_norm, c.rms_norm_eps)?, &cos, &sin)?;
            let k = apply_rope(&rms_norm(&k, &a.k_norm, c.rms_norm_eps)?, &cos, &sin)?;
            let q = q.transpose(0, 1)?.contiguous()?;
            let k = k.transpose(0, 1)?.transpose(1, 2)?.contiguous()?;
            let v = v.transpose(0, 1)?.contiguous()?;
            let (k_all, v_all) = match &state.self_kv[i] {
                Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 1)?),
                None => (k, v),
            };
            let k_rep = repeat_kv(&k_all, rep)?;
            let v_rep = repeat_kv(&v_all, rep)?;
            let attn = attend(&q, &k_rep, &v_rep, Some(&mask), c.head_dim)?;
            x = (&x + a.o_proj.forward(&attn_to_rows(&attn, n)?)?)?;
            new_kv.push((k_all, v_all));

            // Cross-attention over the encoder frames, without a mask.
            let a = &layer.cross_attention;
            let normed = rms_norm(&x, &layer.cross_norm, c.rms_norm_eps)?;
            let q = a
                .q_proj
                .forward(&normed)?
                .reshape((n, c.num_attention_heads, c.head_dim))?;
            let q = rms_norm(&q, &a.q_norm, c.rms_norm_eps)?
                .transpose(0, 1)?
                .contiguous()?;
            let (ck, cv) = &state.cross[i];
            let attn = attend(&q, ck, cv, None, c.head_dim)?;
            x = (&x + a.o_proj.forward(&attn_to_rows(&attn, n)?)?)?;

            // SwiGLU feed-forward.
            let normed = rms_norm(&x, &layer.ffn_norm, c.rms_norm_eps)?;
            let gate = silu(&layer.gate_proj.forward(&normed)?)?;
            let up = layer.up_proj.forward(&normed)?;
            x = (&x + layer.down_proj.forward(&(gate * up)?)?)?;
        }

        for (slot, kv) in state.self_kv.iter_mut().zip(new_kv) {
            *slot = Some(kv);
        }
        state.cached_tokens += n;
        let x = rms_norm(&x, &self.final_norm, c.rms_norm_eps)?;
        Ok(self.logits.forward(&x)?)
    }
}

/// Index of the largest value; the smallest index among equal values.
fn argmax_first(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// `x * rsqrt(mean(x^2) + eps) * weight` over the last dimension.
fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
    let scale = variance.affine(1.0, eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&scale)?.broadcast_mul(weight)
}

fn silu(x: &Tensor) -> candle_core::Result<Tensor> {
    let denom = x.neg()?.exp()?.affine(1.0, 1.0)?;
    x / denom
}

fn softmax_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let shifted = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?;
    let exp = shifted.exp()?;
    exp.broadcast_div(&exp.sum_keepdim(D::Minus1)?)
}

/// cos and sin tables of shape (n, head_dim) for the positions `start..start + n`.
fn rope_tables(
    c: &DecoderConfig,
    start: usize,
    n: usize,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let half = c.head_dim / 2;
    let theta = c.rope_theta as f32;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / c.head_dim as f32))
        .collect();
    let mut cos = Vec::with_capacity(n * c.head_dim);
    let mut sin = Vec::with_capacity(n * c.head_dim);
    for p in start..start + n {
        let angles: Vec<f32> = inv_freq.iter().map(|f| p as f32 * f).collect();
        for _ in 0..2 {
            cos.extend(angles.iter().map(|a| a.cos()));
            sin.extend(angles.iter().map(|a| a.sin()));
        }
    }
    Ok((
        Tensor::from_vec(cos, (n, c.head_dim), device)?,
        Tensor::from_vec(sin, (n, c.head_dim), device)?,
    ))
}

/// Rotate-half rotary embedding of `x` with shape (n, heads, head_dim).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let x1 = x.narrow(D::Minus1, 0, d / 2)?;
    let x2 = x.narrow(D::Minus1, d / 2, d / 2)?;
    let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    let cos = cos.unsqueeze(1)?;
    let sin = sin.unsqueeze(1)?;
    x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?
}

/// Additive mask of shape (n, past + n): 0 where key `j` may be seen by query `i`
/// (`j <= past + i`), negative infinity elsewhere.
fn causal_mask(past: usize, n: usize, device: &Device) -> candle_core::Result<Tensor> {
    let total = past + n;
    let mut data = Vec::with_capacity(n * total);
    for i in 0..n {
        for j in 0..total {
            data.push(if j <= past + i {
                0.0
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Tensor::from_vec(data, (n, total), device)
}

/// (kv_heads, a, b) -> (kv_heads * rep, a, b), where head `h` of the result is head `h / rep`.
/// Only the leading dimension is widened, so it serves both the values and the transposed keys.
fn repeat_kv(x: &Tensor, rep: usize) -> candle_core::Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (heads, a, b) = x.dims3()?;
    x.unsqueeze(1)?
        .expand((heads, rep, a, b))?
        .contiguous()?
        .reshape((heads * rep, a, b))
}

/// Scaled dot-product attention. `q` is (heads, n, d); `k_t` is the transposed keys
/// (heads, d, t) and `v` is (heads, t, d). Returns (heads, n, d).
fn attend(
    q: &Tensor,
    k_t: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
) -> candle_core::Result<Tensor> {
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut scores = (q.matmul(k_t)? * scale)?;
    if let Some(mask) = mask {
        scores = scores.broadcast_add(mask)?;
    }
    softmax_last(&scores)?.matmul(v)
}

/// (heads, n, d) -> (n, heads * d)
fn attn_to_rows(x: &Tensor, n: usize) -> candle_core::Result<Tensor> {
    x.transpose(0, 1)?.contiguous()?.reshape((n, ()))
}
