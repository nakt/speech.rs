//! The encoder of Cohere Transcribe 2, computed on the CPU in f32 with `candle-core`.
//!
//! The encoder takes the mel features of one chunk, computes only the valid frames (the
//! extra last row of the mel features is not used), and does not apply attention or
//! convolution masks. Computing only the valid frames gives the same values as the
//! official implementation on the valid frames.

use candle_core::quantized::QMatMul;
use candle_core::{D, Device, Module, Tensor};
use thiserror::Error;

use crate::config::EncoderConfig;
use crate::frontend::MelFeatures;
use crate::gguf::{GgufError, GgufModel};

/// Errors from building or running the encoder.
#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("failed to read a weight: {0}")]
    Gguf(#[from] GgufError),
    #[error("computation failed: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("tensor `{name}` has shape {found:?}, expected {expected:?}")]
    Shape {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    #[error("the number of valid frames must be positive")]
    NoFrames,
    #[error(
        "mel has {found} values, expected {expected} ({valid_frames} valid frames + 1 extra row, {n_mels} mel bins)"
    )]
    MelLength {
        found: usize,
        expected: usize,
        valid_frames: usize,
        n_mels: usize,
    },
    #[error("mel has {found} bins per frame, the encoder expects {expected}")]
    MelBins { found: usize, expected: usize },
}

/// Applies `n -> (n - 1) / 2 + 1` once (one strided convolution with kernel 3, padding 1).
fn halve(n: usize) -> usize {
    (n - 1) / 2 + 1
}

/// Number of encoder frames for `valid_frames` mel frames (`ceil(valid_frames / 8)`).
pub fn encoder_frames(valid_frames: usize, subsampling_factor: usize) -> usize {
    let mut n = valid_frames;
    for _ in 0..subsampling_factor.trailing_zeros() {
        n = halve(n);
    }
    n
}

/// Checks the shape of the mel input before any computation.
///
/// The mel must have `valid_frames + 1` rows of `n_mels` values (row-major), the same shape as
/// the output of the mel frontend.
#[doc(hidden)]
pub fn check_mel_input(
    mel_len: usize,
    valid_frames: usize,
    n_mels: usize,
    expected_n_mels: usize,
) -> Result<(), EncoderError> {
    if valid_frames == 0 {
        return Err(EncoderError::NoFrames);
    }
    if n_mels != expected_n_mels {
        return Err(EncoderError::MelBins {
            found: n_mels,
            expected: expected_n_mels,
        });
    }
    let expected = (valid_frames + 1) * n_mels;
    if mel_len != expected {
        return Err(EncoderError::MelLength {
            found: mel_len,
            expected,
            valid_frames,
            n_mels,
        });
    }
    Ok(())
}

fn load(model: &GgufModel, name: &str, shape: &[usize]) -> Result<Tensor, EncoderError> {
    let tensor = model.tensor(name)?;
    if tensor.dims() != shape {
        return Err(EncoderError::Shape {
            name: name.to_string(),
            expected: shape.to_vec(),
            found: tensor.dims().to_vec(),
        });
    }
    Ok(tensor.clone())
}

/// The right-hand side of a linear layer: an f32 weight kept in the layout of its matrix
/// product, or a quantized weight multiplied as quantized blocks.
///
/// The f32 case runs the same `matmul` as before the quantized weights were supported.
pub(crate) enum Matrix {
    /// The transposed weight, (in, out).
    F32(Tensor),
    /// A Q8_0 weight of shape (out, in).
    Quantized(QMatMul),
}

impl Matrix {
    /// `x @ weight^T` for `x` of shape (rows, in) or (batch, rows, in).
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        match self {
            Self::F32(weight_t) => x.matmul(weight_t),
            Self::Quantized(weight) => weight.forward(&x.contiguous()?),
        }
    }
}

/// Loads a 2-D weight of shape `shape` (out, in) as a [`Matrix`].
///
/// A Q8_0 tensor stays quantized. An f32 tensor is transposed, and copied into a contiguous
/// tensor when `contiguous` is set.
fn load_matrix(
    model: &GgufModel,
    name: &str,
    shape: &[usize],
    contiguous: bool,
) -> Result<Matrix, EncoderError> {
    load_matrix_checked(model, name, contiguous, &|dims| {
        if dims == shape {
            Ok(())
        } else {
            Err(EncoderError::Shape {
                name: name.to_string(),
                expected: shape.to_vec(),
                found: dims.to_vec(),
            })
        }
    })
}

/// Like [`load_matrix`], with the shape checked by `check`.
///
/// The tensor is read from the file once: the quantized tensor that was read is the operand.
fn load_matrix_checked(
    model: &GgufModel,
    name: &str,
    contiguous: bool,
    check: &dyn Fn(&[usize]) -> Result<(), EncoderError>,
) -> Result<Matrix, EncoderError> {
    if let Some(quantized) = model.qtensor(name)? {
        check(quantized.shape().dims())?;
        return Ok(Matrix::Quantized(QMatMul::from_arc(quantized)?));
    }
    let weight = model.tensor(name)?;
    check(weight.dims())?;
    let weight_t = weight.t()?;
    Ok(Matrix::F32(if contiguous {
        weight_t.contiguous()?
    } else {
        weight_t
    }))
}

struct Conv2d {
    weight: Tensor,
    bias: Tensor,
    groups: usize,
    stride: usize,
    padding: usize,
}

impl Conv2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        if self.groups > 1 {
            return depthwise_conv2d(x, &self.weight, &self.bias, self.stride, self.padding);
        }
        let y = x.conv2d(&self.weight, self.padding, self.stride, 1, self.groups)?;
        y.broadcast_add(&self.bias.reshape((1, (), 1, 1))?)
    }
}

/// Encoder frames per slice of the subsampling convolutions.
const SUBSAMPLING_CHUNK_FRAMES: usize = 64;
/// Mel frames per encoder frame: the product of the strides of the three stride 2 convolutions.
/// The slicing in `Subsampler::convolve_in_chunks` assumes exactly three such convolutions.
const SUBSAMPLING_FACTOR: usize = 8;
/// Number of stride 2 convolutions in the subsampling.
const SUBSAMPLING_STRIDE_STEPS: usize = 3;
/// Mel frames added before and after each slice. With three convolutions of kernel 3, stride 2
/// and padding 1, the zero padding at the edge of a slice changes at most one output frame
/// from that edge, so 16 mel frames (2 encoder frames, which are dropped) keep every kept frame
/// equal to the one computed on the whole input.
const SUBSAMPLING_OVERLAP_FRAMES: usize = 16;

struct Subsampler {
    conv0: Conv2d,
    depthwise1: Conv2d,
    pointwise1: Conv2d,
    depthwise2: Conv2d,
    pointwise2: Conv2d,
    out: Matrix,
    out_bias: Tensor,
}

impl Subsampler {
    fn load(model: &GgufModel, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let c = config.subsampling_conv_channels;
        let k = config.subsampling_conv_kernel_size;
        let stride = config.subsampling_conv_stride;
        let conv = |index: usize, shape: &[usize], groups: usize, strided: bool| {
            Ok::<_, EncoderError>(Conv2d {
                weight: load(
                    model,
                    &format!("encoder.pre_encode.conv.{index}.weight"),
                    shape,
                )?,
                bias: load(
                    model,
                    &format!("encoder.pre_encode.conv.{index}.bias"),
                    &[c],
                )?,
                groups,
                stride: if strided { stride } else { 1 },
                padding: if strided { k / 2 } else { 0 },
            })
        };
        let mut width = config.num_mel_bins;
        for _ in 0..config.subsampling_factor.trailing_zeros() {
            width = halve(width);
        }
        Ok(Self {
            conv0: conv(0, &[c, 1, k, k], 1, true)?,
            depthwise1: conv(2, &[c, 1, k, k], c, true)?,
            pointwise1: conv(3, &[c, c, 1, 1], 1, false)?,
            depthwise2: conv(5, &[c, 1, k, k], c, true)?,
            pointwise2: conv(6, &[c, c, 1, 1], 1, false)?,
            out: load_matrix(
                model,
                "encoder.pre_encode.out.weight",
                &[config.hidden_size, c * width],
                false,
            )?,
            out_bias: load(model, "encoder.pre_encode.out.bias", &[config.hidden_size])?,
        })
    }

    /// `x` is (1, 1, frames, mel bins). Returns (encoder frames, hidden size).
    ///
    /// The convolutions run on `SUBSAMPLING_CHUNK_FRAMES` encoder frames at a time, so the
    /// temporary tensors do not grow with the length of the input. The last linear layer runs
    /// once on the concatenated result.
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let flat = self.convolve_in_chunks(x)?;
        self.out.forward(&flat)?.broadcast_add(&self.out_bias)
    }

    /// Like [`Subsampler::forward`] but runs the convolutions on the whole input at once.
    fn forward_unchunked(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let flat = self.convs(x)?;
        self.out.forward(&flat)?.broadcast_add(&self.out_bias)
    }

    /// Returns the (encoder frames, channels * width) input of the last linear layer.
    fn convolve_in_chunks(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let total = x.dim(2)?;
        let out_frames = (0..SUBSAMPLING_STRIDE_STEPS).fold(total, |n, _| halve(n));
        let mut parts = Vec::with_capacity(out_frames.div_ceil(SUBSAMPLING_CHUNK_FRAMES));
        let mut first = 0;
        while first < out_frames {
            let end = (first + SUBSAMPLING_CHUNK_FRAMES).min(out_frames);
            // Both bounds are multiples of SUBSAMPLING_FACTOR (except the clamp at the end of
            // the input), so output frame `first` of the whole input is output frame
            // `first - start / SUBSAMPLING_FACTOR` of the slice.
            let start = (SUBSAMPLING_FACTOR * first).saturating_sub(SUBSAMPLING_OVERLAP_FRAMES);
            let stop = (SUBSAMPLING_FACTOR * end + SUBSAMPLING_OVERLAP_FRAMES).min(total);
            let y = self.convs(&x.narrow(2, start, stop - start)?)?;
            parts.push(y.narrow(0, first - start / SUBSAMPLING_FACTOR, end - first)?);
            first = end;
        }
        Tensor::cat(&parts, 0)
    }

    /// The convolutions of one slice. Returns (frames, channels * width).
    fn convs(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let x = self.conv0.forward(x)?.silu()?;
        let x = self
            .pointwise1
            .forward(&self.depthwise1.forward(&x)?)?
            .silu()?;
        let x = self
            .pointwise2
            .forward(&self.depthwise2.forward(&x)?)?
            .silu()?;
        // (1, channels, frames, width) -> (frames, channels * width), channel as the slower index.
        let (_, channels, frames, width) = x.dims4()?;
        x.squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((frames, channels * width))
    }
}

const BATCH_NORM_EPS: f64 = 1e-5;

struct Linear {
    weight: Matrix,
    bias: Option<Tensor>,
}

impl Linear {
    fn load(
        model: &GgufModel,
        prefix: &str,
        out: usize,
        input: usize,
        bias: bool,
    ) -> Result<Self, EncoderError> {
        Ok(Self {
            weight: load_matrix(model, &format!("{prefix}.weight"), &[out, input], true)?,
            bias: if bias {
                Some(load(model, &format!("{prefix}.bias"), &[out])?)
            } else {
                None
            },
        })
    }

    /// Like [`Linear::load`] for a kernel-size-1 `Conv1d` weight of shape (out, in, 1).
    fn load_pointwise(
        model: &GgufModel,
        prefix: &str,
        out: usize,
        input: usize,
    ) -> Result<Self, EncoderError> {
        let weight = load(model, &format!("{prefix}.weight"), &[out, input, 1])?;
        Ok(Self {
            weight: Matrix::F32(weight.reshape((out, input))?.t()?.contiguous()?),
            bias: Some(load(model, &format!("{prefix}.bias"), &[out])?),
        })
    }

    /// `x` is (frames, in).
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let y = self.weight.forward(x)?;
        match &self.bias {
            Some(bias) => y.broadcast_add(bias),
            None => Ok(y),
        }
    }
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn load(model: &GgufModel, name: &str, size: usize, eps: f64) -> Result<Self, EncoderError> {
        Ok(Self {
            weight: load(model, name, &[size])?,
            eps,
        })
    }

    /// Normalizes over the last dimension: `x * rsqrt(mean(x^2) + eps) * weight`.
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
        let scale = (mean_sq + self.eps)?.sqrt()?.recip()?;
        x.broadcast_mul(&scale)?.broadcast_mul(&self.weight)
    }
}

/// Softmax over the last dimension, subtracting the maximum before the exponential.
fn softmax_last(x: &Tensor) -> Result<Tensor, candle_core::Error> {
    let max = x.max_keepdim(D::Minus1)?;
    let exp = x.broadcast_sub(&max)?.exp()?;
    let sum = exp.sum_keepdim(D::Minus1)?;
    exp.broadcast_div(&sum)
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: &Tensor) -> Result<Tensor, candle_core::Error> {
    (x.neg()?.exp()? + 1.0)?.recip()
}

/// Depthwise 1-D convolution with stride 1 and zero padding on both sides.
///
/// `x` is (channels, length) and `weight` is (channels, 1, kernel). The output is
/// (channels, length + 2 * padding - kernel + 1). It computes the same values as a candle
/// `conv1d` with `groups = channels`, as a sum over kernel positions of shifted inputs
/// multiplied by the weight, which is faster than candle's grouped convolution.
#[doc(hidden)]
pub fn depthwise_conv1d(
    x: &Tensor,
    weight: &Tensor,
    padding: usize,
) -> Result<Tensor, candle_core::Error> {
    let (channels, length) = x.dims2()?;
    let (_, _, kernel) = weight.dims3()?;
    let out_len = (length + 2 * padding + 1)
        .checked_sub(kernel)
        .filter(|&n| n > 0)
        .ok_or_else(|| candle_core::Error::Msg("input is shorter than the kernel".into()))?;
    let weight = weight.reshape((channels, kernel))?;
    let padded = x.pad_with_zeros(1, padding, padding)?;
    let mut acc: Option<Tensor> = None;
    for k in 0..kernel {
        let term = padded
            .narrow(1, k, out_len)?
            .broadcast_mul(&weight.narrow(1, k, 1)?)?;
        acc = Some(match acc {
            Some(a) => (a + term)?,
            None => term,
        });
    }
    acc.ok_or_else(|| candle_core::Error::Msg("kernel size is 0".into()))
}

/// Depthwise 2-D convolution (one filter per channel) with a bias.
///
/// `x` is (1, channels, height, width), `weight` is (channels, 1, kh, kw) and `bias` is
/// (channels). The output is (1, channels, out_height, out_width), the same as a candle
/// `conv2d` with `groups = channels` followed by adding the bias.
/// Each output sums `input * weight` over the kernel rows then columns and adds the bias last,
/// without fused multiply-add, and the channels are split across threads.
/// candle calls a convolution per group, which is slow for a depthwise convolution.
#[doc(hidden)]
pub fn depthwise_conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    stride: usize,
    padding: usize,
) -> Result<Tensor, candle_core::Error> {
    let err = |message: &str| candle_core::Error::Msg(message.into());
    let (batch, channels, height, width) = x.dims4()?;
    let (weight_channels, weight_groups, kh, kw) = weight.dims4()?;
    if batch != 1 || weight_channels != channels || weight_groups != 1 {
        return Err(err(
            "depthwise_conv2d: input and weight shapes do not match",
        ));
    }
    if bias.dims() != [channels] {
        return Err(err(
            "depthwise_conv2d: bias must have one value per channel",
        ));
    }
    if stride == 0 || kh == 0 || kw == 0 {
        return Err(err("depthwise_conv2d: stride and kernel must be positive"));
    }
    let out_size = |size: usize, kernel: usize| {
        (size + 2 * padding)
            .checked_sub(kernel)
            .map(|n| n / stride + 1)
            .ok_or_else(|| err("depthwise_conv2d: padded input is smaller than the kernel"))
    };
    let (out_h, out_w) = (out_size(height, kh)?, out_size(width, kw)?);
    let input = x.flatten_all()?.to_vec1::<f32>()?;
    let weights = weight.flatten_all()?.to_vec1::<f32>()?;
    let biases = bias.to_vec1::<f32>()?;
    let plane = out_h * out_w;
    let mut output = vec![0f32; channels * plane];
    let per_thread = channels.div_ceil(candle_core::utils::get_num_threads().max(1));
    let compute = |first: usize, out: &mut [f32]| {
        for (offset, out_plane) in out.chunks_mut(plane).enumerate() {
            let c = first + offset;
            let src = &input[c * height * width..(c + 1) * height * width];
            let filter = &weights[c * kh * kw..(c + 1) * kh * kw];
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut acc: Option<f32> = None;
                    for ky in 0..kh {
                        let Some(iy) = (oy * stride + ky).checked_sub(padding) else {
                            continue;
                        };
                        if iy >= height {
                            continue;
                        }
                        for kx in 0..kw {
                            let Some(ix) = (ox * stride + kx).checked_sub(padding) else {
                                continue;
                            };
                            if ix >= width {
                                continue;
                            }
                            let term = src[iy * width + ix] * filter[ky * kw + kx];
                            acc = Some(acc.map_or(term, |a| a + term));
                        }
                    }
                    out_plane[oy * out_w + ox] = acc.unwrap_or(0.0) + biases[c];
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for (index, out) in output.chunks_mut(per_thread * plane).enumerate() {
            let compute = &compute;
            scope.spawn(move || compute(index * per_thread, out));
        }
    });
    Tensor::from_vec(output, (1, channels, out_h, out_w), x.device())
}

struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn load(model: &GgufModel, prefix: &str, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let h = config.hidden_size;
        let m = config.intermediate_size;
        Ok(Self {
            gate: Linear::load(model, &format!("{prefix}.gate_proj"), m, h, true)?,
            up: Linear::load(model, &format!("{prefix}.up_proj"), m, h, true)?,
            down: Linear::load(model, &format!("{prefix}.down_proj"), h, m, true)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let gated = (self.gate.forward(x)?.silu()? * self.up.forward(x)?)?;
        self.down.forward(&gated)
    }
}

struct SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    head_dim: usize,
}

impl SelfAttention {
    fn load(model: &GgufModel, prefix: &str, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let h = config.hidden_size;
        let head_dim = h / config.num_attention_heads;
        let eps = config.rms_norm_eps;
        Ok(Self {
            q: Linear::load(model, &format!("{prefix}.linear_q"), h, h, false)?,
            k: Linear::load(model, &format!("{prefix}.linear_k"), h, h, false)?,
            v: Linear::load(model, &format!("{prefix}.linear_v"), h, h, false)?,
            out: Linear::load(model, &format!("{prefix}.linear_out"), h, h, true)?,
            q_norm: RmsNorm::load(model, &format!("{prefix}.q_norm.weight"), head_dim, eps)?,
            k_norm: RmsNorm::load(model, &format!("{prefix}.k_norm.weight"), head_dim, eps)?,
            heads: config.num_attention_heads,
            head_dim,
        })
    }

    /// (frames, hidden) -> (heads, frames, head dim).
    fn split_heads(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let frames = x.dim(0)?;
        x.reshape((frames, self.heads, self.head_dim))?
            .transpose(0, 1)?
            .contiguous()
    }

    fn forward(&self, x: &Tensor, rope: &Rope) -> Result<Tensor, candle_core::Error> {
        let frames = x.dim(0)?;
        let q = self
            .q_norm
            .forward(&self.split_heads(&self.q.forward(x)?)?)?;
        let k = self
            .k_norm
            .forward(&self.split_heads(&self.k.forward(x)?)?)?;
        let v = self.split_heads(&self.v.forward(x)?)?;
        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;
        let scores =
            (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (self.head_dim as f64).sqrt())?;
        let context = softmax_last(&scores)?.matmul(&v)?;
        let context = context
            .transpose(0, 1)?
            .contiguous()?
            .reshape((frames, self.heads * self.head_dim))?;
        self.out.forward(&context)
    }
}

/// Cosine and sine tables of the rotary position embedding, (frames, head dim).
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(frames: usize, head_dim: usize, theta: f64) -> Result<Self, candle_core::Error> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|k| (1.0 / theta.powf(2.0 * k as f64 / head_dim as f64)) as f32)
            .collect();
        let mut cos = Vec::with_capacity(frames * head_dim);
        let mut sin = Vec::with_capacity(frames * head_dim);
        for position in 0..frames {
            let angles: Vec<f32> = inv_freq.iter().map(|f| position as f32 * f).collect();
            // emb = concat(freqs, freqs)
            cos.extend(angles.iter().chain(&angles).map(|a| a.cos()));
            sin.extend(angles.iter().chain(&angles).map(|a| a.sin()));
        }
        let device = Device::Cpu;
        Ok(Self {
            cos: Tensor::from_vec(cos, (frames, head_dim), &device)?,
            sin: Tensor::from_vec(sin, (frames, head_dim), &device)?,
        })
    }

    /// `x` is (heads, frames, head dim); applies the rotate-half form.
    fn apply(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let half = x.dim(D::Minus1)? / 2;
        let rotated = Tensor::cat(
            &[
                &x.narrow(D::Minus1, half, half)?.neg()?,
                &x.narrow(D::Minus1, 0, half)?,
            ],
            D::Minus1,
        )?;
        x.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?
    }
}

struct ConvModule {
    pointwise1: Linear,
    depthwise_weight: Tensor,
    depthwise_bias: Tensor,
    padding: usize,
    /// Per-channel scale and shift of the inference-mode batch norm, (channels, 1).
    bn_scale: Tensor,
    bn_shift: Tensor,
    pointwise2: Linear,
}

impl ConvModule {
    fn load(model: &GgufModel, prefix: &str, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let h = config.hidden_size;
        let k = config.conv_kernel_size;
        let get = |name: &str| load(model, &format!("{prefix}.batch_norm.{name}"), &[h]);
        let (weight, bias, mean, var) = (
            get("weight")?,
            get("bias")?,
            get("running_mean")?,
            get("running_var")?,
        );
        let scale = (weight / (var + BATCH_NORM_EPS)?.sqrt()?)?;
        let shift = (bias - (mean * &scale)?)?;
        Ok(Self {
            pointwise1: Linear::load_pointwise(
                model,
                &format!("{prefix}.pointwise_conv1"),
                2 * h,
                h,
            )?,
            depthwise_weight: load(
                model,
                &format!("{prefix}.depthwise_conv.weight"),
                &[h, 1, k],
            )?,
            depthwise_bias: load(model, &format!("{prefix}.depthwise_conv.bias"), &[h])?
                .reshape((h, 1))?,
            padding: (k - 1) / 2,
            bn_scale: scale.reshape((h, 1))?,
            bn_shift: shift.reshape((h, 1))?,
            pointwise2: Linear::load_pointwise(model, &format!("{prefix}.pointwise_conv2"), h, h)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let projected = self.pointwise1.forward(x)?;
        let half = projected.dim(1)? / 2;
        let glu = (projected.narrow(1, 0, half)? * sigmoid(&projected.narrow(1, half, half)?)?)?;
        // (frames, channels) -> (channels, frames)
        let y = depthwise_conv1d(
            &glu.t()?.contiguous()?,
            &self.depthwise_weight,
            self.padding,
        )?
        .broadcast_add(&self.depthwise_bias)?;
        let y = y
            .broadcast_mul(&self.bn_scale)?
            .broadcast_add(&self.bn_shift)?
            .silu()?;
        self.pointwise2.forward(&y.t()?.contiguous()?)
    }
}

struct Block {
    norm_ff1: RmsNorm,
    ff1: FeedForward,
    norm_att: RmsNorm,
    attention: SelfAttention,
    norm_conv: RmsNorm,
    conv: ConvModule,
    norm_ff2: RmsNorm,
    ff2: FeedForward,
}

impl Block {
    fn load(model: &GgufModel, index: usize, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let p = format!("encoder.layers.{index}");
        let h = config.hidden_size;
        let eps = config.rms_norm_eps;
        let norm = |name: &str| RmsNorm::load(model, &format!("{p}.{name}.weight"), h, eps);
        Ok(Self {
            norm_ff1: norm("norm_feed_forward1")?,
            ff1: FeedForward::load(model, &format!("{p}.feed_forward1"), config)?,
            norm_att: norm("norm_self_att")?,
            attention: SelfAttention::load(model, &format!("{p}.self_attn"), config)?,
            norm_conv: norm("norm_conv")?,
            conv: ConvModule::load(model, &format!("{p}.conv"), config)?,
            norm_ff2: norm("norm_feed_forward2")?,
            ff2: FeedForward::load(model, &format!("{p}.feed_forward2"), config)?,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Rope) -> Result<Tensor, candle_core::Error> {
        let x = (x + (self.ff1.forward(&self.norm_ff1.forward(x)?)? * 0.5)?)?;
        let x = (&x + self.attention.forward(&self.norm_att.forward(&x)?, rope)?)?;
        let x = (&x + self.conv.forward(&self.norm_conv.forward(&x)?)?)?;
        &x + (self.ff2.forward(&self.norm_ff2.forward(&x)?)? * 0.5)?
    }
}

/// The intermediate outputs of the encoder, for comparing with the official implementation.
#[doc(hidden)]
pub struct EncoderTrace {
    /// Output of the subsampling, (encoder frames, hidden size).
    pub subsampler: Tensor,
    /// Output of each conformer block, (encoder frames, hidden size).
    pub layers: Vec<Tensor>,
    /// Output of `encoder.final_norm`.
    pub out_norm: Tensor,
    /// Output of the encoder bridge, (encoder frames, bridge size).
    pub bridge: Tensor,
}

/// The encoder, holding the weights it uses.
pub struct Encoder {
    config: EncoderConfig,
    subsampler: Subsampler,
    blocks: Vec<Block>,
    final_norm: RmsNorm,
    /// `transf_decoder._decoder.encoder_bridge.weight`, (bridge size, hidden).
    bridge: Matrix,
}

const BRIDGE_NAME: &str = "transf_decoder._decoder.encoder_bridge.weight";

impl Encoder {
    /// Builds the encoder from the weights of a GGUF file.
    ///
    /// Returns an error naming the tensor when a tensor is missing or its shape does not match
    /// the settings. The returned encoder keeps only the tensors it uses, so the model can be
    /// dropped afterwards. It includes the bridge from the encoder width to the decoder width,
    /// whose tensor name starts with `transf_decoder.`.
    pub fn from_gguf(model: &GgufModel, config: &EncoderConfig) -> Result<Self, EncoderError> {
        let blocks = (0..config.num_hidden_layers)
            .map(|i| Block::load(model, i, config))
            .collect::<Result<Vec<_>, _>>()?;
        let hidden = config.hidden_size;
        let bridge = load_matrix_checked(model, BRIDGE_NAME, true, &|dims| {
            if dims.len() == 2 && dims[1] == hidden {
                Ok(())
            } else {
                Err(EncoderError::Shape {
                    name: BRIDGE_NAME.to_string(),
                    expected: vec![0, hidden],
                    found: dims.to_vec(),
                })
            }
        })?;
        Ok(Self {
            config: config.clone(),
            subsampler: Subsampler::load(model, config)?,
            blocks,
            final_norm: RmsNorm::load(
                model,
                "encoder.final_norm.weight",
                config.hidden_size,
                config.rms_norm_eps,
            )?,
            bridge,
        })
    }

    /// The settings the encoder was built with.
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    fn subsample(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
    ) -> Result<Tensor, EncoderError> {
        check_mel_input(mel.len(), valid_frames, n_mels, self.config.num_mel_bins)?;
        let x = Tensor::from_slice(
            &mel[..valid_frames * n_mels],
            (1, 1, valid_frames, n_mels),
            &Device::Cpu,
        )?;
        Ok(self.subsampler.forward(&x)?)
    }

    /// Like [`Self::subsampling`] but runs the convolutions on the whole input at once.
    #[doc(hidden)]
    pub fn subsampling_unchunked(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
    ) -> Result<Tensor, EncoderError> {
        check_mel_input(mel.len(), valid_frames, n_mels, self.config.num_mel_bins)?;
        let x = Tensor::from_slice(
            &mel[..valid_frames * n_mels],
            (1, 1, valid_frames, n_mels),
            &Device::Cpu,
        )?;
        Ok(self.subsampler.forward_unchunked(&x)?)
    }

    /// Output of the subsampling, (encoder frames, hidden size).
    ///
    /// `mel` is row-major with `valid_frames + 1` rows of `n_mels` values; only the first
    /// `valid_frames` rows are used.
    #[doc(hidden)]
    pub fn subsampling(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
    ) -> Result<Tensor, EncoderError> {
        self.subsample(mel, valid_frames, n_mels)
    }

    /// Runs the encoder and returns every intermediate output.
    #[doc(hidden)]
    pub fn forward_trace(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
    ) -> Result<EncoderTrace, EncoderError> {
        self.forward_trace_with(mel, valid_frames, n_mels, &mut |_| {})
    }

    /// Like [`Self::forward_trace`], and calls `on_stage` with the name of each stage right
    /// after it is computed: `subsampling`, `layer_0` and the following layers, `final_norm`
    /// and `bridge`. The computation is the same as in [`Self::encode`].
    #[doc(hidden)]
    pub fn forward_trace_with(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
        on_stage: &mut dyn FnMut(&str),
    ) -> Result<EncoderTrace, EncoderError> {
        let subsampler = self.subsample(mel, valid_frames, n_mels)?;
        on_stage("subsampling");
        let frames = subsampler.dim(0)?;
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        let rope = Rope::new(frames, head_dim, self.config.rope_theta)?;
        let mut x = subsampler.clone();
        let mut layers = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &rope)?;
            layers.push(x.clone());
            on_stage(&format!("layer_{i}"));
        }
        let out_norm = self.final_norm.forward(&x)?;
        on_stage("final_norm");
        let bridge = self.bridge.forward(&out_norm)?;
        on_stage("bridge");
        Ok(EncoderTrace {
            subsampler,
            layers,
            out_norm,
            bridge,
        })
    }

    /// Computes the encoder output for one chunk, after the encoder bridge.
    ///
    /// `mel` is row-major with `valid_frames + 1` rows of `n_mels` values (the output of the
    /// mel frontend); only the first `valid_frames` rows are used. The result is
    /// (`ceil(valid_frames / 8)`, bridge size).
    pub fn encode(
        &self,
        mel: &[f32],
        valid_frames: usize,
        n_mels: usize,
    ) -> Result<Tensor, EncoderError> {
        Ok(self.forward_trace(mel, valid_frames, n_mels)?.bridge)
    }

    /// Computes the encoder output for the mel features of the frontend.
    pub fn encode_features(&self, features: &MelFeatures) -> Result<Tensor, EncoderError> {
        self.encode(
            &features.mel,
            features.valid_frames,
            self.config.num_mel_bins,
        )
    }
}
