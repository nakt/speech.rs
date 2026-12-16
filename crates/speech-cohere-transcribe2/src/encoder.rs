//! The encoder of Cohere Transcribe 2, computed on the CPU in f32 with `candle-core`.
//!
//! The encoder takes the mel features of one chunk, computes only the valid frames (the
//! extra last row of the mel features is not used), and does not apply attention or
//! convolution masks. Computing only the valid frames gives the same values as the
//! official implementation on the valid frames.

use candle_core::{Device, Tensor};
use thiserror::Error;

use crate::config::EncoderConfig;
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

struct Conv2d {
    weight: Tensor,
    bias: Tensor,
    groups: usize,
    stride: usize,
    padding: usize,
}

impl Conv2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
        let y = x.conv2d(&self.weight, self.padding, self.stride, 1, self.groups)?;
        y.broadcast_add(&self.bias.reshape((1, (), 1, 1))?)
    }
}

struct Subsampler {
    conv0: Conv2d,
    depthwise1: Conv2d,
    pointwise1: Conv2d,
    depthwise2: Conv2d,
    pointwise2: Conv2d,
    out_weight: Tensor,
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
            out_weight: load(
                model,
                "encoder.pre_encode.out.weight",
                &[config.hidden_size, c * width],
            )?,
            out_bias: load(model, "encoder.pre_encode.out.bias", &[config.hidden_size])?,
        })
    }

    /// `x` is (1, 1, frames, mel bins). Returns (encoder frames, hidden size).
    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::Error> {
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
        let x = x
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((frames, channels * width))?;
        x.matmul(&self.out_weight.t()?)?
            .broadcast_add(&self.out_bias)
    }
}

/// The encoder, holding the weights it uses.
pub struct Encoder {
    config: EncoderConfig,
    subsampler: Subsampler,
}

impl Encoder {
    /// Builds the encoder from the weights of a GGUF file.
    ///
    /// Returns an error naming the tensor when a tensor is missing or its shape does not match
    /// the settings. The returned encoder keeps only the tensors it uses, so the model can be
    /// dropped afterwards.
    pub fn from_gguf(model: &GgufModel, config: &EncoderConfig) -> Result<Self, EncoderError> {
        Ok(Self {
            config: config.clone(),
            subsampler: Subsampler::load(model, config)?,
        })
    }

    /// The settings the encoder was built with.
    pub fn config(&self) -> &EncoderConfig {
        &self.config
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
        check_mel_input(mel.len(), valid_frames, n_mels, self.config.num_mel_bins)?;
        let x = Tensor::from_slice(
            &mel[..valid_frames * n_mels],
            (1, 1, valid_frames, n_mels),
            &Device::Cpu,
        )?;
        Ok(self.subsampler.forward(&x)?)
    }
}
