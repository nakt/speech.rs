//! Conversion of the official safetensors files to a GGUF file.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use candle_core::quantized::gguf_file::{self, Value};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};

use crate::gguf::{
    ARCHITECTURE, FORMAT_VERSION, KEY_ARCHITECTURE, KEY_CONFIG_JSON, KEY_FORMAT_VERSION,
    KEY_GENERATION_CONFIG_JSON, KEY_MODEL_TYPE, KEY_PRECISION, KEY_PROCESSOR_CONFIG_JSON,
    KEY_TOKENIZER_JSON, MODEL_TYPE,
};

/// Name suffix of the tensors that are not converted.
///
/// A tensor is skipped only when its name ends in this suffix and its dtype is I64.
/// A tensor with this suffix and another dtype goes through the normal path.
const SKIPPED_SUFFIX: &str = "num_batches_tracked";

/// Precision of the weights in the converted file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// 32-bit floating point. Used to check agreement with the official implementation.
    #[default]
    F32,
}

impl Precision {
    fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
        }
    }
}

/// Errors from the conversion.
#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("failed to access {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse safetensors: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("tensor `{name}` has dtype {dtype:?}, which is not a supported floating-point dtype")]
    UnsupportedDtype { name: String, dtype: Dtype },
    #[error("{path} is not valid JSON: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("failed to write GGUF: {0}")]
    Candle(#[from] candle_core::Error),
}

/// Reads a JSON file and returns its text, after checking that it parses.
fn read_json_text(path: &Path) -> Result<String, ConvertError> {
    let text = std::fs::read_to_string(path).map_err(|source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str::<serde_json::Value>(&text).map_err(|source| ConvertError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(text)
}

fn to_f32(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<f32>, ConvertError> {
    let out = match dtype {
        Dtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Dtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b).to_f32())
            .collect(),
        Dtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b).to_f32())
            .collect(),
        Dtype::F64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b) as f32)
            .collect(),
        _ => {
            return Err(ConvertError::UnsupportedDtype {
                name: name.to_string(),
                dtype,
            });
        }
    };
    Ok(out)
}

/// Converts the official files in `model_dir` to a GGUF file at `output`.
///
/// Reads `model.safetensors`, `config.json`, `processor_config.json`,
/// `generation_config.json` and `tokenizer.json`.
/// Every floating-point tensor is written as f32 under its official name.
/// A rank-0 (scalar) tensor is written with shape `[1]`, because GGUF cannot hold scalars.
/// Tensors whose name ends in `num_batches_tracked` and whose dtype is I64 are skipped.
/// Any other tensor that is not floating point stops the conversion.
/// Returns the number of tensors written.
pub fn convert_to_gguf(
    model_dir: &Path,
    output: &Path,
    precision: Precision,
) -> Result<usize, ConvertError> {
    let config = read_json_text(&model_dir.join("config.json"))?;
    let processor_config = read_json_text(&model_dir.join("processor_config.json"))?;
    let generation_config = read_json_text(&model_dir.join("generation_config.json"))?;
    let tokenizer = read_json_text(&model_dir.join("tokenizer.json"))?;

    let weights_path = model_dir.join("model.safetensors");
    let bytes = std::fs::read(&weights_path).map_err(|source| ConvertError::Io {
        path: weights_path.clone(),
        source,
    })?;
    let safetensors = SafeTensors::deserialize(&bytes)?;

    let mut names: Vec<String> = Vec::new();
    let mut qtensors: Vec<QTensor> = Vec::new();
    let mut entries = safetensors.tensors();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, view) in entries {
        if name.ends_with(SKIPPED_SUFFIX) && view.dtype() == Dtype::I64 {
            continue;
        }
        let values = to_f32(&name, view.dtype(), view.data())?;
        // GGUF cannot hold rank-0 tensors, so a scalar is stored with shape [1].
        let shape = match view.shape() {
            [] => vec![1],
            dims => dims.to_vec(),
        };
        let tensor = Tensor::from_vec(values, shape, &Device::Cpu)?;
        qtensors.push(QTensor::quantize(&tensor, GgmlDType::F32)?);
        names.push(name);
    }

    let metadata: Vec<(&str, Value)> = vec![
        (KEY_ARCHITECTURE, Value::String(ARCHITECTURE.to_string())),
        (KEY_MODEL_TYPE, Value::String(MODEL_TYPE.to_string())),
        (KEY_FORMAT_VERSION, Value::U32(FORMAT_VERSION)),
        (KEY_PRECISION, Value::String(precision.as_str().to_string())),
        (KEY_CONFIG_JSON, Value::String(config)),
        (KEY_PROCESSOR_CONFIG_JSON, Value::String(processor_config)),
        (KEY_GENERATION_CONFIG_JSON, Value::String(generation_config)),
        (KEY_TOKENIZER_JSON, Value::String(tokenizer)),
    ];
    let metadata_refs: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = names
        .iter()
        .map(String::as_str)
        .zip(qtensors.iter())
        .collect();

    let io = |source| ConvertError::Io {
        path: output.to_path_buf(),
        source,
    };
    let mut writer = BufWriter::new(File::create(output).map_err(io)?);
    gguf_file::write(&mut writer, &metadata_refs, &tensor_refs)?;
    writer.flush().map_err(io)?;
    Ok(names.len())
}
