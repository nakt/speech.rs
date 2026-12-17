//! Layout of the GGUF file written by the converter, and a reader for it.
//!
//! The format is specific to this project.
//! Tensor names are the names used in the official `model.safetensors`.
//! The metadata keys are listed in `docs/models/cohere-transcribe2.md`.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::gguf_file::{Content, Value};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Tensor};

/// `general.architecture` of the file.
pub const ARCHITECTURE: &str = "cohere_asr_v2";
/// Model kind of the file (`speech.model_type`).
pub const MODEL_TYPE: &str = "cohere-transcribe2";
/// Version of this file layout (`speech.format_version`).
pub const FORMAT_VERSION: u32 = 1;

pub const KEY_ARCHITECTURE: &str = "general.architecture";
pub const KEY_MODEL_TYPE: &str = "speech.model_type";
pub const KEY_FORMAT_VERSION: &str = "speech.format_version";
pub const KEY_PRECISION: &str = "speech.precision";
pub const KEY_CONFIG_JSON: &str = "speech.cohere_transcribe2.config_json";
pub const KEY_PROCESSOR_CONFIG_JSON: &str = "speech.cohere_transcribe2.processor_config_json";
pub const KEY_GENERATION_CONFIG_JSON: &str = "speech.cohere_transcribe2.generation_config_json";
pub const KEY_TOKENIZER_JSON: &str = "speech.cohere_transcribe2.tokenizer_json";

/// Errors from reading a GGUF file.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("failed to open {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("failed to read GGUF: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("metadata key `{0}` is missing")]
    MissingKey(String),
    #[error("metadata key `{key}` is not a {expected}")]
    WrongType { key: String, expected: &'static str },
    #[error("unsupported format version {found} (this build reads version {FORMAT_VERSION})")]
    UnsupportedVersion { found: u32 },
    #[error("unsupported model type `{found}` (this build reads `{MODEL_TYPE}`)")]
    UnsupportedModelType { found: String },
    #[error("tensor `{0}` is not in the file")]
    MissingTensor(String),
    #[error("tensor `{name}` has unsupported type {dtype} (only F32 and Q8_0 are read)")]
    UnsupportedTensorType { name: String, dtype: String },
}

/// A tensor as stored in the file: f32 values, or quantized blocks kept as they are.
enum Stored {
    F32(Tensor),
    Quantized(Arc<QTensor>),
}

/// A GGUF file produced by the converter, read into memory.
pub struct GgufModel {
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, Stored>,
}

impl GgufModel {
    /// Reads every tensor and the metadata, on the CPU.
    ///
    /// F32 tensors are held as f32 `Tensor`s and Q8_0 tensors stay quantized.
    /// Any other tensor type is an error.
    ///
    /// The model type and format version are checked before any tensor is read.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let io = |source| GgufError::Io {
            path: path.display().to_string(),
            source,
        };
        let mut reader = BufReader::new(File::open(path).map_err(io)?);
        let content = Content::read(&mut reader)?;
        // Check the kind and version before reading any tensor data.
        match content.metadata.get(KEY_MODEL_TYPE) {
            None => return Err(GgufError::MissingKey(KEY_MODEL_TYPE.to_string())),
            Some(Value::String(found)) if found == MODEL_TYPE => {}
            Some(Value::String(found)) => {
                return Err(GgufError::UnsupportedModelType {
                    found: found.clone(),
                });
            }
            Some(_) => {
                return Err(GgufError::WrongType {
                    key: KEY_MODEL_TYPE.to_string(),
                    expected: "string",
                });
            }
        }
        match content.metadata.get(KEY_FORMAT_VERSION) {
            None => return Err(GgufError::MissingKey(KEY_FORMAT_VERSION.to_string())),
            Some(Value::U32(v)) if *v == FORMAT_VERSION => {}
            Some(Value::U32(v)) => return Err(GgufError::UnsupportedVersion { found: *v }),
            Some(_) => {
                return Err(GgufError::WrongType {
                    key: KEY_FORMAT_VERSION.to_string(),
                    expected: "u32",
                });
            }
        }
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        for (name, info) in &content.tensor_infos {
            let stored = match info.ggml_dtype {
                GgmlDType::F32 => {
                    let qtensor = content.tensor(&mut reader, name, &device)?;
                    Stored::F32(qtensor.dequantize(&device)?)
                }
                GgmlDType::Q8_0 => {
                    Stored::Quantized(Arc::new(content.tensor(&mut reader, name, &device)?))
                }
                other => {
                    return Err(GgufError::UnsupportedTensorType {
                        name: name.clone(),
                        dtype: format!("{other:?}"),
                    });
                }
            };
            tensors.insert(name.clone(), stored);
        }
        let model = Self {
            metadata: content.metadata,
            tensors,
        };
        Ok(model)
    }

    /// Returns a metadata value of any type.
    pub fn metadata(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    /// Returns a string metadata value.
    pub fn string(&self, key: &str) -> Result<&str, GgufError> {
        match self.metadata.get(key) {
            None => Err(GgufError::MissingKey(key.to_string())),
            Some(Value::String(s)) => Ok(s),
            Some(_) => Err(GgufError::WrongType {
                key: key.to_string(),
                expected: "string",
            }),
        }
    }

    /// Returns a `u32` metadata value.
    pub fn u32(&self, key: &str) -> Result<u32, GgufError> {
        match self.metadata.get(key) {
            None => Err(GgufError::MissingKey(key.to_string())),
            Some(Value::U32(v)) => Ok(*v),
            Some(_) => Err(GgufError::WrongType {
                key: key.to_string(),
                expected: "u32",
            }),
        }
    }

    fn stored(&self, name: &str) -> Result<&Stored, GgufError> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Returns a tensor by its official safetensors name, as f32.
    ///
    /// A Q8_0 tensor is dequantized on each call.
    pub fn tensor(&self, name: &str) -> Result<Tensor, GgufError> {
        match self.stored(name)? {
            Stored::F32(t) => Ok(t.clone()),
            Stored::Quantized(q) => Ok(q.dequantize(&Device::Cpu)?),
        }
    }

    /// Returns a matrix product operand for a 2-D weight, by its official safetensors name.
    ///
    /// An F32 tensor gives an f32 product and a Q8_0 tensor gives a product on the quantized
    /// blocks. The weight has shape `[out, in]`, so the product is `x @ weight^T`.
    pub fn qmatmul(&self, name: &str) -> Result<QMatMul, GgufError> {
        match self.stored(name)? {
            Stored::F32(t) => Ok(QMatMul::Tensor(t.clone())),
            Stored::Quantized(q) => Ok(QMatMul::from_arc(q.clone())?),
        }
    }

    /// Returns the quantized tensor for a Q8_0 tensor, and `None` for an F32 tensor.
    pub fn qtensor(&self, name: &str) -> Result<Option<Arc<QTensor>>, GgufError> {
        match self.stored(name)? {
            Stored::F32(_) => Ok(None),
            Stored::Quantized(q) => Ok(Some(q.clone())),
        }
    }

    /// Returns the type of a tensor as stored in the file.
    pub fn tensor_dtype(&self, name: &str) -> Result<GgmlDType, GgufError> {
        match self.stored(name)? {
            Stored::F32(_) => Ok(GgmlDType::F32),
            Stored::Quantized(q) => Ok(q.dtype()),
        }
    }

    /// Names of all tensors in the file.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}
