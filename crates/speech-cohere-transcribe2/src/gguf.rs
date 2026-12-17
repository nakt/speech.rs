//! Layout of the GGUF file written by the converter, and a reader for it.
//!
//! The format is specific to this project.
//! Tensor names are the names used in the official `model.safetensors`.
//! The metadata keys are listed in `docs/models/cohere-transcribe2.md`.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::{Arc, Mutex};

use candle_core::quantized::gguf_file::{Content, TensorInfo, Value};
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

/// A GGUF file produced by the converter.
///
/// The metadata and the tensor table are held in memory.
/// Tensor values stay in the file and are read one tensor at a time when they are asked for.
pub struct GgufModel {
    content: Content,
    reader: Mutex<BufReader<File>>,
}

impl GgufModel {
    /// Reads the metadata and the tensor table, on the CPU.
    ///
    /// Tensor values are not read here. Each call of [`Self::tensor`], [`Self::qmatmul`] or
    /// [`Self::qtensor`] reads that tensor from the file, so asking for the same tensor twice
    /// reads it twice. F32 tensors are returned as f32 `Tensor`s and Q8_0 tensors stay quantized.
    /// Any other tensor type is an error, and so is a file that is shorter than a tensor's
    /// position and size.
    ///
    /// The model type and format version are checked before the tensor table is checked.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let io = |source| GgufError::Io {
            path: path.display().to_string(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let mut reader = BufReader::new(file);
        let content = Content::read(&mut reader)?;
        // Check the kind and version before checking the tensor table.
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
        for (name, info) in &content.tensor_infos {
            match info.ggml_dtype {
                GgmlDType::F32 | GgmlDType::Q8_0 => {}
                other => {
                    return Err(GgufError::UnsupportedTensorType {
                        name: name.clone(),
                        dtype: format!("{other:?}"),
                    });
                }
            }
            let block_size = info.ggml_dtype.block_size();
            let elems = info.shape.elem_count();
            if elems % block_size != 0 {
                return Err(GgufError::Candle(candle_core::Error::Msg(format!(
                    "tensor `{name}` has {elems} elements, not a multiple of the block size {block_size}"
                ))));
            }
            let size = (elems / block_size) as u64 * info.ggml_dtype.type_size() as u64;
            let end = content
                .tensor_data_offset
                .saturating_add(info.offset)
                .saturating_add(size);
            if end > file_len {
                return Err(GgufError::Candle(candle_core::Error::Msg(format!(
                    "tensor `{name}` ends at byte {end} but the file has {file_len} bytes"
                ))));
            }
        }
        Ok(Self {
            content,
            reader: Mutex::new(reader),
        })
    }

    /// Reads one tensor from the file, as stored.
    fn read(&self, name: &str) -> Result<QTensor, GgufError> {
        if !self.content.tensor_infos.contains_key(name) {
            return Err(GgufError::MissingTensor(name.to_string()));
        }
        let mut reader = self.reader.lock().unwrap_or_else(|e| e.into_inner());
        Ok(self.content.tensor(&mut *reader, name, &Device::Cpu)?)
    }

    fn info(&self, name: &str) -> Result<&TensorInfo, GgufError> {
        self.content
            .tensor_infos
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Returns a metadata value of any type.
    pub fn metadata(&self, key: &str) -> Option<&Value> {
        self.content.metadata.get(key)
    }

    /// Returns a string metadata value.
    pub fn string(&self, key: &str) -> Result<&str, GgufError> {
        match self.content.metadata.get(key) {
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
        match self.content.metadata.get(key) {
            None => Err(GgufError::MissingKey(key.to_string())),
            Some(Value::U32(v)) => Ok(*v),
            Some(_) => Err(GgufError::WrongType {
                key: key.to_string(),
                expected: "u32",
            }),
        }
    }

    /// Returns a tensor by its official safetensors name, as f32.
    ///
    /// The tensor is read from the file on each call. A Q8_0 tensor is dequantized.
    pub fn tensor(&self, name: &str) -> Result<Tensor, GgufError> {
        Ok(self.read(name)?.dequantize(&Device::Cpu)?)
    }

    /// Returns a matrix product operand for a 2-D weight, by its official safetensors name.
    ///
    /// An F32 tensor gives an f32 product and a Q8_0 tensor gives a product on the quantized
    /// blocks. The weight has shape `[out, in]`, so the product is `x @ weight^T`.
    /// The tensor is read from the file on each call.
    pub fn qmatmul(&self, name: &str) -> Result<QMatMul, GgufError> {
        let q = self.read(name)?;
        match q.dtype() {
            GgmlDType::F32 => Ok(QMatMul::Tensor(q.dequantize(&Device::Cpu)?)),
            _ => Ok(QMatMul::from_arc(Arc::new(q))?),
        }
    }

    /// Returns the quantized tensor for a Q8_0 tensor, and `None` for an F32 tensor.
    ///
    /// An F32 tensor is not read from the file. A Q8_0 tensor is read on each call.
    pub fn qtensor(&self, name: &str) -> Result<Option<Arc<QTensor>>, GgufError> {
        match self.info(name)?.ggml_dtype {
            GgmlDType::F32 => Ok(None),
            _ => Ok(Some(Arc::new(self.read(name)?))),
        }
    }

    /// Returns the type of a tensor as stored in the file.
    pub fn tensor_dtype(&self, name: &str) -> Result<GgmlDType, GgufError> {
        Ok(self.info(name)?.ggml_dtype)
    }

    /// Names of all tensors in the file.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.content.tensor_infos.keys().map(String::as_str)
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.content.tensor_infos.len()
    }
}
