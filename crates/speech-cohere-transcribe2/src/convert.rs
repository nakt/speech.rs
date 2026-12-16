//! Conversion of the official safetensors files to a GGUF file.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use safetensors::tensor::Metadata;
use safetensors::{Dtype, SafeTensorError};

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
    #[error("tensor `{name}` has {dims} dimensions, but GGUF readers support at most 4")]
    TooManyDims { name: String, dims: usize },
}

/// Size limit of the safetensors header, the same as the `safetensors` crate.
const MAX_HEADER_SIZE: u64 = 100_000_000;
/// GGUF magic number ("GGUF" in little-endian) and the version written.
const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 2;
/// GGUF value type codes of the metadata values this module writes.
const GGUF_TYPE_U32: u32 = 4;
const GGUF_TYPE_STRING: u32 = 8;
/// GGUF tensor type code of f32.
const GGUF_DTYPE_F32: u32 = 0;
/// Largest rank that the GGUF reader of candle accepts.
const GGUF_MAX_DIMS: usize = 4;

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

/// A metadata value of the output file.
enum MetaValue {
    U32(u32),
    Str(String),
}

/// A tensor to write: where its data is in the input and the shape it gets in the output.
struct TensorEntry {
    name: String,
    dtype: Dtype,
    /// Shape in the output. A rank-0 tensor gets `[1]`.
    shape: Vec<usize>,
    /// Number of elements.
    numel: usize,
    /// Byte range of the data in the input file.
    start: u64,
    len: usize,
}

impl TensorEntry {
    /// Size of the data in the output (f32).
    fn out_len(&self) -> usize {
        self.numel * 4
    }
}

/// Number of zero bytes that bring `size` up to a multiple of 32.
fn padding(size: usize) -> usize {
    31 - (31 + size) % 32
}

/// A writer that counts the bytes written.
struct Counter<W> {
    inner: W,
    written: usize,
}

impl<W: Write> Write for Counter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_string<W: Write>(w: &mut W, value: &str) -> std::io::Result<()> {
    w.write_all(&(value.len() as u64).to_le_bytes())?;
    w.write_all(value.as_bytes())
}

/// Writes everything before the tensor data, in the same bytes as `gguf_file::write` of candle.
fn write_gguf_header<W: Write>(
    w: &mut Counter<W>,
    metadata: &[(&str, MetaValue)],
    tensors: &[TensorEntry],
) -> std::io::Result<()> {
    w.write_all(&GGUF_MAGIC.to_le_bytes())?;
    w.write_all(&GGUF_VERSION.to_le_bytes())?;
    w.write_all(&(tensors.len() as u64).to_le_bytes())?;
    w.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for (key, value) in metadata {
        write_string(w, key)?;
        match value {
            MetaValue::U32(v) => {
                w.write_all(&GGUF_TYPE_U32.to_le_bytes())?;
                w.write_all(&v.to_le_bytes())?;
            }
            MetaValue::Str(v) => {
                w.write_all(&GGUF_TYPE_STRING.to_le_bytes())?;
                write_string(w, v)?;
            }
        }
    }
    let mut offset = 0usize;
    for tensor in tensors {
        write_string(w, &tensor.name)?;
        w.write_all(&(tensor.shape.len() as u32).to_le_bytes())?;
        for &dim in tensor.shape.iter().rev() {
            w.write_all(&(dim as u64).to_le_bytes())?;
        }
        w.write_all(&GGUF_DTYPE_F32.to_le_bytes())?;
        w.write_all(&(offset as u64).to_le_bytes())?;
        offset += tensor.out_len() + padding(tensor.out_len());
    }
    let pad = padding(w.written);
    w.write_all(&vec![0u8; pad])
}

/// Reads the header of a safetensors file and returns the tensors to convert, sorted by name.
///
/// Checks that the header is within the size limit and that every tensor range lies in the file
/// and matches its dtype and shape, so a truncated file fails before anything is written.
fn read_entries(path: &Path) -> Result<Vec<TensorEntry>, ConvertError> {
    let io = |source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::open(path).map_err(io)?;
    let file_len = file.metadata().map_err(io)?.len();
    let mut len_bytes = [0u8; 8];
    if file_len < 8 {
        return Err(SafeTensorError::HeaderTooSmall.into());
    }
    file.read_exact(&mut len_bytes).map_err(io)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len > MAX_HEADER_SIZE {
        return Err(SafeTensorError::HeaderTooLarge.into());
    }
    if header_len > file_len - 8 {
        return Err(SafeTensorError::InvalidHeaderLength.into());
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header).map_err(io)?;
    let header = std::str::from_utf8(&header).map_err(SafeTensorError::InvalidHeader)?;
    // Deserializing checks that the tensor ranges are consecutive and match dtype and shape.
    let metadata: Metadata =
        serde_json::from_str(header).map_err(SafeTensorError::InvalidHeaderDeserialization)?;
    let data_start = 8 + header_len;
    if data_start + metadata.data_len() as u64 != file_len {
        return Err(SafeTensorError::MetadataIncompleteBuffer.into());
    }

    let mut infos: Vec<_> = metadata.tensors().into_iter().collect();
    infos.sort_by(|a, b| a.0.cmp(&b.0));
    let mut entries = Vec::with_capacity(infos.len());
    for (name, info) in infos {
        if name.ends_with(SKIPPED_SUFFIX) && info.dtype == Dtype::I64 {
            continue;
        }
        if info.shape.len() > GGUF_MAX_DIMS {
            return Err(ConvertError::TooManyDims {
                name,
                dims: info.shape.len(),
            });
        }
        let (start, end) = info.data_offsets;
        entries.push(TensorEntry {
            dtype: info.dtype,
            // GGUF cannot hold rank-0 tensors, so a scalar is stored with shape [1].
            shape: if info.shape.is_empty() {
                vec![1]
            } else {
                info.shape.clone()
            },
            numel: info.shape.iter().product(),
            start: data_start + start as u64,
            len: end - start,
            name,
        });
    }
    Ok(entries)
}

/// Writes the GGUF file to `path`, converting one tensor at a time.
///
/// The file is flushed and synced before it is closed.
fn write_gguf(
    path: &Path,
    weights: &mut File,
    weights_path: &Path,
    metadata: &[(&str, MetaValue)],
    entries: &[TensorEntry],
) -> Result<(), ConvertError> {
    let io = |source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = File::create(path).map_err(io)?;
    let mut writer = Counter {
        inner: BufWriter::new(file),
        written: 0,
    };
    write_gguf_header(&mut writer, metadata, entries).map_err(io)?;
    let mut raw = Vec::new();
    for entry in entries {
        raw.resize(entry.len, 0);
        weights
            .seek(SeekFrom::Start(entry.start))
            .and_then(|_| weights.read_exact(&mut raw))
            .map_err(|source| ConvertError::Io {
                path: weights_path.to_path_buf(),
                source,
            })?;
        let values = to_f32(&entry.name, entry.dtype, &raw)?;
        let mut out = Vec::with_capacity(entry.out_len());
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&out).map_err(io)?;
        writer
            .write_all(&vec![0u8; padding(out.len())])
            .map_err(io)?;
    }
    writer.flush().map_err(io)?;
    let file = writer.inner.into_inner().map_err(|e| io(e.into_error()))?;
    file.sync_all().map_err(io)
}

/// Path of the temporary file next to `output`.
fn temp_path(output: &Path) -> PathBuf {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp{}", std::process::id()));
    output.with_file_name(name)
}

/// Converts the official files in `model_dir` to a GGUF file at `output`.
///
/// Reads `model.safetensors`, `config.json`, `processor_config.json`,
/// `generation_config.json` and `tokenizer.json`.
/// Every floating-point tensor is written as f32 under its official name.
/// A rank-0 (scalar) tensor is written with shape `[1]`, because GGUF cannot hold scalars.
/// Tensors whose name ends in `num_batches_tracked` and whose dtype is I64 are skipped.
/// Any other tensor that is not floating point stops the conversion,
/// and so does a tensor with more than 4 dimensions.
///
/// Only the header of `model.safetensors` is read up front, and the tensors are read and written
/// one at a time. The output is written to a temporary file next to `output` and renamed
/// to `output` at the end. On failure the temporary file is removed and `output` is not changed.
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
    let entries = read_entries(&weights_path)?;
    let mut weights = File::open(&weights_path).map_err(|source| ConvertError::Io {
        path: weights_path.clone(),
        source,
    })?;

    let metadata = vec![
        (KEY_ARCHITECTURE, MetaValue::Str(ARCHITECTURE.to_string())),
        (KEY_MODEL_TYPE, MetaValue::Str(MODEL_TYPE.to_string())),
        (KEY_FORMAT_VERSION, MetaValue::U32(FORMAT_VERSION)),
        (
            KEY_PRECISION,
            MetaValue::Str(precision.as_str().to_string()),
        ),
        (KEY_CONFIG_JSON, MetaValue::Str(config)),
        (KEY_PROCESSOR_CONFIG_JSON, MetaValue::Str(processor_config)),
        (
            KEY_GENERATION_CONFIG_JSON,
            MetaValue::Str(generation_config),
        ),
        (KEY_TOKENIZER_JSON, MetaValue::Str(tokenizer)),
    ];

    let temp = temp_path(output);
    // The temporary file's handle is closed inside `write_gguf` before it is removed below.
    let result =
        write_gguf(&temp, &mut weights, &weights_path, &metadata, &entries).and_then(|()| {
            std::fs::rename(&temp, output).map_err(|source| ConvertError::Io {
                path: output.to_path_buf(),
                source,
            })
        });
    if let Err(err) = result {
        let _ = std::fs::remove_file(&temp);
        return Err(err);
    }
    Ok(entries.len())
}
