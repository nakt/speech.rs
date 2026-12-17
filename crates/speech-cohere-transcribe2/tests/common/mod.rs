//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use safetensors::{Dtype, SafeTensors};

const REFERENCE_SUBDIR: &str =
    "reference/cohere-transcribe2/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8-c354f1143341";

fn home_dir() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map(PathBuf::from)
}

const MODEL_DIR_RELATIVE: &str =
    "models/cohere-transcribe-2.0-nano/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8";
const GGUF_RELATIVE: &str = "models/cohere-transcribe-2.0-nano/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/gguf/model-f32.gguf";

/// Base directory of the large data (`SPEECH_RS_DATA_DIR`, else `~/.cache/speech-rs`).
fn data_base_dir() -> Option<PathBuf> {
    match std::env::var_os("SPEECH_RS_DATA_DIR") {
        Some(dir) if !dir.is_empty() => Some(PathBuf::from(dir)),
        _ => Some(home_dir()?.join(".cache/speech-rs")),
    }
}

/// Returns `found` as is, or panics naming `searched` when `SPEECH_RS_REQUIRE_DATA=1`.
fn require_or_none(found: Option<PathBuf>, searched: Option<PathBuf>) -> Option<PathBuf> {
    if found.is_none() && std::env::var("SPEECH_RS_REQUIRE_DATA").as_deref() == Ok("1") {
        panic!(
            "SPEECH_RS_REQUIRE_DATA=1 but the data is missing (searched {})",
            searched.map_or_else(
                || "<unresolved base directory>".into(),
                |p| p.display().to_string()
            )
        );
    }
    found
}

/// Directory of the large reference data outside the repository, or `None` if it is missing.
///
/// Panics instead of returning `None` when `SPEECH_RS_REQUIRE_DATA=1`.
pub fn large_data_dir() -> Option<PathBuf> {
    let dir = data_base_dir().map(|b| b.join(REFERENCE_SUBDIR));
    let found = dir.clone().filter(|d| d.is_dir());
    require_or_none(found, dir)
}

/// Path of the converted f32 GGUF of the Nano model, or `None` if it is missing.
///
/// Panics instead of returning `None` when `SPEECH_RS_REQUIRE_DATA=1`.
pub fn gguf_path() -> Option<PathBuf> {
    let path = data_base_dir().map(|b| b.join(GGUF_RELATIVE));
    let found = path.clone().filter(|p| p.is_file());
    require_or_none(found, path)
}

/// Path of the converted q8 GGUF of the Nano model, or `None` if it is missing.
///
/// Panics instead of returning `None` when `SPEECH_RS_REQUIRE_DATA=1`.
pub fn q8_gguf_path() -> Option<PathBuf> {
    let path = data_base_dir().map(|b| b.join(MODEL_DIR_RELATIVE).join("gguf/model-q8_0.gguf"));
    let found = path.clone().filter(|p| p.is_file());
    require_or_none(found, path)
}

/// Directory of the downloaded model (with `tests/samples.json`), or `None` if it is missing.
///
/// Panics instead of returning `None` when `SPEECH_RS_REQUIRE_DATA=1`.
pub fn model_dir() -> Option<PathBuf> {
    let dir = data_base_dir().map(|b| b.join(MODEL_DIR_RELATIVE));
    let found = dir
        .clone()
        .filter(|d| d.join("tests/samples.json").is_file());
    require_or_none(found, dir)
}

/// Directory of the small reference data in the repository.
pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cohere-transcribe2")
}

/// Reads the f32 tensor `name` from a safetensors file as (values, shape).
pub fn read_f32_tensor(path: &Path, name: &str) -> (Vec<f32>, Vec<usize>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|e| panic!("tensor {name} in {}: {e}", path.display()));
    assert_eq!(view.dtype(), Dtype::F32, "tensor {name} is not f32");
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    (values, view.shape().to_vec())
}

/// Reads the int32 tensor `name` from a safetensors file as (values, shape).
pub fn read_i32_tensor(path: &Path, name: &str) -> (Vec<i32>, Vec<usize>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|e| panic!("tensor {name} in {}: {e}", path.display()));
    assert_eq!(view.dtype(), Dtype::I32, "tensor {name} is not i32");
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    (values, view.shape().to_vec())
}
