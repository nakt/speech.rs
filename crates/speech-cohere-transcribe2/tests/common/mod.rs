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

/// Directory of the large reference data outside the repository, or `None` if it is missing.
pub fn large_data_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("SPEECH_RS_DATA_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => home_dir()?.join(".cache/speech-rs"),
    };
    let dir = base.join(REFERENCE_SUBDIR);
    dir.is_dir().then_some(dir)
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
