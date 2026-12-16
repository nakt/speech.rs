use std::collections::HashMap;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use speech_cohere_transcribe2::gguf::{
    FORMAT_VERSION, GgufError, KEY_CONFIG_JSON, KEY_FORMAT_VERSION, KEY_GENERATION_CONFIG_JSON,
    KEY_MODEL_TYPE, KEY_PROCESSOR_CONFIG_JSON, KEY_TOKENIZER_JSON, MODEL_TYPE,
};
use speech_cohere_transcribe2::{ConvertError, GgufModel, Precision, convert_to_gguf};

const CONFIG: &str = r#"{"model_type": "cohere_asr_v2"}"#;
const PROCESSOR: &str = r#"{"feature_extractor": {"dither": 1e-05}}"#;
const GENERATION: &str = r#"{"max_length": 512}"#;
const TOKENIZER: &str = r#"{"model": {"type": "BPE"}}"#;

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_dir(dir: &Path, extra: Option<(&str, Dtype, Vec<u8>)>) {
    let bf = bf16_bytes(&[1.0, -2.5, 0.5, 4.0, 8.0, -0.25]);
    let f = f32_bytes(&[0.1, 0.2, 0.3]);
    let counter = 7i64.to_le_bytes().to_vec();
    let mut tensors: HashMap<String, TensorView> = HashMap::new();
    tensors.insert(
        "encoder.w".into(),
        TensorView::new(Dtype::BF16, vec![2, 3], &bf).unwrap(),
    );
    tensors.insert(
        "decoder.b".into(),
        TensorView::new(Dtype::F32, vec![3], &f).unwrap(),
    );
    tensors.insert(
        "encoder.layers.0.conv.batch_norm.num_batches_tracked".into(),
        TensorView::new(Dtype::I64, vec![], &counter).unwrap(),
    );
    if let Some((name, dtype, data)) = &extra {
        tensors.insert(
            (*name).into(),
            TensorView::new(*dtype, vec![1], data).unwrap(),
        );
    }
    safetensors::serialize_to_file(tensors, None, &dir.join("model.safetensors")).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("processor_config.json"), PROCESSOR).unwrap();
    std::fs::write(dir.join("generation_config.json"), GENERATION).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
}

#[test]
fn converts_and_reads_back() {
    let dir = tempfile::tempdir().unwrap();
    write_dir(dir.path(), None);
    let out = dir.path().join("out.gguf");
    let count = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap();
    assert_eq!(count, 2);

    let model = GgufModel::open(&out).unwrap();
    assert_eq!(model.tensor_count(), 2);
    assert_eq!(model.string(KEY_MODEL_TYPE).unwrap(), MODEL_TYPE);
    assert_eq!(model.u32(KEY_FORMAT_VERSION).unwrap(), FORMAT_VERSION);
    assert_eq!(model.string(KEY_CONFIG_JSON).unwrap(), CONFIG);
    assert_eq!(model.string(KEY_PROCESSOR_CONFIG_JSON).unwrap(), PROCESSOR);
    assert_eq!(
        model.string(KEY_GENERATION_CONFIG_JSON).unwrap(),
        GENERATION
    );
    assert_eq!(model.string(KEY_TOKENIZER_JSON).unwrap(), TOKENIZER);

    let w = model.tensor("encoder.w").unwrap();
    assert_eq!(w.dims(), &[2, 3]);
    assert_eq!(
        w.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        vec![1.0, -2.5, 0.5, 4.0, 8.0, -0.25]
    );
    let b = model.tensor("decoder.b").unwrap();
    assert_eq!(b.dims(), &[3]);
    assert_eq!(b.to_vec1::<f32>().unwrap(), vec![0.1, 0.2, 0.3]);
    assert!(
        model
            .tensor("encoder.layers.0.conv.batch_norm.num_batches_tracked")
            .is_err()
    );
}

#[test]
fn rejects_other_integer_tensors() {
    let dir = tempfile::tempdir().unwrap();
    write_dir(
        dir.path(),
        Some(("encoder.step", Dtype::I64, 3i64.to_le_bytes().to_vec())),
    );
    let out = dir.path().join("out.gguf");
    let err = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap_err();
    match &err {
        ConvertError::UnsupportedDtype { name, dtype } => {
            assert_eq!(name, "encoder.step");
            assert_eq!(*dtype, Dtype::I64);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(err.to_string().contains("encoder.step"));
    assert!(err.to_string().contains("I64"));
}

#[test]
fn rejects_non_i64_tensor_with_skipped_suffix() {
    let dir = tempfile::tempdir().unwrap();
    let name = "decoder.norm.num_batches_tracked";
    write_dir(
        dir.path(),
        Some((name, Dtype::I32, 3i32.to_le_bytes().to_vec())),
    );
    let out = dir.path().join("out.gguf");
    let err = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap_err();
    match &err {
        ConvertError::UnsupportedDtype { name: got, dtype } => {
            assert_eq!(got, name);
            assert_eq!(*dtype, Dtype::I32);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn keeps_float_tensor_with_skipped_suffix() {
    let dir = tempfile::tempdir().unwrap();
    let name = "decoder.norm.num_batches_tracked";
    write_dir(dir.path(), Some((name, Dtype::F32, f32_bytes(&[1.5]))));
    let out = dir.path().join("out.gguf");
    let count = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap();
    assert_eq!(count, 3);

    let model = GgufModel::open(&out).unwrap();
    assert_eq!(model.tensor_count(), 3);
    let t = model.tensor(name).unwrap();
    assert_eq!(t.dims(), &[1]);
    assert_eq!(t.to_vec1::<f32>().unwrap(), vec![1.5]);
    assert!(
        model
            .tensor("encoder.layers.0.conv.batch_norm.num_batches_tracked")
            .is_err()
    );
}

#[test]
fn writes_scalar_float_tensor_with_shape_one() {
    let dir = tempfile::tempdir().unwrap();
    let bf = bf16_bytes(&[2.5]);
    let mut tensors: HashMap<String, TensorView> = HashMap::new();
    tensors.insert(
        "encoder.scale".into(),
        TensorView::new(Dtype::BF16, vec![], &bf).unwrap(),
    );
    safetensors::serialize_to_file(tensors, None, &dir.path().join("model.safetensors")).unwrap();
    std::fs::write(dir.path().join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.path().join("processor_config.json"), PROCESSOR).unwrap();
    std::fs::write(dir.path().join("generation_config.json"), GENERATION).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER).unwrap();

    let out = dir.path().join("out.gguf");
    let count = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap();
    assert_eq!(count, 1);

    let model = GgufModel::open(&out).unwrap();
    let t = model.tensor("encoder.scale").unwrap();
    assert_eq!(t.dims(), &[1]);
    assert_eq!(t.to_vec1::<f32>().unwrap(), vec![2.5]);
}

fn write_header_only_gguf(path: &Path, model_type: &str, version: u32) {
    use candle_core::quantized::gguf_file::{Value, write};
    let model_type = Value::String(model_type.to_string());
    let version = Value::U32(version);
    let mut file = std::fs::File::create(path).unwrap();
    write(
        &mut file,
        &[
            (KEY_MODEL_TYPE, &model_type),
            (KEY_FORMAT_VERSION, &version),
        ],
        &[],
    )
    .unwrap();
}

#[test]
fn open_rejects_other_model_type() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("other.gguf");
    write_header_only_gguf(&path, "other-model", FORMAT_VERSION);
    let err = GgufModel::open(&path).err().expect("must fail");
    assert!(
        matches!(err, GgufError::UnsupportedModelType { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("other-model"));
}

#[test]
fn open_rejects_other_format_version() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("future.gguf");
    write_header_only_gguf(&path, MODEL_TYPE, FORMAT_VERSION + 1);
    let err = GgufModel::open(&path).err().expect("must fail");
    assert!(matches!(err, GgufError::UnsupportedVersion { .. }), "{err}");
}

fn dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

const INPUT_FILES: [&str; 5] = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
];

#[test]
fn output_matches_candle_writer_bytes() {
    use candle_core::quantized::gguf_file::{Value, write};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    let dir = tempfile::tempdir().unwrap();
    write_dir(dir.path(), None);
    let out = dir.path().join("out.gguf");
    convert_to_gguf(dir.path(), &out, Precision::F32).unwrap();

    let qtensor = |values: Vec<f32>, shape: Vec<usize>| {
        let t = Tensor::from_vec(values, shape, &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::F32).unwrap()
    };
    // Names in ascending order; the I64 counter is skipped.
    let b = qtensor(vec![0.1, 0.2, 0.3], vec![3]);
    let w = qtensor(vec![1.0, -2.5, 0.5, 4.0, 8.0, -0.25], vec![2, 3]);
    let meta = [
        (
            speech_cohere_transcribe2::gguf::KEY_ARCHITECTURE,
            Value::String(speech_cohere_transcribe2::gguf::ARCHITECTURE.to_string()),
        ),
        (KEY_MODEL_TYPE, Value::String(MODEL_TYPE.to_string())),
        (KEY_FORMAT_VERSION, Value::U32(FORMAT_VERSION)),
        (
            speech_cohere_transcribe2::gguf::KEY_PRECISION,
            Value::String("f32".to_string()),
        ),
        (KEY_CONFIG_JSON, Value::String(CONFIG.to_string())),
        (
            KEY_PROCESSOR_CONFIG_JSON,
            Value::String(PROCESSOR.to_string()),
        ),
        (
            KEY_GENERATION_CONFIG_JSON,
            Value::String(GENERATION.to_string()),
        ),
        (KEY_TOKENIZER_JSON, Value::String(TOKENIZER.to_string())),
    ];
    let meta_refs: Vec<(&str, &Value)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    let mut expected = std::io::Cursor::new(Vec::new());
    write(
        &mut expected,
        &meta_refs,
        &[("decoder.b", &b), ("encoder.w", &w)],
    )
    .unwrap();

    assert_eq!(std::fs::read(&out).unwrap(), expected.into_inner());
}

#[test]
fn rejects_tensor_with_more_than_four_dimensions() {
    let dir = tempfile::tempdir().unwrap();
    let data = f32_bytes(&[1.0, 2.0]);
    let mut tensors: HashMap<String, TensorView> = HashMap::new();
    tensors.insert(
        "encoder.big".into(),
        TensorView::new(Dtype::F32, vec![1, 1, 1, 1, 2], &data).unwrap(),
    );
    safetensors::serialize_to_file(tensors, None, &dir.path().join("model.safetensors")).unwrap();
    std::fs::write(dir.path().join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.path().join("processor_config.json"), PROCESSOR).unwrap();
    std::fs::write(dir.path().join("generation_config.json"), GENERATION).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER).unwrap();

    let out = dir.path().join("out.gguf");
    let err = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap_err();
    match &err {
        ConvertError::TooManyDims { name, dims } => {
            assert_eq!(name, "encoder.big");
            assert_eq!(*dims, 5);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(err.to_string().contains("encoder.big"));
    assert!(err.to_string().contains('5'));
    assert_eq!(dir_entries(dir.path()), INPUT_FILES);
}

#[test]
fn truncated_weights_leave_no_temp_file_and_keep_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    write_dir(dir.path(), None);
    let weights = dir.path().join("model.safetensors");
    let full = std::fs::read(&weights).unwrap();
    std::fs::write(&weights, &full[..full.len() - 4]).unwrap();
    let out = dir.path().join("out.gguf");
    std::fs::write(&out, b"previous output").unwrap();

    convert_to_gguf(dir.path(), &out, Precision::F32).unwrap_err();
    assert_eq!(std::fs::read(&out).unwrap(), b"previous output");
    let mut expected: Vec<&str> = INPUT_FILES.to_vec();
    expected.push("out.gguf");
    expected.sort();
    assert_eq!(dir_entries(dir.path()), expected);
}

#[test]
fn failure_while_writing_leaves_no_temp_file_and_keeps_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    // The dtype is only rejected when the tensor is converted, after the output file is created.
    write_dir(
        dir.path(),
        Some(("zzz.step", Dtype::I64, 3i64.to_le_bytes().to_vec())),
    );
    let out = dir.path().join("out.gguf");
    std::fs::write(&out, b"previous output").unwrap();

    let err = convert_to_gguf(dir.path(), &out, Precision::F32).unwrap_err();
    assert!(
        matches!(err, ConvertError::UnsupportedDtype { .. }),
        "{err}"
    );
    assert_eq!(std::fs::read(&out).unwrap(), b"previous output");
    let mut expected: Vec<&str> = INPUT_FILES.to_vec();
    expected.push("out.gguf");
    expected.sort();
    assert_eq!(dir_entries(dir.path()), expected);
}
