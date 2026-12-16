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

// Tests of the q8 conversion.

const Q8_LINEAR: &str = "encoder.layers.0.self_attn.linear_q.weight";
const Q8_EMBEDDING: &str = "transf_decoder._decoder.embedding.token_embedding.weight";
const F32_CONV: &str = "encoder.layers.0.conv.pointwise_conv1.weight";
const F32_BIAS: &str = "encoder.layers.0.self_attn.linear_q.bias";

/// Deterministic values in roughly [-3, 3] with a different range in each block of 32.
fn q8_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let scale = 0.1 + (i / 32) as f32 * 0.37;
            ((i * 7919 % 101) as f32 / 50.0 - 1.0) * scale
        })
        .collect()
}

fn write_q8_dir(dir: &Path) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let tensors = [
        (Q8_LINEAR, vec![3, 64], q8_values(192)),
        (Q8_EMBEDDING, vec![5, 32], q8_values(160)),
        (F32_CONV, vec![2, 32, 1], q8_values(64)),
        (F32_BIAS, vec![3], vec![0.5, -0.25, 1.5]),
    ];
    // The linear weight is stored as bf16, so the expected values are rounded to bf16 first.
    let expected: Vec<_> = tensors
        .iter()
        .map(|(name, shape, values)| {
            let values = if *name == Q8_LINEAR {
                values
                    .iter()
                    .map(|v| half::bf16::from_f32(*v).to_f32())
                    .collect()
            } else {
                values.clone()
            };
            (*name, shape.clone(), values)
        })
        .collect();
    let bf = bf16_bytes(&tensors[0].2);
    let others: Vec<Vec<u8>> = tensors[1..].iter().map(|t| f32_bytes(&t.2)).collect();
    let mut views: HashMap<String, TensorView> = HashMap::new();
    views.insert(
        Q8_LINEAR.into(),
        TensorView::new(Dtype::BF16, tensors[0].1.clone(), &bf).unwrap(),
    );
    for (t, data) in tensors[1..].iter().zip(&others) {
        views.insert(
            t.0.into(),
            TensorView::new(Dtype::F32, t.1.clone(), data).unwrap(),
        );
    }
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("processor_config.json"), PROCESSOR).unwrap();
    std::fs::write(dir.join("generation_config.json"), GENERATION).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    expected
}

#[test]
fn q8_rule_selects_only_linear_weights_and_embedding() {
    use speech_cohere_transcribe2::convert::is_q8_0_tensor;
    for name in [
        "encoder.pre_encode.out.weight",
        "encoder.layers.0.feed_forward1.gate_proj.weight",
        "encoder.layers.17.feed_forward2.down_proj.weight",
        "encoder.layers.3.self_attn.linear_out.weight",
        "encoder.layers.3.self_attn.linear_k.weight",
        "transf_decoder._decoder.encoder_bridge.weight",
        "transf_decoder._decoder.layers.2.self_attention.q_proj.weight",
        "transf_decoder._decoder.layers.2.cross_attention.o_proj.weight",
        "transf_decoder._decoder.layers.2.ffn.up_proj.weight",
        Q8_EMBEDDING,
    ] {
        assert!(is_q8_0_tensor(name), "{name}");
    }
    for name in [
        "encoder.pre_encode.out.bias",
        "encoder.pre_encode.conv.0.weight",
        F32_CONV,
        "encoder.layers.0.conv.pointwise_conv2.weight",
        "encoder.layers.0.conv.depthwise_conv.weight",
        "encoder.layers.0.conv.batch_norm.weight",
        "encoder.layers.0.norm_self_att.weight",
        F32_BIAS,
        "encoder.layers.x.self_attn.linear_q.weight",
        "transf_decoder._decoder.layers.0.self_attention.q_proj.bias",
        "transf_decoder._decoder.layers.0.layer_norm_1.weight",
        "aux_ctc.decoder_layers.0.weight",
        "preprocessor.featurizer.window",
    ] {
        assert!(!is_q8_0_tensor(name), "{name}");
    }
}

#[test]
fn q8_converts_and_reads_back_within_block_error() {
    use candle_core::quantized::GgmlDType;
    let dir = tempfile::tempdir().unwrap();
    let expected = write_q8_dir(dir.path());
    let out = dir.path().join("out.gguf");
    let count = convert_to_gguf(dir.path(), &out, Precision::Q8_0).unwrap();
    assert_eq!(count, 4);

    let model = GgufModel::open(&out).unwrap();
    assert_eq!(model.string("speech.precision").unwrap(), "q8_0");
    assert_eq!(model.u32(KEY_FORMAT_VERSION).unwrap(), FORMAT_VERSION);
    for (name, shape, values) in &expected {
        let want = if *name == Q8_LINEAR || *name == Q8_EMBEDDING {
            GgmlDType::Q8_0
        } else {
            GgmlDType::F32
        };
        assert_eq!(model.tensor_dtype(name).unwrap(), want, "{name}");
        let t = model.tensor(name).unwrap();
        assert_eq!(t.dims(), shape.as_slice(), "{name}");
        let got = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        if want == GgmlDType::F32 {
            assert_eq!(&got, values, "{name}");
            continue;
        }
        for (block, (g, v)) in got.chunks(32).zip(values.chunks(32)).enumerate() {
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            // Rounding to the nearest step is within half a step; the f16 scale adds a little.
            let bound = amax / 127.0 * 0.5 * 1.01 + amax * 1e-3 + 1e-6;
            for (a, b) in g.iter().zip(v) {
                assert!((a - b).abs() <= bound, "{name} block {block}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn q8_output_matches_candle_writer_bytes() {
    use candle_core::quantized::gguf_file::{Value, write};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    let dir = tempfile::tempdir().unwrap();
    let expected = write_q8_dir(dir.path());
    let out = dir.path().join("out.gguf");
    convert_to_gguf(dir.path(), &out, Precision::Q8_0).unwrap();

    let mut sorted = expected;
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let qtensors: Vec<(&str, QTensor)> = sorted
        .iter()
        .map(|(name, shape, values)| {
            let dtype = if *name == Q8_LINEAR || *name == Q8_EMBEDDING {
                GgmlDType::Q8_0
            } else {
                GgmlDType::F32
            };
            let t = Tensor::from_vec(values.clone(), shape.clone(), &Device::Cpu).unwrap();
            (*name, QTensor::quantize(&t, dtype).unwrap())
        })
        .collect();
    let tensor_refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(n, q)| (*n, q)).collect();
    let meta = [
        (
            speech_cohere_transcribe2::gguf::KEY_ARCHITECTURE,
            Value::String(speech_cohere_transcribe2::gguf::ARCHITECTURE.to_string()),
        ),
        (KEY_MODEL_TYPE, Value::String(MODEL_TYPE.to_string())),
        (KEY_FORMAT_VERSION, Value::U32(FORMAT_VERSION)),
        (
            speech_cohere_transcribe2::gguf::KEY_PRECISION,
            Value::String("q8_0".to_string()),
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
    let mut want = std::io::Cursor::new(Vec::new());
    write(&mut want, &meta_refs, &tensor_refs).unwrap();

    assert_eq!(std::fs::read(&out).unwrap(), want.into_inner());
}

#[test]
fn q8_file_reads_with_candle_content_read() {
    use candle_core::Device;
    use candle_core::quantized::gguf_file::Content;

    let dir = tempfile::tempdir().unwrap();
    write_q8_dir(dir.path());
    let out = dir.path().join("out.gguf");
    convert_to_gguf(dir.path(), &out, Precision::Q8_0).unwrap();

    let mut file = std::fs::File::open(&out).unwrap();
    let content = Content::read(&mut file).unwrap();
    assert_eq!(content.tensor_infos.len(), 4);
    for name in content.tensor_infos.keys() {
        let q = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        let t = q.dequantize(&Device::Cpu).unwrap();
        assert_eq!(t.dims(), q.shape().dims(), "{name}");
    }
}

#[test]
fn q8_rejects_last_dimension_not_multiple_of_32() {
    let dir = tempfile::tempdir().unwrap();
    let data = f32_bytes(&q8_values(80));
    let mut tensors: HashMap<String, TensorView> = HashMap::new();
    tensors.insert(
        Q8_LINEAR.into(),
        TensorView::new(Dtype::F32, vec![2, 40], &data).unwrap(),
    );
    safetensors::serialize_to_file(tensors, None, &dir.path().join("model.safetensors")).unwrap();
    std::fs::write(dir.path().join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.path().join("processor_config.json"), PROCESSOR).unwrap();
    std::fs::write(dir.path().join("generation_config.json"), GENERATION).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER).unwrap();

    let out = dir.path().join("out.gguf");
    let err = convert_to_gguf(dir.path(), &out, Precision::Q8_0).unwrap_err();
    match &err {
        ConvertError::Q8Shape { name, shape } => {
            assert_eq!(name, Q8_LINEAR);
            assert_eq!(shape, &vec![2, 40]);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(err.to_string().contains(Q8_LINEAR));
    assert!(err.to_string().contains("[2, 40]"));
    assert_eq!(dir_entries(dir.path()), INPUT_FILES);
    // The same file converts with f32.
    convert_to_gguf(dir.path(), &out, Precision::F32).unwrap();
}
