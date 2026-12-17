//! Reads the converted Nano GGUF back through `GgufModel::open`.

mod common;

use std::path::Path;

use candle_core::quantized::gguf_file::{Value, write};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Module, Tensor};
use speech_cohere_transcribe2::GgufModel;
use speech_cohere_transcribe2::gguf::{
    FORMAT_VERSION, GgufError, KEY_FORMAT_VERSION, KEY_MODEL_TYPE, KEY_PRECISION, MODEL_TYPE,
};

#[test]
fn reads_converted_nano_gguf() {
    let Some(path) = common::gguf_path() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let model = GgufModel::open(&path).unwrap();
    assert_eq!(model.tensor_count(), 915);
    let dims = |name: &str| model.tensor(name).unwrap().dims().to_vec();
    assert_eq!(dims("encoder.pre_encode.out.weight"), [768, 4096]);
    assert_eq!(
        dims("encoder.layers.23.conv.depthwise_conv.weight"),
        [768, 1, 9]
    );
    assert_eq!(
        dims("transf_decoder._decoder.encoder_bridge.weight"),
        [1024, 768]
    );
    assert_eq!(model.string(KEY_PRECISION).unwrap(), "f32");
}

/// Inner dimension of the test matrices: a multiple of 32 and below 256, so that every CPU
/// quantizes the input rows in 32-element blocks.
const K: usize = 64;
const OUT: usize = 8;
const ROWS: usize = 3;

/// Deterministic values in [-scale, scale], different in every block.
fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(12_345);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn write_gguf(path: &Path, tensors: &[(&str, &QTensor)]) {
    let model_type = Value::String(MODEL_TYPE.to_string());
    let version = Value::U32(FORMAT_VERSION);
    let mut file = std::fs::File::create(path).unwrap();
    write(
        &mut file,
        &[
            (KEY_MODEL_TYPE, &model_type),
            (KEY_FORMAT_VERSION, &version),
        ],
        tensors,
    )
    .unwrap();
}

/// Largest absolute value in each 32-element block of every row.
fn block_max(data: &[f32], k: usize) -> Vec<Vec<f32>> {
    data.chunks(k)
        .map(|row| {
            row.chunks(32)
                .map(|b| b.iter().fold(0f32, |m, v| m.max(v.abs())))
                .collect()
        })
        .collect()
}

#[test]
fn keeps_q8_0_quantized_and_f32_as_is() {
    let dev = Device::Cpu;
    let w = values(OUT * K, 1, 2.0);
    let f = values(OUT * K, 2, 1.0);
    let w_tensor = Tensor::from_vec(w.clone(), (OUT, K), &dev).unwrap();
    let f_tensor = Tensor::from_vec(f.clone(), (OUT, K), &dev).unwrap();
    let q8 = QTensor::quantize(&w_tensor, GgmlDType::Q8_0).unwrap();
    let f32q = QTensor::quantize(&f_tensor, GgmlDType::F32).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.gguf");
    write_gguf(&path, &[("q8.weight", &q8), ("f32.weight", &f32q)]);

    let model = GgufModel::open(&path).unwrap();
    assert_eq!(model.tensor_count(), 2);
    assert_eq!(model.tensor_dtype("q8.weight").unwrap(), GgmlDType::Q8_0);
    assert_eq!(model.tensor_dtype("f32.weight").unwrap(), GgmlDType::F32);
    assert!(model.qtensor("q8.weight").unwrap().is_some());
    assert!(model.qtensor("f32.weight").unwrap().is_none());
    assert!(matches!(
        model.tensor_dtype("missing"),
        Err(GgufError::MissingTensor(_))
    ));

    // f32 values come back exactly.
    let back = model.tensor("f32.weight").unwrap();
    assert_eq!(back.dims(), &[OUT, K]);
    assert_eq!(back.flatten_all().unwrap().to_vec1::<f32>().unwrap(), f);

    // Q8_0 values come back as the dequantized blocks, within half a step of the original.
    let back = model.tensor("q8.weight").unwrap();
    assert_eq!(back.dims(), &[OUT, K]);
    let expected = q8.dequantize(&dev).unwrap().flatten_all().unwrap();
    let got = back.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(got, expected.to_vec1::<f32>().unwrap());
    let maxes = block_max(&w, K);
    for (r, row) in got.chunks(K).enumerate() {
        for (i, v) in row.iter().enumerate() {
            let step = maxes[r][i / 32] / 127.0;
            assert!(
                (v - w[r * K + i]).abs() <= step * 0.6 + 1e-6,
                "row {r} col {i}"
            );
        }
    }
}

#[test]
fn qmatmul_matches_f32_matmul_within_the_rounding_bound() {
    let dev = Device::Cpu;
    let w = values(OUT * K, 3, 2.0);
    let x = values(ROWS * K, 4, 1.5);
    let w_tensor = Tensor::from_vec(w.clone(), (OUT, K), &dev).unwrap();
    let x_tensor = Tensor::from_vec(x.clone(), (ROWS, K), &dev).unwrap();
    let q8 = QTensor::quantize(&w_tensor, GgmlDType::Q8_0).unwrap();
    let f32q = QTensor::quantize(&w_tensor, GgmlDType::F32).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matmul.gguf");
    write_gguf(&path, &[("q8.weight", &q8), ("f32.weight", &f32q)]);
    let model = GgufModel::open(&path).unwrap();

    let reference = x_tensor.matmul(&w_tensor.t().unwrap()).unwrap();
    let reference_values = reference.flatten_all().unwrap().to_vec1::<f32>().unwrap();

    let f32_out = model
        .qmatmul("f32.weight")
        .unwrap()
        .forward(&x_tensor)
        .unwrap();
    assert_eq!(f32_out.dims(), &[ROWS, OUT]);
    for (a, b) in f32_out
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .zip(&reference_values)
    {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }

    // Each weight and input element is off by at most half a step of its block (0.6 leaves room
    // for the f16 rounding of the step), so a dot product is off by at most
    // sum(|x| * ew + |w| * ex + ew * ex).
    let q_out = model
        .qmatmul("q8.weight")
        .unwrap()
        .forward(&x_tensor)
        .unwrap();
    assert_eq!(q_out.dims(), &[ROWS, OUT]);
    let q_values = q_out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let w_max = block_max(&w, K);
    let x_max = block_max(&x, K);
    let mut worst_ratio = 0f32;
    for r in 0..ROWS {
        for o in 0..OUT {
            let mut bound = 0f32;
            for k in 0..K {
                let ew = w_max[o][k / 32] / 127.0 * 0.6;
                let ex = x_max[r][k / 32] / 127.0 * 0.6;
                bound += x[r * K + k].abs() * ew + w[o * K + k].abs() * ex + ew * ex;
            }
            let diff = (q_values[r * OUT + o] - reference_values[r * OUT + o]).abs();
            assert!(diff <= bound, "row {r} out {o}: {diff} > {bound}");
            worst_ratio = worst_ratio.max(diff / bound);
        }
    }
    eprintln!("worst diff / bound = {worst_ratio}");
    // The Q8_0 product is not the f32 product: a swapped or untransposed weight would be far off.
    assert!(q_values.iter().zip(&reference_values).any(|(a, b)| a != b));
}

#[test]
fn open_rejects_tensor_types_other_than_f32_and_q8_0() {
    let dev = Device::Cpu;
    let t = Tensor::from_vec(values(OUT * K, 5, 1.0), (OUT, K), &dev).unwrap();
    let f16 = QTensor::quantize(&t, GgmlDType::F16).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f16.gguf");
    write_gguf(&path, &[("odd.weight", &f16)]);
    let err = GgufModel::open(&path).err().expect("must fail");
    assert!(
        matches!(err, GgufError::UnsupportedTensorType { .. }),
        "{err}"
    );
    let message = err.to_string();
    assert!(message.contains("odd.weight"), "{message}");
    assert!(message.contains("F16"), "{message}");
}

#[test]
fn open_rejects_a_file_shorter_than_its_tensors() {
    let dev = Device::Cpu;
    let t = Tensor::from_vec(values(OUT * K, 6, 1.0), (OUT, K), &dev).unwrap();
    let q8 = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("whole.gguf");
    write_gguf(&path, &[("q8.weight", &q8)]);
    assert!(GgufModel::open(&path).is_ok());

    let bytes = std::fs::read(&path).unwrap();
    let short = dir.path().join("short.gguf");
    std::fs::write(&short, &bytes[..bytes.len() - 1]).unwrap();
    let err = GgufModel::open(&short).err().expect("must fail");
    let message = err.to_string();
    assert!(message.contains("q8.weight"), "{message}");
}

#[test]
fn gguf_model_can_be_shared_between_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GgufModel>();
}
