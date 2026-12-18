//! Tests of the encoder against the reference data of the official implementation.

mod common;

use std::sync::LazyLock;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use speech_cohere_transcribe2::encoder::{
    check_mel_input, depthwise_conv1d, depthwise_conv2d, encoder_frames,
};
use speech_cohere_transcribe2::{
    Encoder, EncoderError, GgufModel, MelConfig, configs_from_gguf, log_mel_spectrogram,
};

const AUDIOS: [&str; 3] = ["ja_verbatim_short", "en_clean_short", "ja_verbatim_long"];
const REL_TOLERANCE: f64 = 1.12e-4;
const MAX_TOLERANCE: f64 = 1e-3;

/// The encoder and the mel settings, built once per test binary from the GGUF file.
///
/// The `GgufModel` is dropped after the encoder is built, which frees the tensors the encoder
/// does not use.
struct Loaded {
    encoder: Encoder,
    mel_config: MelConfig,
}

static LOADED: LazyLock<Option<Loaded>> = LazyLock::new(|| {
    let path = common::gguf_path()?;
    let model = GgufModel::open(&path).unwrap();
    let (encoder_config, mel_config) = configs_from_gguf(&model).unwrap();
    let encoder = Encoder::from_gguf(&model, &encoder_config).unwrap();
    drop(model);
    Some(Loaded {
        encoder,
        mel_config,
    })
});

struct Chunk {
    audio: &'static str,
    index: usize,
    valid_frames: usize,
}

fn chunks() -> Vec<Chunk> {
    let dir = common::fixtures_dir();
    let mut out = Vec::new();
    for audio in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{audio}.json"))).unwrap())
                .unwrap();
        for (index, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let start = chunk["start_sample"].as_u64().unwrap() as usize;
            let end = chunk["end_sample"].as_u64().unwrap() as usize;
            let valid_frames = (end - start) / 160;
            assert_eq!(
                chunk["mel_frames"].as_u64().unwrap() as usize,
                valid_frames + 1
            );
            out.push(Chunk {
                audio,
                index,
                valid_frames,
            });
        }
    }
    assert_eq!(out.len(), 4);
    out
}

/// Relative Frobenius error and the largest absolute difference over the largest reference
/// magnitude, both computed in f64.
fn errors(got: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), reference.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_diff = 0.0f64;
    let mut ref_max = 0.0f64;
    for (&g, &r) in got.iter().zip(reference) {
        let d = f64::from(g) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
        max_diff = max_diff.max(d.abs());
        ref_max = ref_max.max(f64::from(r).abs());
    }
    (diff_sq.sqrt() / ref_sq.sqrt(), max_diff / ref_max)
}

#[test]
fn encoder_frames_follow_three_halvings() {
    assert_eq!(encoder_frames(1, 8), 1);
    assert_eq!(encoder_frames(126, 8), 16);
    assert_eq!(encoder_frames(412, 8), 52);
    assert_eq!(encoder_frames(149, 8), 19);
    for t in 1..200 {
        assert_eq!(encoder_frames(t, 8), t.div_ceil(8), "T = {t}");
    }
}

#[test]
fn mel_input_with_a_wrong_shape_is_rejected() {
    let n = 128;
    assert!(check_mel_input(11 * n, 10, n, n).is_ok());
    assert!(matches!(
        check_mel_input(n, 0, n, n),
        Err(EncoderError::NoFrames)
    ));
    // Exactly `T` rows and `T + 2` rows.
    assert!(matches!(
        check_mel_input(10 * n, 10, n, n),
        Err(EncoderError::MelLength { .. })
    ));
    assert!(matches!(
        check_mel_input(12 * n, 10, n, n),
        Err(EncoderError::MelLength { .. })
    ));
    assert!(matches!(
        check_mel_input(11 * n + 1, 10, n, n),
        Err(EncoderError::MelLength { .. })
    ));
    assert!(matches!(
        check_mel_input(11 * 64, 10, 64, n),
        Err(EncoderError::MelBins { .. })
    ));
}

#[test]
fn subsampling_matches_the_official_output() {
    let Some(loaded) = LOADED.as_ref() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let Some(large) = common::large_data_dir() else {
        eprintln!("skipping: the large reference data is not available");
        return;
    };
    let dir = common::fixtures_dir();
    let n_mels = loaded.encoder.config().num_mel_bins;
    let started = Instant::now();
    for chunk in chunks() {
        let Chunk {
            audio,
            index,
            valid_frames,
        } = chunk;
        let (mel, mel_shape) = common::read_f32_tensor(
            &dir.join(format!("{audio}.mel.safetensors")),
            &format!("chunk{index}.mel"),
        );
        assert_eq!(mel_shape, vec![valid_frames + 1, n_mels]);
        let reference_file = large.join(format!("{audio}.safetensors"));
        let (mask, _) = common::read_i32_tensor(
            &reference_file,
            &format!("chunk{index}.encoder.attention_mask"),
        );
        let expected_frames = encoder_frames(valid_frames, 8);
        assert_eq!(
            mask.iter().filter(|&&m| m == 1).count(),
            expected_frames,
            "{audio} chunk{index}: valid frames in the mask"
        );
        let (reference, ref_shape) =
            common::read_f32_tensor(&reference_file, &format!("chunk{index}.encoder.subsampler"));
        let hidden = ref_shape[1];

        let got = loaded
            .encoder
            .subsampling(&mel, valid_frames, n_mels)
            .unwrap();
        assert_eq!(got.dims(), &[expected_frames, hidden]);
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (rel, max) = errors(&got, &reference[..expected_frames * hidden]);
        println!("{audio} chunk{index} encoder.subsampler: rel {rel:e} max/ref_max {max:e}");
        assert!(rel <= REL_TOLERANCE, "{audio} chunk{index}: rel {rel:e}");
        assert!(max <= MAX_TOLERANCE, "{audio} chunk{index}: max {max:e}");
    }
    println!("subsampling comparison took {:?}", started.elapsed());
}

/// Deterministic pseudo-random values in [-1, 1).
fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn chunked_subsampling_matches_the_unchunked_computation() {
    let Some(loaded) = LOADED.as_ref() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let n_mels = loaded.encoder.config().num_mel_bins;
    for frames in [1, 7, 8, 9, 511, 512, 513, 520, 1000, 3500] {
        let mel = pseudo_random((frames + 1) * n_mels, 77 + frames as u64);
        let chunked = loaded.encoder.subsampling(&mel, frames, n_mels).unwrap();
        let whole = loaded
            .encoder
            .subsampling_unchunked(&mel, frames, n_mels)
            .unwrap();
        assert_eq!(chunked.dims(), whole.dims(), "frames {frames}");
        let diff = (chunked - whole)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .to_scalar::<f64>()
            .unwrap();
        assert!(diff <= 1e-5, "frames {frames}: max diff {diff:e}");
    }
}

#[test]
fn depthwise_conv1d_matches_candle_grouped_conv1d() {
    let (channels, kernel, padding) = (16, 9, 4);
    for length in [1, 2, 7, 8, 9, 16, 17, 24, 25, 53, 64, 65, 104] {
        let x = Tensor::from_vec(
            pseudo_random(channels * length, length as u64),
            (1, channels, length),
            &Device::Cpu,
        )
        .unwrap();
        let weight = Tensor::from_vec(
            pseudo_random(channels * kernel, 1000 + length as u64),
            (channels, 1, kernel),
            &Device::Cpu,
        )
        .unwrap();
        let expected = x.conv1d(&weight, padding, 1, 1, channels).unwrap();
        let got = depthwise_conv1d(&x.squeeze(0).unwrap(), &weight, padding).unwrap();
        assert_eq!(got.dims(), &[channels, length], "length {length}");
        let diff = (got.unsqueeze(0).unwrap() - expected)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .to_scalar::<f64>()
            .unwrap();
        assert!(diff <= 1e-5, "length {length}: max diff {diff:e}");
    }
}

#[test]
fn depthwise_conv2d_matches_candle_grouped_conv2d() {
    let (kernel, stride, padding) = (3, 2, 1);
    for channels in [1, 3, 256] {
        for height in [1, 2, 3, 8, 17, 64] {
            for width in [1, 2, 3, 8, 17, 64] {
                let seed = (channels * 10_000 + height * 100 + width) as u64;
                let x = Tensor::from_vec(
                    pseudo_random(channels * height * width, seed),
                    (1, channels, height, width),
                    &Device::Cpu,
                )
                .unwrap();
                let weight = Tensor::from_vec(
                    pseudo_random(channels * kernel * kernel, seed + 1),
                    (channels, 1, kernel, kernel),
                    &Device::Cpu,
                )
                .unwrap();
                let bias =
                    Tensor::from_vec(pseudo_random(channels, seed + 2), channels, &Device::Cpu)
                        .unwrap();
                let expected = x
                    .conv2d(&weight, padding, stride, 1, channels)
                    .unwrap()
                    .broadcast_add(&bias.reshape((1, (), 1, 1)).unwrap())
                    .unwrap();
                let got = depthwise_conv2d(&x, &weight, &bias, stride, padding).unwrap();
                let context = format!("channels {channels} height {height} width {width}");
                assert_eq!(got.dims(), expected.dims(), "{context}");
                let diff = (got - expected)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .max(0)
                    .unwrap()
                    .to_dtype(DType::F64)
                    .unwrap()
                    .to_scalar::<f64>()
                    .unwrap();
                assert!(diff <= 1e-5, "{context}: max diff {diff:e}");
            }
        }
    }
}

#[test]
fn depthwise_conv2d_rejects_invalid_shapes() {
    let device = Device::Cpu;
    let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &device).unwrap();
    let x = zeros(&[1, 4, 8, 8]);
    let weight = zeros(&[4, 1, 3, 3]);
    let bias = zeros(&[4]);
    assert!(depthwise_conv2d(&x, &weight, &bias, 2, 1).is_ok());
    // Not 4 dimensions.
    assert!(depthwise_conv2d(&zeros(&[4, 8, 8]), &weight, &bias, 2, 1).is_err());
    // Channel count mismatch between input and weight, and between input and bias.
    assert!(depthwise_conv2d(&x, &zeros(&[3, 1, 3, 3]), &bias, 2, 1).is_err());
    assert!(depthwise_conv2d(&x, &weight, &zeros(&[3]), 2, 1).is_err());
    // The padded input is smaller than the kernel.
    assert!(depthwise_conv2d(&zeros(&[1, 4, 1, 1]), &weight, &bias, 2, 0).is_err());
}

#[test]
fn encoder_matches_the_official_output_in_every_layer() {
    let Some(loaded) = LOADED.as_ref() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let Some(large) = common::large_data_dir() else {
        eprintln!("skipping: the large reference data is not available");
        return;
    };
    let dir = common::fixtures_dir();
    let n_mels = loaded.encoder.config().num_mel_bins;
    let started = Instant::now();
    let mut failures = Vec::new();
    // (rel, max) maxima over the chunks, per tensor name.
    let mut worst: std::collections::BTreeMap<String, (f64, f64)> = Default::default();
    for chunk in chunks() {
        let Chunk {
            audio,
            index,
            valid_frames,
        } = chunk;
        let (mel, _) = common::read_f32_tensor(
            &dir.join(format!("{audio}.mel.safetensors")),
            &format!("chunk{index}.mel"),
        );
        let reference_file = large.join(format!("{audio}.safetensors"));
        let (mask, _) = common::read_i32_tensor(
            &reference_file,
            &format!("chunk{index}.encoder.attention_mask"),
        );
        let expected_frames = encoder_frames(valid_frames, 8);
        assert_eq!(
            mask.iter().filter(|&&m| m == 1).count(),
            expected_frames,
            "{audio} chunk{index}: valid frames in the mask"
        );
        let trace = loaded
            .encoder
            .forward_trace(&mel, valid_frames, n_mels)
            .unwrap();
        let mut named: Vec<(String, &Tensor)> =
            vec![("encoder.subsampler".to_string(), &trace.subsampler)];
        for (i, layer) in trace.layers.iter().enumerate() {
            named.push((format!("encoder.layers.{i}"), layer));
        }
        named.push(("encoder.out_norm".to_string(), &trace.out_norm));
        named.push(("encoder_bridge".to_string(), &trace.bridge));
        for (name, tensor) in named {
            let (reference, ref_shape) =
                common::read_f32_tensor(&reference_file, &format!("chunk{index}.{name}"));
            let width = *ref_shape.last().unwrap();
            assert_eq!(
                tensor.dims(),
                &[expected_frames, width],
                "{audio} chunk{index} {name}"
            );
            let got = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (rel, max) = errors(&got, &reference[..expected_frames * width]);
            println!("{audio} chunk{index} {name}: rel {rel:e} max/ref_max {max:e}");
            let entry = worst.entry(name.clone()).or_insert((0.0, 0.0));
            entry.0 = entry.0.max(rel);
            entry.1 = entry.1.max(max);
            if !(rel <= REL_TOLERANCE && max <= MAX_TOLERANCE) {
                failures.push(format!(
                    "{audio} chunk{index} {name}: rel {rel:e} (limit {REL_TOLERANCE:e}), max/ref_max {max:e} (limit {MAX_TOLERANCE:e})"
                ));
            }
        }
    }
    for (name, (rel, max)) in &worst {
        println!("worst over chunks, {name}: rel {rel:e} max/ref_max {max:e}");
    }
    println!("encoder comparison took {:?}", started.elapsed());
    assert!(
        failures.is_empty(),
        "over the tolerance:\n{}",
        failures.join("\n")
    );
}

/// The samples of one chunk of an audio file, cut out with `start_sample` and `end_sample`.
fn chunk_samples(audio: &str, index: usize) -> Vec<f32> {
    let dir = common::fixtures_dir();
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(format!("{audio}.json"))).unwrap()).unwrap();
    let wav =
        speech_core::read_wav_16k_mono(dir.join(meta["audio_file"].as_str().unwrap())).unwrap();
    let chunk = &meta["chunks"].as_array().unwrap()[index];
    let start = chunk["start_sample"].as_u64().unwrap() as usize;
    let end = chunk["end_sample"].as_u64().unwrap() as usize;
    wav[start..end].to_vec()
}

#[test]
fn encoder_matches_the_official_output_from_the_rust_mel() {
    let Some(loaded) = LOADED.as_ref() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let Some(large) = common::large_data_dir() else {
        eprintln!("skipping: the large reference data is not available");
        return;
    };
    let n_mels = loaded.encoder.config().num_mel_bins;
    let started = Instant::now();
    let mut failures = Vec::new();
    let mut worst: std::collections::BTreeMap<String, (f64, f64)> = Default::default();
    for chunk in chunks() {
        let Chunk {
            audio,
            index,
            valid_frames,
        } = chunk;
        let samples = chunk_samples(audio, index);
        let features = log_mel_spectrogram(&samples, &loaded.mel_config).unwrap();
        assert_eq!(features.valid_frames, valid_frames, "{audio} chunk{index}");
        let reference_file = large.join(format!("{audio}.safetensors"));
        let (mask, _) = common::read_i32_tensor(
            &reference_file,
            &format!("chunk{index}.encoder.attention_mask"),
        );
        let expected_frames = encoder_frames(valid_frames, 8);
        assert_eq!(
            mask.iter().filter(|&&m| m == 1).count(),
            expected_frames,
            "{audio} chunk{index}: valid frames in the mask"
        );
        let trace = loaded
            .encoder
            .forward_trace(&features.mel, features.valid_frames, n_mels)
            .unwrap();
        let mut named: Vec<(String, &Tensor)> =
            vec![("encoder.subsampler".to_string(), &trace.subsampler)];
        for (i, layer) in trace.layers.iter().enumerate() {
            named.push((format!("encoder.layers.{i}"), layer));
        }
        named.push(("encoder.out_norm".to_string(), &trace.out_norm));
        named.push(("encoder_bridge".to_string(), &trace.bridge));
        for (name, tensor) in named {
            let (reference, ref_shape) =
                common::read_f32_tensor(&reference_file, &format!("chunk{index}.{name}"));
            let width = *ref_shape.last().unwrap();
            assert_eq!(
                tensor.dims(),
                &[expected_frames, width],
                "{audio} chunk{index} {name}"
            );
            let got = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (rel, max) = errors(&got, &reference[..expected_frames * width]);
            println!("{audio} chunk{index} {name} (rust mel): rel {rel:e} max/ref_max {max:e}");
            let entry = worst.entry(name.clone()).or_insert((0.0, 0.0));
            entry.0 = entry.0.max(rel);
            entry.1 = entry.1.max(max);
            if !(rel <= REL_TOLERANCE && max <= MAX_TOLERANCE) {
                failures.push(format!(
                    "{audio} chunk{index} {name}: rel {rel:e} (limit {REL_TOLERANCE:e}), max/ref_max {max:e} (limit {MAX_TOLERANCE:e})"
                ));
            }
        }
    }
    for (name, (rel, max)) in &worst {
        println!("worst over chunks (rust mel), {name}: rel {rel:e} max/ref_max {max:e}");
    }
    println!("end-to-end comparison took {:?}", started.elapsed());
    assert!(
        failures.is_empty(),
        "over the tolerance:\n{}",
        failures.join("\n")
    );
}

#[test]
fn encoder_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Encoder>();
}
