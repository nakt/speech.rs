//! Tests of the encoder against the reference data of the official implementation.

mod common;

use std::sync::LazyLock;
use std::time::Instant;

use speech_cohere_transcribe2::encoder::{check_mel_input, encoder_frames};
use speech_cohere_transcribe2::{Encoder, EncoderError, GgufModel, MelConfig, configs_from_gguf};

const AUDIOS: [&str; 3] = ["ja_verbatim_short", "en_clean_short", "ja_verbatim_long"];
const REL_TOLERANCE: f64 = 1.12e-4;
const MAX_TOLERANCE: f64 = 1e-3;

/// The encoder and the mel settings, built once per test binary from the GGUF file.
///
/// The `GgufModel` is dropped after the encoder is built, which frees the tensors the encoder
/// does not use.
struct Loaded {
    encoder: Encoder,
    #[allow(dead_code)]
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
