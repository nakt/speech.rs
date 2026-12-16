mod common;

use speech_cohere_transcribe2::FrontendError;
use speech_cohere_transcribe2::frontend::{
    MelConfig, hann_window, log_mel_spectrogram, log_mel_spectrogram_with_noise, mel_filter_bank,
};

const AUDIOS: [&str; 3] = ["ja_verbatim_short", "en_clean_short", "ja_verbatim_long"];
const MAX_TOLERANCE: f32 = 1e-3;
const MEAN_TOLERANCE: f64 = 1e-5;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

struct Chunk {
    audio: String,
    index: usize,
    samples: Vec<f32>,
    expected: Vec<f32>,
}

fn chunks() -> Vec<Chunk> {
    let dir = common::fixtures_dir();
    let mut out = Vec::new();
    for name in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let wav = meta["audio_file"].as_str().unwrap();
        let audio = speech_core::read_wav_16k_mono(dir.join(wav)).unwrap();
        for (c, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let start = chunk["start_sample"].as_u64().unwrap() as usize;
            let end = chunk["end_sample"].as_u64().unwrap() as usize;
            let (expected, shape) = common::read_f32_tensor(
                &dir.join(format!("{name}.mel.safetensors")),
                &format!("chunk{c}.mel"),
            );
            assert_eq!(shape.len(), 2);
            assert_eq!(shape[0], chunk["mel_frames"].as_u64().unwrap() as usize);
            out.push(Chunk {
                audio: name.to_string(),
                index: c,
                samples: audio[start..end].to_vec(),
                expected,
            });
        }
    }
    assert_eq!(out.len(), 4);
    out
}

fn compare(label: &str, chunk: &Chunk, actual: &[f32], valid: usize, n_mels: usize) {
    assert_eq!(
        actual.len(),
        chunk.expected.len(),
        "{label}: shape mismatch"
    );
    assert!(actual[valid * n_mels..].iter().all(|&v| v == 0.0));
    let max = max_abs_diff(actual, &chunk.expected);
    let n = valid * n_mels;
    let mean = actual[..n]
        .iter()
        .zip(&chunk.expected[..n])
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum::<f64>()
        / n as f64;
    println!(
        "{label} {} chunk{}: max {max:e} mean {mean:e}",
        chunk.audio, chunk.index
    );
    assert!(max <= MAX_TOLERANCE, "{label}: max abs diff {max:e}");
    assert!(mean <= MEAN_TOLERANCE, "{label}: mean abs diff {mean:e}");
}

#[test]
fn mel_filter_bank_matches_official() {
    let path = common::fixtures_dir().join("frontend_reference.safetensors");
    let (expected, shape) = common::read_f32_tensor(&path, "mel_filters");
    assert_eq!(shape, vec![128, 257]);
    let diff = max_abs_diff(&expected, &mel_filter_bank(&MelConfig::default()));
    println!("mel_filters: max abs diff {diff:e}");
    assert!(diff <= 1e-6, "mel_filters: max abs diff {diff:e}");
}

#[test]
fn window_matches_official() {
    let path = common::fixtures_dir().join("frontend_reference.safetensors");
    let (expected, shape) = common::read_f32_tensor(&path, "window");
    assert_eq!(shape, vec![400]);
    let diff = max_abs_diff(&expected, &hann_window(400));
    println!("window: max abs diff {diff:e}");
    assert!(diff <= 1e-6, "window: max abs diff {diff:e}");
}

#[test]
fn mel_matches_official_with_reimplemented_noise() {
    let config = MelConfig::default();
    for chunk in chunks() {
        let out = log_mel_spectrogram(&chunk.samples, &config).unwrap();
        assert_eq!(out.valid_frames, chunk.samples.len() / 160);
        compare(
            "own noise",
            &chunk,
            &out.mel,
            out.valid_frames,
            config.n_mels,
        );
    }
}

#[test]
fn mel_matches_official_with_official_noise() {
    let Some(dir) = common::large_data_dir() else {
        eprintln!(
            "SKIPPED: large reference data not found (SPEECH_RS_DATA_DIR / ~/.cache/speech-rs)"
        );
        return;
    };
    let config = MelConfig::default();
    for chunk in chunks() {
        let path = dir.join(format!("{}.safetensors", chunk.audio));
        if !path.is_file() {
            eprintln!("SKIPPED: {} not found", path.display());
            continue;
        }
        let (noise, _) =
            common::read_f32_tensor(&path, &format!("chunk{}.dither.noise", chunk.index));
        let out = log_mel_spectrogram_with_noise(&chunk.samples, &noise, &config).unwrap();
        println!("COMPARED with official noise");
        compare(
            "official noise",
            &chunk,
            &out.mel,
            out.valid_frames,
            config.n_mels,
        );
    }
}

#[test]
fn too_short_input_is_an_error() {
    let config = MelConfig::default();
    let samples = vec![0.1f32; 319];
    assert!(matches!(
        log_mel_spectrogram(&samples, &config),
        Err(FrontendError::TooShort { .. })
    ));
    let samples = vec![0.1f32; 320];
    assert!(log_mel_spectrogram(&samples, &config).is_ok());
}

#[test]
fn invalid_config_is_an_error() {
    // 4000 is a multiple of the hop length, the case where an odd n_fft used to panic.
    let samples = vec![0.1f32; 4000];
    let defaults = MelConfig::default();
    let cases = [
        MelConfig {
            n_fft: 511,
            ..defaults.clone()
        },
        MelConfig {
            win_length: 513,
            ..defaults.clone()
        },
        MelConfig {
            hop_length: 0,
            ..defaults.clone()
        },
        MelConfig {
            n_mels: 0,
            ..defaults.clone()
        },
    ];
    for config in cases {
        assert!(matches!(
            log_mel_spectrogram(&samples, &config),
            Err(FrontendError::InvalidConfig(_))
        ));
    }
}

#[test]
fn no_dither_noise_when_scale_is_not_positive() {
    let samples: Vec<f32> = (0..4000).map(|i| ((i as f32) * 0.01).sin() * 0.1).collect();
    let noise = vec![1.0f32; 4000];
    for dither in [0.0f32, -1.0] {
        let config = MelConfig {
            dither,
            ..MelConfig::default()
        };
        let a = log_mel_spectrogram(&samples, &config).unwrap();
        let b = log_mel_spectrogram_with_noise(&samples, &noise, &config).unwrap();
        assert_eq!(a, b);
    }
}
