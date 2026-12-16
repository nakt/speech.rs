use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavSpec, WavWriter};
use speech_cli::audio::{AudioInput, load_audio};
use speech_core::read_wav_16k_mono;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cohere-transcribe2/audio")
        .join(name)
}

fn samples_of(path: &Path) -> Vec<f32> {
    match load_audio(path).unwrap() {
        AudioInput::Samples(samples) => samples,
        AudioInput::Wav16kMono => panic!("{} should need a conversion", path.display()),
    }
}

/// Maximum of the normalized cross-correlation over lags in -2000..=2000 samples.
fn max_normalized_xcorr(a: &[f32], b: &[f32]) -> f32 {
    let mut best = f32::MIN;
    for lag in -2000i64..=2000 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (i, &x) in a.iter().enumerate() {
            let j = i as i64 + lag;
            if j < 0 || j as usize >= b.len() {
                continue;
            }
            let y = f64::from(b[j as usize]);
            let x = f64::from(x);
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        if na > 0.0 && nb > 0.0 {
            best = best.max((dot / (na.sqrt() * nb.sqrt())) as f32);
        }
    }
    best
}

#[test]
fn converted_fixtures_match_the_original_in_length_and_shape() {
    let original = read_wav_16k_mono(fixture("en_clean_short.wav")).unwrap();
    for name in [
        "en_clean_short.mp3",
        "en_clean_short.m4a",
        "en_clean_short_22k_stereo.wav",
    ] {
        let converted = samples_of(&fixture(name));
        let diff = converted.len() as i64 - original.len() as i64;
        let xcorr = max_normalized_xcorr(&original, &converted);
        println!(
            "{name}: length {} (original {}), difference {diff} samples, max cross-correlation {xcorr:.4}",
            converted.len(),
            original.len()
        );
        assert!(
            diff.abs() <= 800,
            "{name}: length differs by {diff} samples"
        );
        assert!(xcorr >= 0.9, "{name}: cross-correlation {xcorr}");
    }
}

#[test]
fn a_16k_mono_16bit_wav_needs_no_conversion() {
    let input = load_audio(&fixture("en_clean_short.wav")).unwrap();
    assert_eq!(input, AudioInput::Wav16kMono);
}

#[test]
fn stereo_is_the_average_of_both_channels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stereo.wav");
    let spec = WavSpec {
        channels: 2,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let frames: Vec<(i16, i16)> = (0..4000)
        .map(|i| {
            (
                ((i * 7) % 20000 - 10000) as i16,
                ((i * 13) % 16000 - 8000) as i16,
            )
        })
        .collect();
    let mut writer = WavWriter::create(&path, spec).unwrap();
    for &(l, r) in &frames {
        writer.write_sample(l).unwrap();
        writer.write_sample(r).unwrap();
    }
    writer.finalize().unwrap();

    let samples = samples_of(&path);
    assert_eq!(samples.len(), frames.len());
    for (i, (&(l, r), &s)) in frames.iter().zip(&samples).enumerate() {
        let expected = (f32::from(l) / 32768.0 + f32::from(r) / 32768.0) / 2.0;
        assert!((s - expected).abs() <= 1e-6, "frame {i}: {s} vs {expected}");
    }
}

fn sine(rate: u32, freq: f32, seconds: f32) -> Vec<f32> {
    let n = (rate as f32 * seconds) as usize;
    (0..n)
        .map(|i| 0.5 * (2.0 * PI * freq * i as f32 / rate as f32).sin())
        .collect()
}

#[test]
fn a_44k_mono_wav_is_resampled_to_16k() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mono44.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 44_100,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(&path, spec).unwrap();
    for s in sine(44_100, 1000.0, 1.0) {
        writer.write_sample((s * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();
    let samples = samples_of(&path);
    assert_eq!(samples.len(), 16_000);
}

#[test]
fn a_32bit_float_wav_becomes_16k_mono() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("float.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let input = sine(16_000, 440.0, 0.5);
    let mut writer = WavWriter::create(&path, spec).unwrap();
    for &s in &input {
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();
    let samples = samples_of(&path);
    assert_eq!(samples.len(), input.len());
    for (a, b) in samples.iter().zip(&input) {
        assert!((a - b).abs() <= 1e-6);
    }
}

#[test]
fn a_44k_sine_stays_a_1khz_sine_at_16k() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sine44.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 44_100,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(&path, spec).unwrap();
    for s in sine(44_100, 1000.0, 2.0) {
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();

    let samples = samples_of(&path);
    let expected = sine(16_000, 1000.0, 2.0);
    assert_eq!(samples.len(), expected.len());
    let edge = 800; // 50 ms
    let max_diff = samples[edge..samples.len() - edge]
        .iter()
        .zip(&expected[edge..expected.len() - edge])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("sine 44.1 kHz -> 16 kHz: max abs difference {max_diff:.6}");
    assert!(max_diff <= 0.01, "max difference {max_diff}");
}

#[test]
fn errors_name_the_path() {
    let dir = tempfile::tempdir().unwrap();

    let garbage = dir.path().join("garbage.mp3");
    std::fs::write(&garbage, vec![0x55u8; 4096]).unwrap();
    let err = format!("{:#}", load_audio(&garbage).unwrap_err());
    assert!(err.contains("garbage.mp3"), "{err}");

    let empty = dir.path().join("empty.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 44_100,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    WavWriter::create(&empty, spec).unwrap().finalize().unwrap();
    let err = format!("{:#}", load_audio(&empty).unwrap_err());
    assert!(err.contains("empty.wav"), "{err}");

    let empty16k = dir.path().join("empty16k.wav");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    WavWriter::create(&empty16k, spec)
        .unwrap()
        .finalize()
        .unwrap();
    let err = format!("{:#}", load_audio(&empty16k).unwrap_err());
    assert!(err.contains("empty16k.wav"), "{err}");

    // A PCM wav whose header gives a sampling rate of 0 Hz, written by hand because hound
    // writes the rate it is given without checking it.
    let rate0 = dir.path().join("rate0.wav");
    let samples: Vec<u8> = (0..1600i16).flat_map(|s| s.to_le_bytes()).collect();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + samples.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // channels
    bytes.extend_from_slice(&0u32.to_le_bytes()); // sampling rate
    bytes.extend_from_slice(&0u32.to_le_bytes()); // byte rate
    bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&samples);
    std::fs::write(&rate0, bytes).unwrap();
    let err = format!("{:#}", load_audio(&rate0).unwrap_err());
    assert!(err.contains("rate0.wav"), "{err}");

    let missing = dir.path().join("missing.wav");
    let err = format!("{:#}", load_audio(&missing).unwrap_err());
    assert!(err.contains("missing.wav"), "{err}");
}
