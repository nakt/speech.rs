use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavSpec, WavWriter};
use speech_core::{WavError, read_wav_16k_mono};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cohere-transcribe2/audio")
        .join(name)
}

/// Returns the raw 16-bit samples from the `data` chunk of a wav file.
fn raw_samples(bytes: &[u8]) -> Vec<i16> {
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return bytes[pos + 8..pos + 8 + size]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("no data chunk");
}

#[test]
fn reads_fixture_wav() {
    let path = fixture("ja_verbatim_short.wav");
    let samples = read_wav_16k_mono(&path).unwrap();
    assert_eq!(samples.len(), 160320);

    let raw = raw_samples(&std::fs::read(&path).unwrap());
    assert_eq!(raw.len(), samples.len());
    let n = raw.len();
    for i in (0..8).chain(n - 8..n) {
        assert_eq!(samples[i], f32::from(raw[i]) / 32768.0, "sample {i}");
    }
    assert!(samples.iter().any(|&s| s != 0.0));
}

fn write_wav(spec: WavSpec) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.wav");
    let mut writer = WavWriter::create(&path, spec).unwrap();
    for _ in 0..spec.channels * 4 {
        match spec.sample_format {
            SampleFormat::Int => writer.write_sample(1i16).unwrap(),
            SampleFormat::Float => writer.write_sample(0.5f32).unwrap(),
        }
    }
    writer.finalize().unwrap();
    (dir, path)
}

#[test]
fn rejects_44100_hz() {
    let (_dir, path) = write_wav(WavSpec {
        channels: 1,
        sample_rate: 44100,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    });
    let err = read_wav_16k_mono(&path).unwrap_err();
    assert!(
        matches!(err, WavError::SampleRate { actual: 44100 }),
        "{err}"
    );
    assert!(err.to_string().contains("44100"));
}

#[test]
fn rejects_stereo() {
    let (_dir, path) = write_wav(WavSpec {
        channels: 2,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    });
    let err = read_wav_16k_mono(&path).unwrap_err();
    assert!(matches!(err, WavError::Channels { actual: 2 }), "{err}");
    assert!(err.to_string().contains('2'));
}

#[test]
fn rejects_32_bit_float() {
    let (_dir, path) = write_wav(WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    });
    let err = read_wav_16k_mono(&path).unwrap_err();
    assert!(
        matches!(
            err,
            WavError::SampleFormat {
                format: SampleFormat::Float,
                bits: 32
            }
        ),
        "{err}"
    );
}
