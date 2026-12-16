//! Tests of `Transcriber` with a small model of random weights, and of the split settings.

mod common;

use std::path::PathBuf;
use std::sync::LazyLock;

use serde_json::json;
use speech_cohere_transcribe2::testing::write_tiny_model;
use speech_cohere_transcribe2::{
    ConfigError, Language, Precision, TranscribeError, TranscribeOptions, Transcriber,
    TranscriptMode, convert_to_gguf, split_config_from_json,
};
use speech_core::{SplitConfig, split_audio};

/// The GGUF file of the small model and the directory that holds it, made once per test binary.
struct Tiny {
    _dir: tempfile::TempDir,
    transcriber: Transcriber,
}

static TINY: LazyLock<Tiny> = LazyLock::new(|| {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_model(dir.path(), &common::fixtures_dir().join("tokenizer.json")).unwrap();
    let gguf = dir.path().join("tiny.gguf");
    convert_to_gguf(dir.path(), &gguf, Precision::F32).unwrap();
    let transcriber = Transcriber::load(&gguf).unwrap();
    Tiny {
        _dir: dir,
        transcriber,
    }
});

fn processor_config(
    sampling_rate: serde_json::Value,
    clip: serde_json::Value,
    overlap: serde_json::Value,
) -> String {
    json!({"feature_extractor": {
        "sampling_rate": sampling_rate,
        "max_audio_clip_s": clip,
        "overlap_chunk_second": overlap,
    }})
    .to_string()
}

/// A deterministic signal of `n` samples that varies in level, so splitting has a minimum.
fn synthetic(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let level = 0.1 + 0.2 * (1.0 + (t * 0.7).sin());
            level * (t * 440.0 * std::f32::consts::TAU).sin()
        })
        .collect()
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn transcriber_is_send_and_sync() {
    assert_send_sync::<Transcriber>();
}

#[test]
fn default_options_are_verbatim_without_language() {
    let options = TranscribeOptions::default();
    assert_eq!(options.language, None);
    assert_eq!(options.mode, TranscriptMode::Verbatim);
}

#[test]
fn transcribes_a_wav_file() {
    let path: PathBuf = common::fixtures_dir().join("audio/en_clean_short.wav");
    let samples = speech_core::read_wav_16k_mono(&path).unwrap();
    let expected = split_audio(&samples, &SplitConfig::default()).unwrap();
    let options = TranscribeOptions {
        language: Some(Language::En),
        mode: TranscriptMode::Clean,
    };
    let result = TINY.transcriber.transcribe_wav(&path, &options).unwrap();
    let ranges: Vec<_> = result.chunks.iter().map(|c| c.samples()).collect();
    assert_eq!(ranges, expected);
    for chunk in &result.chunks {
        assert!(!chunk.generated_ids.is_empty());
        assert!(chunk.generated_ids.len() <= 16 - 6);
    }
    // The same input gives the same result, and the sample entry matches the wav entry.
    let again = TINY
        .transcriber
        .transcribe_samples(&samples, &options)
        .unwrap();
    assert_eq!(again, result);
    // One chunk: the final text is the text of the chunk.
    assert_eq!(result.chunks.len(), 1);
    assert_eq!(result.text, result.chunks[0].text.trim());
}

#[test]
fn transcribes_samples_longer_than_one_chunk() {
    let samples = synthetic(16_000 * 40);
    let expected = split_audio(&samples, &SplitConfig::default()).unwrap();
    assert!(expected.len() >= 2);
    let result = TINY
        .transcriber
        .transcribe_samples(&samples, &TranscribeOptions::default())
        .unwrap();
    let ranges: Vec<_> = result.chunks.iter().map(|c| c.samples()).collect();
    assert_eq!(ranges, expected);
    assert_eq!(result.chunks.first().unwrap().start_sample, 0);
    assert_eq!(result.chunks.last().unwrap().end_sample, samples.len());
}

#[test]
fn rejects_audio_that_is_too_short() {
    let min = 320;
    for n in [0, 1, min - 1] {
        let err = TINY
            .transcriber
            .transcribe_samples(&vec![0.1; n], &TranscribeOptions::default())
            .unwrap_err();
        match err {
            TranscribeError::AudioTooShort { samples, min: m } => {
                assert_eq!((samples, m), (n, min));
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}

#[test]
fn reports_a_missing_wav_file() {
    let err = TINY
        .transcriber
        .transcribe_wav("does-not-exist.wav", &TranscribeOptions::default())
        .unwrap_err();
    assert!(matches!(err, TranscribeError::Wav(_)), "{err}");
}

#[test]
fn split_config_accepts_the_nano_values() {
    let config =
        split_config_from_json(&processor_config(json!(16000), json!(35), json!(5))).unwrap();
    assert_eq!(config, SplitConfig::default());
    // Floating point spellings of the same values are accepted too.
    let config =
        split_config_from_json(&processor_config(json!(16000), json!(35.0), json!(5.0))).unwrap();
    assert_eq!(config, SplitConfig::default());
}

#[test]
fn split_config_rejects_other_values() {
    for (rate, clip, overlap, key) in [
        (json!(8000), json!(35), json!(5), "sampling_rate"),
        (json!(16000), json!(30), json!(5), "max_audio_clip_s"),
        (json!(16000), json!(35), json!(4), "overlap_chunk_second"),
    ] {
        let err = split_config_from_json(&processor_config(rate, clip, overlap)).unwrap_err();
        match err {
            ConfigError::Unsupported { key: k, .. } => {
                assert_eq!(k, format!("feature_extractor.{key}"));
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}

#[test]
fn split_config_rejects_missing_and_non_numeric_keys() {
    let err =
        split_config_from_json(r#"{"feature_extractor": {"sampling_rate": 16000}}"#).unwrap_err();
    assert!(
        matches!(&err, ConfigError::MissingKey(k) if k == "feature_extractor.max_audio_clip_s"),
        "{err}"
    );
    let err =
        split_config_from_json(&processor_config(json!(16000), json!("35"), json!(5))).unwrap_err();
    assert!(
        matches!(&err, ConfigError::WrongType { key, .. } if key == "feature_extractor.max_audio_clip_s"),
        "{err}"
    );
    let err = split_config_from_json(r#"{"other": {}}"#).unwrap_err();
    assert!(
        matches!(&err, ConfigError::MissingKey(k) if k == "feature_extractor"),
        "{err}"
    );
    let err = split_config_from_json("not json").unwrap_err();
    assert!(matches!(err, ConfigError::Json { .. }), "{err}");
}
