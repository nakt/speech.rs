use std::ops::Range;
use std::path::{Path, PathBuf};

use serde_json::Value;
use speech_core::{SplitConfig, read_wav_16k_mono, split_audio};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cohere-transcribe2")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn pair(v: &Value) -> Range<usize> {
    let a = v.as_array().unwrap();
    a[0].as_u64().unwrap() as usize..a[1].as_u64().unwrap() as usize
}

#[test]
fn default_config_values() {
    let c = SplitConfig::default();
    assert_eq!(c.sampling_rate, 16000);
    assert_eq!(c.max_audio_clip_s, 35.0);
    assert_eq!(c.overlap_chunk_second, 5.0);
    assert_eq!(c.min_energy_window_samples, 1600);
}

#[test]
fn matches_reference_audio() {
    let names = [
        "ja_verbatim_short",
        "en_clean_short",
        "ja_verbatim_long",
        "es_clean_unsplit",
        "zh_verbatim_over35",
        "en_verbatim_long",
    ];
    for name in names {
        let meta = read_json(&fixtures().join(format!("{name}.json")));
        let samples =
            read_wav_16k_mono(fixtures().join(meta["audio_file"].as_str().unwrap())).unwrap();
        let expected: Vec<Range<usize>> = meta["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                c["start_sample"].as_u64().unwrap() as usize
                    ..c["end_sample"].as_u64().unwrap() as usize
            })
            .collect();
        let actual = split_audio(&samples, &SplitConfig::default()).unwrap();
        assert_eq!(actual, expected, "audio {name}: actual vs expected");
    }
}

#[test]
fn matches_split_cases() {
    let meta = read_json(&fixtures().join("split_cases.json"));
    let wav = read_wav_16k_mono(fixtures().join(meta["audio_file"].as_str().unwrap())).unwrap();
    let cases = meta["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let start = case["start_sample"].as_u64().unwrap() as usize;
        let len = case["num_samples"].as_u64().unwrap() as usize;
        let config = SplitConfig {
            sampling_rate: case["sampling_rate"].as_u64().unwrap() as u32,
            max_audio_clip_s: case["max_audio_clip_s"].as_f64().unwrap(),
            overlap_chunk_second: case["overlap_chunk_second"].as_f64().unwrap(),
            min_energy_window_samples: case["min_energy_window_samples"].as_u64().unwrap() as usize,
        };
        let expected: Vec<Range<usize>> =
            case["spans"].as_array().unwrap().iter().map(pair).collect();
        let actual = split_audio(&wav[start..start + len], &config).unwrap();
        assert_eq!(actual, expected, "case {name}: actual vs expected");
    }
}

#[test]
fn rejects_invalid_config() {
    let samples = vec![0.0f32; 100];
    let bad = [
        SplitConfig {
            sampling_rate: 0,
            ..SplitConfig::default()
        },
        SplitConfig {
            min_energy_window_samples: 0,
            ..SplitConfig::default()
        },
        SplitConfig {
            max_audio_clip_s: f64::NAN,
            ..SplitConfig::default()
        },
        SplitConfig {
            max_audio_clip_s: f64::INFINITY,
            ..SplitConfig::default()
        },
        SplitConfig {
            overlap_chunk_second: f64::NAN,
            ..SplitConfig::default()
        },
        SplitConfig {
            overlap_chunk_second: f64::NEG_INFINITY,
            ..SplitConfig::default()
        },
    ];
    for config in bad {
        assert!(split_audio(&samples, &config).is_err(), "{config:?}");
    }
}

#[test]
fn empty_input_is_one_empty_chunk() {
    assert_eq!(
        split_audio(&[], &SplitConfig::default()).unwrap(),
        vec![0..0]
    );
}
