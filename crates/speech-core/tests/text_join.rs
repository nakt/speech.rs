use std::path::{Path, PathBuf};

use serde_json::Value;
use speech_core::join_chunk_texts;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cohere-transcribe2")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn strings(v: &Value) -> Vec<&str> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect()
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
        let texts: Vec<&str> = meta["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["text"].as_str().unwrap())
            .collect();
        let actual = join_chunk_texts(&texts, meta["language"].as_str());
        let expected = meta["text"].as_str().unwrap();
        assert_eq!(actual, expected, "audio {name}: actual vs expected");
    }
}

#[test]
fn matches_join_cases() {
    let meta = read_json(&fixtures().join("join_cases.json"));
    let cases = meta["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let actual = join_chunk_texts(&strings(&case["texts"]), case["language"].as_str());
        let expected = case["text"].as_str().unwrap();
        assert_eq!(actual, expected, "case {name}: actual vs expected");
    }
}
