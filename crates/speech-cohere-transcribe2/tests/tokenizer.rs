//! Tokenizer and prompt tests against the official reference data.

mod common;

use common::fixtures_dir;
use serde_json::Value;
use speech_cohere_transcribe2::{Language, Tokenizer, TranscriptMode, build_prompt};

/// `decoder_start_token_id` from the model's `generation_config.json`.
const DECODER_START_TOKEN_ID: u32 = 13764;

fn tokenizer() -> Tokenizer {
    let json = std::fs::read_to_string(fixtures_dir().join("tokenizer.json")).unwrap();
    Tokenizer::from_json(&json).unwrap()
}

fn read_json(name: &str) -> Value {
    let text = std::fs::read_to_string(fixtures_dir().join(name)).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

const REFERENCES: [&str; 3] = [
    "ja_verbatim_short.json",
    "en_clean_short.json",
    "ja_verbatim_long.json",
];

#[test]
fn decodes_prompt_and_generated_ids_to_the_reference_text() {
    let tok = tokenizer();
    let mut count = 0;
    for name in REFERENCES {
        let reference = read_json(name);
        for chunk in reference["chunks"].as_array().unwrap() {
            let mut all = ids(&chunk["prompt_ids"]);
            all.extend(ids(&chunk["generated_ids"]));
            let expected = chunk["text"].as_str().unwrap();
            assert_eq!(tok.decode(&all).unwrap().trim(), expected, "{name}");
            count += 1;
        }
    }
    assert_eq!(count, 4);
}

#[test]
fn decodes_generated_ids_alone_to_the_reference_text() {
    let tok = tokenizer();
    for name in REFERENCES {
        let reference = read_json(name);
        for chunk in reference["chunks"].as_array().unwrap() {
            let generated = ids(&chunk["generated_ids"]);
            let expected = chunk["text"].as_str().unwrap();
            assert_eq!(tok.decode(&generated).unwrap().trim(), expected, "{name}");
        }
    }
}

#[test]
fn matches_the_tokenizer_reference_cases() {
    let tok = tokenizer();
    let reference = read_json("tokenizer_reference.json");
    let cases = reference["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let case_ids = ids(&case["ids"]);
        assert_eq!(
            tok.decode(&case_ids).unwrap(),
            case["text"].as_str().unwrap(),
            "ids {case_ids:?}"
        );
    }
}

#[test]
fn builds_the_reference_prompts() {
    let tok = tokenizer();
    for name in REFERENCES {
        let reference = read_json(name);
        let language = Language::from_code(reference["language"].as_str().unwrap()).unwrap();
        let mode: TranscriptMode = reference["mode"].as_str().unwrap().parse().unwrap();
        let prompt = build_prompt(&tok, DECODER_START_TOKEN_ID, Some(language), mode).unwrap();
        for chunk in reference["chunks"].as_array().unwrap() {
            assert_eq!(prompt.to_vec(), ids(&chunk["prompt_ids"]), "{name}");
        }
    }
}

#[test]
fn prompt_token_ids_match_the_spec() {
    let tok = tokenizer();
    let languages = [
        ("ar", 28),
        ("de", 76),
        ("el", 77),
        ("en", 62),
        ("es", 169),
        ("fr", 69),
        ("it", 97),
        ("ja", 98),
        ("ko", 110),
        ("nl", 60),
        ("pl", 148),
        ("pt", 149),
        ("vi", 194),
        ("zh", 50),
    ];
    for (code, id) in languages {
        let language = Language::from_code(code).unwrap();
        let prompt = build_prompt(&tok, 13764, Some(language), TranscriptMode::Verbatim).unwrap();
        assert_eq!(prompt[5], id, "{code}");
        assert_eq!(prompt[..4], [13764, 7, 4, 5]);
    }
    let unk = build_prompt(&tok, 13764, None, TranscriptMode::Clean).unwrap();
    assert_eq!(unk, [13764, 7, 4, 5, 222, 21]);
    let verbatim = build_prompt(&tok, 13764, None, TranscriptMode::Verbatim).unwrap();
    assert_eq!(verbatim[4], 221);
}

#[test]
fn rejects_unsupported_languages_and_modes() {
    assert!(Language::from_code("xx").is_err());
    assert!(Language::from_code("JA").is_err());
    assert!("loud".parse::<TranscriptMode>().is_err());
}

#[test]
fn looks_up_added_and_vocab_tokens() {
    let tok = tokenizer();
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(3));
    assert_eq!(tok.token_to_id("\u{2581}"), Some(13764));
    assert_eq!(tok.token_to_id("no such token"), None);
}
