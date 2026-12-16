//! Final texts of the six reference audios against the official pipeline.
//!
//! Uses the GGUF and the fixtures only, not the large reference data, so the same test runs in
//! the CI workflow that fetches the real weights.

mod common;

use std::time::Instant;

use speech_cohere_transcribe2::transcriber::{TranscribeOptions, Transcriber};
use speech_cohere_transcribe2::{Language, TranscriptMode};

const AUDIOS: [&str; 6] = [
    "ja_verbatim_short",
    "en_clean_short",
    "ja_verbatim_long",
    "es_clean_unsplit",
    "zh_verbatim_over35",
    "en_verbatim_long",
];

fn first_difference(expected: &[u32], actual: &[u32]) -> Option<usize> {
    let common = expected.len().min(actual.len());
    (0..common)
        .find(|&i| expected[i] != actual[i])
        .or((expected.len() != actual.len()).then_some(common))
}

#[test]
fn transcriptions_match_official() {
    let Some(gguf) = common::gguf_path() else {
        eprintln!("SKIPPED: GGUF not found (SPEECH_RS_DATA_DIR / ~/.cache/speech-rs)");
        return;
    };
    let transcriber = Transcriber::load(&gguf).unwrap();
    let dir = common::fixtures_dir();
    let mut compared = 0;
    for name in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let options = TranscribeOptions {
            language: Some(
                meta["language"]
                    .as_str()
                    .unwrap()
                    .parse::<Language>()
                    .unwrap(),
            ),
            mode: meta["mode"]
                .as_str()
                .unwrap()
                .parse::<TranscriptMode>()
                .unwrap(),
        };
        let wav = dir.join(meta["audio_file"].as_str().unwrap());
        let started = Instant::now();
        let result = transcriber.transcribe_wav(&wav, &options).unwrap();
        let elapsed = started.elapsed();
        let expected_chunks = meta["chunks"].as_array().unwrap();
        println!(
            "{name}: {} chunks, {} generated tokens, {:.1}s, text: {}",
            result.chunks.len(),
            result
                .chunks
                .iter()
                .map(|c| c.generated_ids.len())
                .sum::<usize>(),
            elapsed.as_secs_f64(),
            result.text
        );
        assert_eq!(
            result.chunks.len(),
            expected_chunks.len(),
            "{name}: number of chunks"
        );
        for (c, (actual, expected)) in result.chunks.iter().zip(expected_chunks).enumerate() {
            assert_eq!(
                actual.start_sample,
                expected["start_sample"].as_u64().unwrap() as usize,
                "{name} chunk {c}: start_sample"
            );
            assert_eq!(
                actual.end_sample,
                expected["end_sample"].as_u64().unwrap() as usize,
                "{name} chunk {c}: end_sample"
            );
            let expected_ids: Vec<u32> = expected["generated_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            if let Some(step) = first_difference(&expected_ids, &actual.generated_ids) {
                panic!(
                    "{name} chunk {c}: first difference at step {step}\nexpected ids: {expected_ids:?}\nactual ids:   {:?}",
                    actual.generated_ids
                );
            }
            assert_eq!(
                actual.text,
                expected["text"].as_str().unwrap(),
                "{name} chunk {c}: text"
            );
        }
        assert_eq!(
            result.text,
            meta["text"].as_str().unwrap(),
            "{name}: final text"
        );
        compared += 1;
    }
    assert_eq!(compared, 6);
}
