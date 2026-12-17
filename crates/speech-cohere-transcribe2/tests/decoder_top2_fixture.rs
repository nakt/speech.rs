//! Checks of `fixtures/cohere-transcribe2/decoder_top2.json`, the gap between the top two logits
//! of the official decoder at every generation step of the six reference audios.
//!
//! The fixture is made by `tools/bench/top2_gaps.py` from the large reference data. It is a
//! separate test file from `q8.rs` so that the test needing the large data does not fail in CI,
//! where `SPEECH_RS_REQUIRE_DATA=1` is set for `--test q8`.

mod common;

const REFERENCE_AUDIOS: [&str; 6] = [
    "ja_verbatim_short",
    "en_clean_short",
    "ja_verbatim_long",
    "es_clean_unsplit",
    "zh_verbatim_over35",
    "en_verbatim_long",
];

fn read_json(path: &std::path::Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn fixture() -> serde_json::Value {
    read_json(&common::fixtures_dir().join("decoder_top2.json"))
}

fn ids(value: &serde_json::Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

/// (gap, top-1 id, top-2 id) of a row; ties are resolved by the smaller id.
fn top_two(row: &[f32]) -> (f32, i64, i64) {
    let mut top1 = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[top1] {
            top1 = i;
        }
    }
    let mut top2 = usize::from(top1 == 0);
    for (i, &v) in row.iter().enumerate() {
        if i != top1 && v > row[top2] {
            top2 = i;
        }
    }
    (row[top1] - row[top2], top1 as i64, top2 as i64)
}

#[test]
fn fixture_has_10_chunks_and_684_steps_and_top1_equals_the_generated_ids() {
    let fixture = fixture();
    let fixtures = common::fixtures_dir();
    let (mut chunks, mut steps) = (0, 0);
    for audio in REFERENCE_AUDIOS {
        let meta = read_json(&fixtures.join(format!("{audio}.json")));
        let entry = fixture["audios"][audio].as_array().unwrap();
        let meta_chunks = meta["chunks"].as_array().unwrap();
        assert_eq!(entry.len(), meta_chunks.len(), "{audio}: chunk count");
        for (c, (got, want)) in entry.iter().zip(meta_chunks).enumerate() {
            let top1 = ids(&got["top1"]);
            assert_eq!(top1, ids(&want["generated_ids"]), "{audio} chunk {c}: top1");
            assert_eq!(got["gap"].as_array().unwrap().len(), top1.len());
            assert_eq!(ids(&got["top2"]).len(), top1.len());
            chunks += 1;
            steps += top1.len();
        }
    }
    assert_eq!((chunks, steps), (10, 684));
}

#[test]
fn fixture_matches_the_gaps_computed_from_the_official_logits() {
    let Some(large) = common::large_data_dir() else {
        eprintln!("skipped: the large reference data is not available");
        return;
    };
    let fixture = fixture();
    for audio in REFERENCE_AUDIOS {
        let path = large.join(format!("{audio}.safetensors"));
        for (c, got) in fixture["audios"][audio]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let (logits, shape) =
                common::read_f32_tensor(&path, &format!("chunk{c}.decoder.logits"));
            let (gaps, top1, top2) = (
                got["gap"].as_array().unwrap(),
                ids(&got["top1"]),
                ids(&got["top2"]),
            );
            assert_eq!(shape[0], gaps.len(), "{audio} chunk {c}: step count");
            for s in 0..shape[0] {
                let (gap, t1, t2) = top_two(&logits[s * shape[1]..(s + 1) * shape[1]]);
                // The JSON holds the f32 value widened to f64, so the narrowing is exact.
                let stored = gaps[s].as_f64().unwrap() as f32;
                assert_eq!(
                    stored.to_bits(),
                    gap.to_bits(),
                    "{audio} chunk {c} step {s}: gap"
                );
                assert_eq!(
                    (top1[s], top2[s]),
                    (t1, t2),
                    "{audio} chunk {c} step {s}: ids"
                );
            }
        }
    }
}

/// Same value as `X86_MAX_ALLOWED_GAP` in `q8.rs`.
const X86_MAX_ALLOWED_GAP: f64 = 0.05;
/// `eos_token_id` in `generation_config.json` of the model revision the fixture was made from.
const EOS_TOKEN_ID: i64 = 3;

/// The x86 rule in `q8.rs` allows a swap to the official second choice at any step whose
/// official gap is below `X86_MAX_ALLOWED_GAP`. It is safe only while such steps are few and
/// never involve EOS (a swap there would end a segment early or never end it).
#[test]
fn near_ties_in_the_fixture_are_few_and_do_not_involve_eos() {
    let review = "review the x86 rule of q8 (docs/models/cohere-transcribe2.md, \
                  'Criterion of (a) by platform')";
    let fixture = fixture();
    let mut near_ties = Vec::new();
    for audio in REFERENCE_AUDIOS {
        for (c, chunk) in fixture["audios"][audio]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let (gaps, top1, top2) = (
                chunk["gap"].as_array().unwrap(),
                ids(&chunk["top1"]),
                ids(&chunk["top2"]),
            );
            for (s, gap) in gaps.iter().enumerate() {
                if gap.as_f64().unwrap() < X86_MAX_ALLOWED_GAP {
                    assert!(
                        top1[s] != EOS_TOKEN_ID && top2[s] != EOS_TOKEN_ID,
                        "{audio} chunk {c} step {s}: a near tie involves EOS; {review}"
                    );
                    near_ties.push((audio, c, s));
                }
            }
        }
    }
    assert!(
        near_ties.len() <= 3,
        "{} near ties {near_ties:?}; {review}",
        near_ties.len()
    );
}

#[test]
fn zh_verbatim_over35_chunk0_step41_has_a_gap_of_about_0_0018() {
    let gap = fixture()["audios"]["zh_verbatim_over35"][0]["gap"][41]
        .as_f64()
        .unwrap();
    assert!((gap - 0.0018).abs() < 1e-4, "{gap}");
}
