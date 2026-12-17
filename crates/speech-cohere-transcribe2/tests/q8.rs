//! Agreement of the q8 (Q8_0) GGUF with the official implementation.
//!
//! (a) The token ids of every chunk of the six reference audios must equal the official ids.
//! This is judged on macOS aarch64 only, where the criterion was measured. On other platforms
//! the mismatches (chunk, step, official top-two gap, Rust and official tokens) are printed but
//! not judged. The gap and the official top-two tokens come from the fixture
//! `decoder_top2.json`, so (a) does not need the large reference data.
//! (b) The character error rate of the q8 transcripts of the 56 FLEURS outputs (28 clips, two
//! modes) against the official texts must be at most 0.25%. The same 56 outputs are also
//! transcribed from the f32 GGUF and reported (not judged).
//!
//! Both tests need the q8 GGUF and the downloaded model (with `tests/samples.json`); without
//! them they print the reason and pass (they fail with `SPEECH_RS_REQUIRE_DATA=1`).
//!
//! The CI workflow `model-check` runs this file on every OS with `SPEECH_RS_REQUIRE_DATA=1`
//! and `SPEECH_RS_Q8_REPORT_ONLY=1`. With `SPEECH_RS_Q8_REPORT_ONLY=1` the tests print their
//! results and do not judge them: neither the match of the token ids in (a) nor `MAX_CER` in
//! (b) is asserted (the counts, 10 chunks and 56 outputs, still are, because they detect a
//! wrong download). The criterion for x86 is not decided yet, so x86 runs only report. Without
//! the variable, (a) is judged on macOS aarch64 only and (b) on every platform.
//!
//! On x86_64 each test starts by printing the detected instructions, `MISTRALRS_FORCE_AVX2`,
//! and the level and the Q8_0 path that candle chooses from them.
//! Run with `--test-threads=1` so that the outputs of the two tests do not mix.
//! The q8 weight-free CI test `small_model_q8_is_close_to_f32` (`tests/decoder.rs`) bounds the
//! relative error between f32 and q8 by 10%.

mod common;

use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

use speech_cohere_transcribe2::gguf::KEY_TOKENIZER_JSON;
use speech_cohere_transcribe2::{
    Decoder, Encoder, GenerationConfig, GgufModel, Language, MelConfig, Tokenizer, TranscriptMode,
    build_prompt, configs_from_gguf, log_mel_spectrogram,
};

const REFERENCE_AUDIOS: [&str; 6] = [
    "ja_verbatim_short",
    "en_clean_short",
    "ja_verbatim_long",
    "es_clean_unsplit",
    "zh_verbatim_over35",
    "en_verbatim_long",
];
const MAX_CER: f64 = 0.0025;

/// A model built from a GGUF file, with everything needed to transcribe one chunk.
struct Pipeline {
    encoder: Encoder,
    decoder: Decoder,
    tokenizer: Tokenizer,
    mel_config: MelConfig,
    generation: GenerationConfig,
}

impl Pipeline {
    fn load(path: &Path) -> Self {
        let model = GgufModel::open(path).unwrap();
        let (encoder_config, mel_config) = configs_from_gguf(&model).unwrap();
        Self {
            encoder: Encoder::from_gguf(&model, &encoder_config).unwrap(),
            decoder: Decoder::from_gguf(&model).unwrap(),
            tokenizer: Tokenizer::from_json(model.string(KEY_TOKENIZER_JSON).unwrap()).unwrap(),
            mel_config,
            generation: GenerationConfig::from_gguf(&model).unwrap(),
        }
    }

    /// Greedy generation for one chunk from `prompt`; returns the generated ids.
    fn generate(&self, samples: &[f32], prompt: &[u32]) -> Vec<u32> {
        let features = log_mel_spectrogram(samples, &self.mel_config).unwrap();
        let encoded = self.encoder.encode_features(&features).unwrap();
        self.decoder
            .generate(
                &encoded,
                prompt,
                self.generation.max_length,
                self.generation.eos_token_id,
            )
            .unwrap()
    }

    fn transcribe(&self, samples: &[f32], language: Language, mode: TranscriptMode) -> String {
        let prompt = build_prompt(
            &self.tokenizer,
            self.generation.decoder_start_token_id,
            Some(language),
            mode,
        )
        .unwrap();
        let generated = self.generate(samples, &prompt);
        let all: Vec<u32> = prompt.iter().copied().chain(generated).collect();
        self.tokenizer.decode(&all).unwrap().trim().to_string()
    }
}

static Q8: LazyLock<Option<Pipeline>> =
    LazyLock::new(|| common::q8_gguf_path().map(|p| Pipeline::load(&p)));

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

/// True when `SPEECH_RS_Q8_REPORT_ONLY=1`: the tests print their results and do not judge them.
fn report_only() -> bool {
    std::env::var("SPEECH_RS_Q8_REPORT_ONLY").as_deref() == Ok("1")
}

/// Prints the x86 instructions, `MISTRALRS_FORCE_AVX2`, and the level and the Q8_0 path that
/// candle 0.11.1 (`repack_x86.rs`) chooses from them. Does nothing on other architectures.
///
/// `level` is internal to candle, so the same rule is evaluated here (`MISTRALRS_FORCE_AVXVNNI`
/// is not used by the workflow and is not part of this).
fn print_cpu_path() {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = is_x86_feature_detected!("avx2");
        let fma = is_x86_feature_detected!("fma");
        let avx512f = is_x86_feature_detected!("avx512f");
        let avx512_vnni = is_x86_feature_detected!("avx512vnni");
        let avx_vnni = is_x86_feature_detected!("avxvnni");
        let force_avx2 = std::env::var("MISTRALRS_FORCE_AVX2");
        let forced = matches!(force_avx2.as_deref(), Ok(v) if v == "1");
        let level = if !forced && avx512f && avx512_vnni {
            "Avx512Vnni"
        } else if !forced && avx_vnni && avx2 {
            "AvxVnni"
        } else if avx2 && fma {
            "Avx2"
        } else {
            "none"
        };
        let path = match level {
            "Avx512Vnni" | "AvxVnni" => "256-element (when k % 256 == 0 and n % 16 == 0, else 32)",
            "Avx2" => "32-element",
            _ => "not repacked",
        };
        println!(
            "x86 cpu: avx2={avx2} fma={fma} avx512f={avx512f} avx512_vnni={avx512_vnni} \
             avx_vnni={avx_vnni}; MISTRALRS_FORCE_AVX2={force_avx2:?}; level={level}; Q8_0 path: {path}"
        );
    }
}

/// The official (gap between the top two logits, top-1 id, top-2 id) of every step of one chunk.
struct OfficialTop2 {
    gap: Vec<f64>,
    top2: Vec<u32>,
}

fn official_top2(fixture: &serde_json::Value, audio: &str, chunk: usize) -> OfficialTop2 {
    let entry = &fixture["audios"][audio][chunk];
    OfficialTop2 {
        gap: entry["gap"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect(),
        top2: ids(&entry["top2"]),
    }
}

#[test]
fn q8_token_ids_match_the_official_ids_on_all_reference_chunks() {
    let Some(q8) = Q8.as_ref() else {
        eprintln!("skipped: the q8 GGUF is not available");
        return;
    };
    print_cpu_path();
    let fixtures = common::fixtures_dir();
    let top2_fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("decoder_top2.json")).unwrap())
            .unwrap();
    let started = Instant::now();
    let mut failures = Vec::new();
    let (mut compared, mut matched) = (0, 0);
    for audio in REFERENCE_AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join(format!("{audio}.json"))).unwrap())
                .unwrap();
        let wav =
            speech_core::read_wav_16k_mono(fixtures.join(meta["audio_file"].as_str().unwrap()))
                .unwrap();
        for (c, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let start = chunk["start_sample"].as_u64().unwrap() as usize;
            let end = chunk["end_sample"].as_u64().unwrap() as usize;
            let prompt = ids(&chunk["prompt_ids"]);
            let expected = ids(&chunk["generated_ids"]);
            let generated = q8.generate(&wav[start..end], &prompt);
            compared += 1;
            if generated == expected {
                matched += 1;
                println!(
                    "q8 {audio} chunk {c}: {} tokens, ids match the official ids",
                    generated.len()
                );
                continue;
            }
            let step = generated
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(generated.len().min(expected.len()));
            let official = official_top2(&top2_fixture, audio, c);
            let gap = official.gap.get(step);
            let rust_is_official_top2 = generated
                .get(step)
                .map(|t| official.top2.get(step) == Some(t));
            let message = format!(
                "{audio} chunk {c}: first differing step {step} (official gap between the top two logits: {gap:?}); \
                 rust token {:?}, official token {:?}, rust token is the official top 2: \
                 {rust_is_official_top2:?}; rust {} tokens, official {} tokens",
                generated.get(step),
                expected.get(step),
                generated.len(),
                expected.len()
            );
            println!("q8 {message}");
            failures.push(message);
        }
    }
    println!(
        "q8 reference chunks: {compared} compared, {matched} match the official ids, {:?}",
        started.elapsed()
    );
    assert_eq!(compared, 10);
    if report_only() {
        println!("q8 reference chunks: SPEECH_RS_Q8_REPORT_ONLY=1, the match is not judged");
    } else if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        // The exact-match criterion was measured on macOS aarch64 only (agreement A6).
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    } else if !failures.is_empty() {
        println!(
            "q8 reference chunks: {} mismatch(es) printed but not judged on this platform",
            failures.len()
        );
    }
}

/// Edit distance over Unicode scalar values.
fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1)
                .min(cur[j - 1] + 1)
                .min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// (edit distance, number of characters of `reference`) after trimming surrounding whitespace.
fn char_errors(hypothesis: &str, reference: &str) -> (usize, usize) {
    let h: Vec<char> = hypothesis.trim().chars().collect();
    let r: Vec<char> = reference.trim().chars().collect();
    (edit_distance(&r, &h), r.len())
}

struct Case {
    name: String,
    language: Language,
    mode: TranscriptMode,
    samples: Vec<f32>,
    official: String,
}

fn fleurs_cases(model_dir: &Path) -> Vec<Case> {
    let tests = model_dir.join("tests");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tests.join("samples.json")).unwrap()).unwrap();
    let mut cases = Vec::new();
    for sample in json["samples"].as_array().unwrap() {
        let language = Language::from_code(sample["language"].as_str().unwrap()).unwrap();
        let samples =
            speech_core::read_wav_16k_mono(tests.join(sample["audio"].as_str().unwrap())).unwrap();
        for mode_name in ["verbatim", "clean"] {
            cases.push(Case {
                name: format!("{}/{mode_name}", sample["sample_id"].as_str().unwrap()),
                language,
                mode: mode_name.parse().unwrap(),
                samples: samples.clone(),
                official: sample["outputs"][mode_name]["transcript"]
                    .as_str()
                    .unwrap()
                    .trim()
                    .to_string(),
            });
        }
    }
    cases
}

/// Transcribes every case and prints the character error rate and the mismatches.
///
/// Returns (edit distance total, reference characters total, exact matches).
fn evaluate(label: &str, pipeline: &Pipeline, cases: &[Case]) -> (usize, usize, usize) {
    let started = Instant::now();
    let (mut errors, mut total, mut exact) = (0, 0, 0);
    for case in cases {
        let text = pipeline.transcribe(&case.samples, case.language, case.mode);
        let (e, n) = char_errors(&text, &case.official);
        errors += e;
        total += n;
        if e == 0 {
            exact += 1;
        } else {
            println!(
                "{label} mismatch {}: {e} character(s)\n  official: {}\n  rust:     {text}",
                case.name, case.official
            );
        }
    }
    println!(
        "{label}: character error rate {:.4}% ({errors} / {total}), {exact} of {} exact, {:?}",
        100.0 * errors as f64 / total as f64,
        cases.len(),
        started.elapsed()
    );
    (errors, total, exact)
}

#[test]
fn q8_fleurs_character_error_rate_against_the_official_texts() {
    let Some(q8) = Q8.as_ref() else {
        eprintln!("skipped: the q8 GGUF is not available");
        return;
    };
    print_cpu_path();
    let Some(f32_path) = common::gguf_path() else {
        eprintln!("skipped: the f32 GGUF is not available");
        return;
    };
    let Some(model_dir) = common::model_dir() else {
        eprintln!("skipped: the model directory with tests/samples.json is not available");
        return;
    };
    let cases = fleurs_cases(&model_dir);
    assert_eq!(cases.len(), 56);

    {
        let f32_pipeline = Pipeline::load(&f32_path);
        evaluate("f32", &f32_pipeline, &cases);
    }
    let (errors, total, exact) = evaluate("q8", q8, &cases);
    let rate = errors as f64 / total as f64;
    if report_only() {
        println!(
            "q8 character error rate {:.4}% ({errors} / {total}, {exact} of 56 exact): \
             SPEECH_RS_Q8_REPORT_ONLY=1, not judged",
            100.0 * rate
        );
        return;
    }
    assert!(
        rate <= MAX_CER,
        "q8 character error rate {:.4}% exceeds {:.2}% ({errors} / {total}, {exact} of 56 exact)",
        100.0 * rate,
        100.0 * MAX_CER
    );
}

#[test]
fn character_error_helpers_count_scalar_values() {
    let chars = |s: &str| s.chars().collect::<Vec<_>>();
    assert_eq!(edit_distance(&chars("kitten"), &chars("sitting")), 3);
    assert_eq!(edit_distance(&chars(""), &chars("ab")), 2);
    assert_eq!(char_errors(" 日本語 ", "日本"), (1, 2));
}
