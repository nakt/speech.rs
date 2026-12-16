//! Agreement of the q8 (Q8_0) GGUF with the official implementation.
//!
//! (a) The token ids of every chunk of the six reference audios must equal the official ids.
//! This is judged strictly on macOS aarch64 only; other platforms tolerate mismatches at
//! near-tie steps (official top-two logit gap below 0.01) and fail on any other mismatch.
//! (b) The character error rate of the q8 transcripts of the 56 FLEURS outputs (28 clips, two
//! modes) against the official texts must be at most 0.25%. The same 56 outputs are also
//! transcribed from the f32 GGUF and reported (not judged).
//!
//! Both tests need the q8 GGUF, the large reference data or the downloaded model; without them
//! they print the reason and pass (they fail with `SPEECH_RS_REQUIRE_DATA=1`).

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
/// Outside macOS aarch64, a token mismatch is tolerated only at a step whose official top-two
/// logit gap is below this value.
const NEAR_TIE_GAP: f32 = 0.01;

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

/// Difference of the two largest values of one row of logits.
fn top_two_gap(row: &[f32]) -> f32 {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in row {
        if v > first {
            second = first;
            first = v;
        } else if v > second {
            second = v;
        }
    }
    first - second
}

#[test]
fn q8_token_ids_match_the_official_ids_on_all_reference_chunks() {
    let Some(q8) = Q8.as_ref() else {
        eprintln!("skipped: the q8 GGUF is not available");
        return;
    };
    let Some(large) = common::large_data_dir() else {
        eprintln!("skipped: the large reference data is not available");
        return;
    };
    let fixtures = common::fixtures_dir();
    let started = Instant::now();
    let mut failures = Vec::new();
    let mut compared = 0;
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
            let (logits, shape) = common::read_f32_tensor(
                &large.join(format!("{audio}.safetensors")),
                &format!("chunk{c}.decoder.logits"),
            );
            let gap = (step < shape[0])
                .then(|| top_two_gap(&logits[step * shape[1]..(step + 1) * shape[1]]));
            let message = format!(
                "{audio} chunk {c}: first differing step {step} (official gap between the top two logits: {gap:?}); \
                 rust {} tokens, official {} tokens",
                generated.len(),
                expected.len()
            );
            println!("q8 {message}");
            failures.push((message, gap));
        }
    }
    println!(
        "q8 reference chunks: {compared} compared in {:?}",
        started.elapsed()
    );
    assert_eq!(compared, 10);
    // The exact-match criterion was measured on macOS aarch64 only. Elsewhere the dither
    // (platform libm) or candle's 256-element input blocks on x86 can flip the closest step
    // (zh_verbatim_over35 chunk 0, step 41, official gap 0.0018). Until those criteria are
    // decided, other platforms tolerate only mismatches at steps whose official top-two gap is
    // below `NEAR_TIE_GAP`, and still fail on any other mismatch.
    let judged: Vec<&String> = if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        failures.iter().map(|(m, _)| m).collect()
    } else {
        failures
            .iter()
            .filter(|(_, gap)| !gap.is_some_and(|g| g < NEAR_TIE_GAP))
            .map(|(m, _)| m)
            .collect()
    };
    if judged.len() < failures.len() {
        println!(
            "q8 reference chunks: {} near-tie mismatch(es) reported but not judged on this platform",
            failures.len() - judged.len()
        );
    }
    let judged: Vec<&str> = judged.into_iter().map(String::as_str).collect();
    assert!(judged.is_empty(), "{}", judged.join("\n"));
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
