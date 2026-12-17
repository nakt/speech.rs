//! Agreement of the q8 (Q8_0) GGUF with the official implementation.
//!
//! (a) Every step of the 10 chunks (684 steps) of the six reference audios is compared with the
//! official token. The test gives the prompt to `Decoder::forward`, takes the top-1 token of the
//! last row of the logits (the smallest id among equal logits, as `Decoder::generate` does) as
//! the Rust token of the step, compares it with the official `generated_ids[step]`, and then
//! feeds the official token to go to the next step. Feeding the official token keeps the steps
//! after a mismatch comparable: a free greedy run would diverge after the first mismatch, and a
//! mismatch to a token other than the official top 2, or a difference in length only, would be
//! hidden. Until the first mismatch the computation is the same as that of `generate`.
//! Every mismatch (audio, chunk, step, official gap between the top two logits, Rust and
//! official tokens, whether the Rust token is the official top 2, allowed or failed) is printed.
//! The gap and the official top-two tokens come from the fixture `decoder_top2.json`, so (a)
//! does not need the large reference data.
//!
//! The criterion of (a) depends on the platform (`judge_deviations`):
//! - macOS aarch64: no mismatch is allowed. This is the same as the greedy ids being equal to
//!   the official ids.
//! - x86_64 (on any OS, because the path of the Q8_0 kernel is chosen by the CPU and not by the
//!   OS): a mismatch is allowed only when the official gap is below `X86_MAX_ALLOWED_GAP`
//!   (0.05) and the Rust token is the official top 2, that is, a swap at a near tie. Any other
//!   mismatch fails. The first measured x86 mismatch was one such swap, with the official gap
//!   0.0194 (`zh_verbatim_over35`, chunk 0, step 7), so 0.05 is about 2.5 times that gap; the
//!   all-step comparison also found a swap at step 41 (gap 0.0018) of the same chunk, on both
//!   the 256-element and the 32-element paths. On x86_64 the test also runs the free
//!   greedy generation of each chunk and prints the Rust and official token counts of each
//!   chunk and the character error rate of the final text of each audio against the official
//!   text (printed, not judged).
//! - other platforms: the mismatches are printed and not judged (no measurement, no criterion).
//!
//! (b) The character error rate of the q8 transcripts of the 56 FLEURS outputs (28 clips, two
//! modes) against the official texts must be at most 0.25% on every platform. The same 56
//! outputs are also transcribed from the f32 GGUF and reported (not judged).
//!
//! Both tests need the q8 GGUF and the downloaded model (with `tests/samples.json`); without
//! them they print the reason and pass (they fail with `SPEECH_RS_REQUIRE_DATA=1`).
//!
//! The CI workflow `model-check` runs this file on macOS and Windows with
//! `SPEECH_RS_REQUIRE_DATA=1`, and judges (a) and (b). With `SPEECH_RS_Q8_REPORT_ONLY=1` the
//! tests print their results and do not judge them: neither (a) nor `MAX_CER` in (b) is
//! asserted (the counts, 10 chunks, 684 steps and 56 outputs, still are, because they detect a
//! wrong download). `bench-windows` runs with `SPEECH_RS_Q8_REPORT_ONLY=1`.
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

use candle_core::Tensor;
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
/// On x86_64 a mismatch is allowed only when the official gap between the top two logits is
/// below this. The measured x86 mismatch has the gap 0.0194; 0.05 is about 2.5 times that.
const X86_MAX_ALLOWED_GAP: f64 = 0.05;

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

    /// The valid encoder frames of one chunk.
    fn encode(&self, samples: &[f32]) -> Tensor {
        let features = log_mel_spectrogram(samples, &self.mel_config).unwrap();
        self.encoder.encode_features(&features).unwrap()
    }

    /// Greedy generation for one chunk from `prompt`; returns the generated ids.
    fn generate(&self, samples: &[f32], prompt: &[u32]) -> Vec<u32> {
        let encoded = self.encode(samples);
        self.decoder
            .generate(
                &encoded,
                prompt,
                self.generation.max_length,
                self.generation.eos_token_id,
            )
            .unwrap()
    }

    /// The Rust top-1 token of every step of `official`, when the official token of each step is
    /// given to the decoder to go to the next step.
    fn teacher_forced_top1(&self, samples: &[f32], prompt: &[u32], official: &[u32]) -> Vec<u32> {
        let encoded = self.encode(samples);
        let mut state = self.decoder.start(&encoded).unwrap();
        let mut logits = self.decoder.forward(&mut state, prompt).unwrap();
        let mut top1 = Vec::with_capacity(official.len());
        for (step, &token) in official.iter().enumerate() {
            let last = logits.dim(0).unwrap() - 1;
            top1.push(argmax_first(
                &logits.get(last).unwrap().to_vec1::<f32>().unwrap(),
            ));
            if step + 1 < official.len() {
                logits = self.decoder.forward(&mut state, &[token]).unwrap();
            }
        }
        top1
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
        self.decode_text(&prompt, &generated)
    }

    fn decode_text(&self, prompt: &[u32], generated: &[u32]) -> String {
        let all: Vec<u32> = prompt
            .iter()
            .copied()
            .chain(generated.iter().copied())
            .collect();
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
        // The `model-check` workflow reads `level=` from this line; keep the `level=<name>;` form.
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

/// The first of the largest values; the smallest id among equal values (as `Decoder::generate`).
fn argmax_first(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// The platform class that selects the criterion of (a).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Platform {
    MacosAarch64,
    X86_64,
    Other,
}

impl Platform {
    fn current() -> Self {
        if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
            Self::MacosAarch64
        } else if cfg!(target_arch = "x86_64") {
            Self::X86_64
        } else {
            Self::Other
        }
    }
}

/// One step where the Rust top-1 token differs from the official token.
#[derive(Clone, Debug)]
struct Deviation {
    audio: String,
    chunk: usize,
    step: usize,
    /// The official gap between the top two logits at this step.
    gap: f64,
    rust: u32,
    official: u32,
    /// True when the Rust token is the official top-2 token of this step.
    rust_is_official_top2: bool,
}

impl Deviation {
    /// True when the criterion of `platform` allows this mismatch.
    fn is_allowed(&self, platform: Platform) -> bool {
        platform == Platform::X86_64 && self.gap < X86_MAX_ALLOWED_GAP && self.rust_is_official_top2
    }
}

/// The result of judging the mismatches of (a) on a platform.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// Every mismatch is allowed; `allowed` is their number.
    Pass { allowed: usize },
    /// `failed` mismatches are not allowed.
    Fail { failed: usize },
    /// No criterion on this platform.
    NotJudged,
}

/// Judges the mismatches of (a): macOS aarch64 allows none, x86_64 allows only a swap to the
/// official top 2 where the official gap is below `X86_MAX_ALLOWED_GAP`, other platforms are
/// not judged.
fn judge_deviations(deviations: &[Deviation], platform: Platform) -> Verdict {
    if platform == Platform::Other {
        return Verdict::NotJudged;
    }
    let allowed = deviations.iter().filter(|d| d.is_allowed(platform)).count();
    let failed = deviations.len() - allowed;
    if failed == 0 {
        Verdict::Pass { allowed }
    } else {
        Verdict::Fail { failed }
    }
}

fn describe(d: &Deviation, platform: Platform) -> String {
    let outcome = match platform {
        Platform::Other => "not judged",
        _ if d.is_allowed(platform) => "allowed",
        _ => "FAILED",
    };
    format!(
        "{} chunk {} step {}: official gap {:.4}, rust token {}, official token {}, \
         rust token is the official top 2: {}, {outcome}",
        d.audio, d.chunk, d.step, d.gap, d.rust, d.official, d.rust_is_official_top2
    )
}

#[test]
fn q8_token_ids_match_the_official_ids_on_all_reference_chunks() {
    let Some(q8) = Q8.as_ref() else {
        eprintln!("skipped: the q8 GGUF is not available");
        return;
    };
    print_cpu_path();
    let platform = Platform::current();
    let fixtures = common::fixtures_dir();
    let top2_fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("decoder_top2.json")).unwrap())
            .unwrap();
    let started = Instant::now();
    let mut deviations = Vec::new();
    let (mut chunks, mut steps) = (0, 0);
    for audio in REFERENCE_AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join(format!("{audio}.json"))).unwrap())
                .unwrap();
        let wav =
            speech_core::read_wav_16k_mono(fixtures.join(meta["audio_file"].as_str().unwrap()))
                .unwrap();
        let mut free_texts = Vec::new();
        for (c, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let start = chunk["start_sample"].as_u64().unwrap() as usize;
            let end = chunk["end_sample"].as_u64().unwrap() as usize;
            let samples = &wav[start..end];
            let prompt = ids(&chunk["prompt_ids"]);
            let expected = ids(&chunk["generated_ids"]);
            let official = official_top2(&top2_fixture, audio, c);
            assert_eq!(official.gap.len(), expected.len(), "{audio} chunk {c}");
            let rust = q8.teacher_forced_top1(samples, &prompt, &expected);
            let mut chunk_deviations = Vec::new();
            for (step, (&r, &o)) in rust.iter().zip(&expected).enumerate() {
                if r != o {
                    chunk_deviations.push(Deviation {
                        audio: audio.to_string(),
                        chunk: c,
                        step,
                        gap: official.gap[step],
                        rust: r,
                        official: o,
                        rust_is_official_top2: official.top2[step] == r,
                    });
                }
            }
            let allowed = chunk_deviations
                .iter()
                .filter(|d| d.is_allowed(platform))
                .count();
            for d in &chunk_deviations {
                println!("q8 mismatch {}", describe(d, platform));
            }
            println!(
                "q8 {audio} chunk {c}: {} steps, {} mismatch(es), {allowed} allowed",
                expected.len(),
                chunk_deviations.len()
            );
            chunks += 1;
            steps += expected.len();
            deviations.extend(chunk_deviations);
            if platform == Platform::X86_64 {
                let generated = q8.generate(samples, &prompt);
                println!(
                    "q8 {audio} chunk {c}: free greedy generation {} tokens, official {} tokens",
                    generated.len(),
                    expected.len()
                );
                free_texts.push(q8.decode_text(&prompt, &generated));
            }
        }
        if platform == Platform::X86_64 {
            let texts: Vec<&str> = free_texts.iter().map(String::as_str).collect();
            let text = speech_core::join_chunk_texts(&texts, meta["language"].as_str());
            let (e, n) = char_errors(&text, meta["text"].as_str().unwrap());
            println!(
                "q8 {audio}: free greedy final text, character error rate {:.4}% ({e} / {n})",
                100.0 * e as f64 / n as f64
            );
        }
    }
    let allowed = deviations.iter().filter(|d| d.is_allowed(platform)).count();
    println!(
        "q8 reference chunks: {chunks} chunks, {steps} steps, {} mismatch(es), {allowed} allowed, {:?}",
        deviations.len(),
        started.elapsed()
    );
    assert_eq!((chunks, steps), (10, 684));
    if report_only() {
        println!("q8 reference chunks: SPEECH_RS_Q8_REPORT_ONLY=1, the mismatches are not judged");
        return;
    }
    match judge_deviations(&deviations, platform) {
        Verdict::Pass { .. } => {}
        Verdict::Fail { failed } => panic!(
            "{failed} mismatch(es) of the q8 token ids are not allowed on {platform:?}:\n{}",
            deviations
                .iter()
                .map(|d| describe(d, platform))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        Verdict::NotJudged => {
            println!("q8 reference chunks: the mismatches are not judged on this platform");
        }
    }
}

fn deviation(gap: f64, rust_is_official_top2: bool) -> Deviation {
    Deviation {
        audio: "a".to_string(),
        chunk: 0,
        step: 7,
        gap,
        rust: 537,
        official: 4609,
        rust_is_official_top2,
    }
}

#[test]
fn x86_allows_a_swap_to_the_official_top2_below_the_gap_limit() {
    let swap = deviation(0.0194, true);
    assert_eq!(
        judge_deviations(&[swap], Platform::X86_64),
        Verdict::Pass { allowed: 1 }
    );
    assert_eq!(
        judge_deviations(&[], Platform::X86_64),
        Verdict::Pass { allowed: 0 }
    );
}

#[test]
fn x86_fails_a_mismatch_with_a_gap_of_the_limit_or_more() {
    let wide = deviation(X86_MAX_ALLOWED_GAP, true);
    assert_eq!(
        judge_deviations(&[deviation(0.0194, true), wide], Platform::X86_64),
        Verdict::Fail { failed: 1 }
    );
}

#[test]
fn x86_fails_a_mismatch_to_a_token_other_than_the_official_top2() {
    let other = deviation(0.0018, false);
    assert_eq!(
        judge_deviations(&[other], Platform::X86_64),
        Verdict::Fail { failed: 1 }
    );
}

#[test]
fn macos_aarch64_fails_any_mismatch() {
    assert_eq!(
        judge_deviations(&[deviation(0.0018, true)], Platform::MacosAarch64),
        Verdict::Fail { failed: 1 }
    );
    assert_eq!(
        judge_deviations(&[], Platform::MacosAarch64),
        Verdict::Pass { allowed: 0 }
    );
}

#[test]
fn other_platforms_do_not_judge() {
    assert_eq!(
        judge_deviations(&[deviation(1.0, false)], Platform::Other),
        Verdict::NotJudged
    );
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
