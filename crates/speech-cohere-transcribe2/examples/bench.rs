//! Benchmark of the speech.rs transcriber, for the comparison described in `tools/bench/README.md`.
//!
//! The example transcribes the audios of a manifest (made by `tools/bench/manifest.py`) and writes
//! the result in the common JSON form that `tools/bench/summarize.py` reads.
//!
//! ```text
//! RAYON_NUM_THREADS=4 target/release/examples/bench --model model.gguf --manifest manifest.json -o rust.json
//! ```
//!
//! Options:
//! - `--passes N`: number of passes over the manifest (default 3).
//! - `--stages`: measure the time of the mel, the encoder and the decoder for one chunk of audio
//!   instead of the whole transcription. Use it in a run apart from the one for the table, because
//!   the parts are loaded separately.
//! - `--pause-after-warmup`: after the warmup, print the process id to the standard error and wait
//!   for a line on the standard input, so that `vmmap --summary <pid>` can be taken from outside.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use candle_core::quantized::gguf_file::Content;
use serde_json::{Value, json};
use speech_cohere_transcribe2::gguf::{KEY_PROCESSOR_CONFIG_JSON, KEY_TOKENIZER_JSON};
use speech_cohere_transcribe2::{
    Decoder, Encoder, GenerationConfig, GgufModel, Language, Tokenizer, TranscribeOptions,
    Transcriber, TranscriptMode, build_prompt, configs_from_gguf, log_mel_spectrogram,
    split_config_from_json,
};
use speech_core::read_wav_16k_mono;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Args {
    model: PathBuf,
    manifest: PathBuf,
    output: PathBuf,
    passes: usize,
    stages: bool,
    pause_after_warmup: bool,
}

fn parse_args() -> Result<Args> {
    let mut model = None;
    let mut manifest = None;
    let mut output = None;
    let mut passes = 3;
    let mut stages = false;
    let mut pause_after_warmup = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--manifest" => manifest = Some(PathBuf::from(value("--manifest")?)),
            "-o" | "--output" => output = Some(PathBuf::from(value("--output")?)),
            "--passes" => passes = value("--passes")?.parse()?,
            "--stages" => stages = true,
            "--pause-after-warmup" => pause_after_warmup = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(Args {
        model: model.ok_or("--model is required")?,
        manifest: manifest.ok_or("--manifest is required")?,
        output: output.ok_or("--output is required")?,
        passes,
        stages,
        pause_after_warmup,
    })
}

struct Entry {
    name: String,
    group: String,
    wav: String,
    audio_seconds: f64,
    language: Language,
    mode: TranscriptMode,
}

fn read_manifest(path: &Path) -> Result<Vec<Entry>> {
    let root: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let field = |e: &Value, key: &str| -> Result<String> {
        Ok(e[key]
            .as_str()
            .ok_or_else(|| format!("manifest entry has no string {key}"))?
            .to_string())
    };
    let mut entries = Vec::new();
    for e in root["entries"]
        .as_array()
        .ok_or("manifest has no entries")?
    {
        entries.push(Entry {
            name: field(e, "name")?,
            group: field(e, "group")?,
            wav: field(e, "wav")?,
            audio_seconds: e["audio_seconds"].as_f64().ok_or("no audio_seconds")?,
            language: field(e, "language")?.parse()?,
            mode: field(e, "mode")?.parse()?,
        });
    }
    if entries.is_empty() {
        return Err("the manifest is empty".into());
    }
    Ok(entries)
}

/// The resident set size of this process at one point, in bytes.
#[derive(Clone, Copy)]
struct Rss {
    /// Memory in use now.
    current: Option<u64>,
    /// The maximum so far (`getrusage`), which never goes down.
    max: Option<u64>,
}

fn rss() -> Rss {
    Rss {
        current: current_rss_bytes(),
        max: max_rss_bytes(),
    }
}

/// The maximum resident set size of this process in bytes, or `None` where it is not measured.
#[cfg(unix)]
fn max_rss_bytes() -> Option<u64> {
    // SAFETY: `getrusage` only writes into the zeroed struct that is passed to it.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return None;
        }
        usage
    };
    let value = u64::try_from(usage.ru_maxrss).ok()?;
    // macOS reports bytes, Linux reports kilobytes.
    Some(if cfg!(target_os = "macos") {
        value
    } else {
        value * 1024
    })
}

#[cfg(not(unix))]
fn max_rss_bytes() -> Option<u64> {
    None
}

/// The resident set size of this process now, in bytes, or `None` where it is not measured.
#[cfg(target_os = "macos")]
// libc marks its Mach bindings as deprecated in favor of the `mach2` crate; one call here does
// not justify another dependency.
#[allow(deprecated)]
fn current_rss_bytes() -> Option<u64> {
    // SAFETY: `task_info` writes at most `count` integers into the zeroed struct passed to it.
    unsafe {
        let mut info: libc::mach_task_basic_info = std::mem::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        let status = libc::task_info(
            libc::mach_task_self(),
            libc::MACH_TASK_BASIC_INFO,
            (&mut info as *mut libc::mach_task_basic_info).cast(),
            &mut count,
        );
        (status == libc::KERN_SUCCESS).then_some(info.resident_size)
    }
}

/// The resident set size of this process now, in bytes, from `/proc/self/statm` (in pages).
#[cfg(all(unix, not(target_os = "macos")))]
fn current_rss_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    // SAFETY: `sysconf` has no preconditions.
    let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    Some(pages * page_size)
}

#[cfg(not(unix))]
fn current_rss_bytes() -> Option<u64> {
    None
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn machine_info() -> Value {
    let (chip, os_version) = if cfg!(target_os = "macos") {
        (
            command_output("sysctl", &["-n", "machdep.cpu.brand_string"]),
            command_output("sw_vers", &["-productVersion"]),
        )
    } else {
        let chip = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        });
        (chip, command_output("uname", &["-r"]))
    };
    json!({
        "chip": chip,
        "os_version": os_version,
        "platform": std::env::consts::OS,
        "machine": std::env::consts::ARCH,
    })
}

/// Reads the file once so that the load time does not include the disk read.
fn warm_file_cache(path: &Path) -> Result<()> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; 64 << 20];
    while f.read(&mut buf)? > 0 {}
    Ok(())
}

/// The `speech.precision` of the GGUF, read from the metadata without loading the tensors.
fn gguf_precision(path: &Path) -> Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let content = Content::read(&mut reader)?;
    let value = content
        .metadata
        .get("speech.precision")
        .ok_or("the GGUF has no speech.precision")?;
    Ok(value.to_string()?.clone())
}

fn pause_for_vmmap() -> Result<()> {
    eprintln!(
        "paused after the warmup: pid {}; take `vmmap --summary {}` and press Enter",
        std::process::id(),
        std::process::id()
    );
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(())
}

fn git_commit() -> Option<String> {
    command_output("git", &["rev-parse", "HEAD"])
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let entries = read_manifest(&args.manifest)?;
    let precision = gguf_precision(&args.model)?;
    warm_file_cache(&args.model)?;

    let result = if args.stages {
        run_stages(&args, &entries)?
    } else {
        run_transcriber(&args, &entries)?
    };

    let threads = std::env::var("RAYON_NUM_THREADS").ok();
    let mut result = result;
    let obj = result
        .as_object_mut()
        .ok_or("internal: result is no object")?;
    obj.insert("implementation".into(), json!("speech.rs"));
    obj.insert("precision".into(), json!(precision));
    obj.insert(
        "threads".into(),
        match threads.as_deref().and_then(|t| t.parse::<u64>().ok()) {
            Some(n) => json!(n),
            None => json!("unset (RAYON_NUM_THREADS is not set)"),
        },
    );
    // Only a "table" run feeds the main table of `summarize.py`; the other runs are measured
    // differently (separately loaded parts, a pause) and are listed apart.
    let run_kind = if args.stages {
        "stages"
    } else if args.pause_after_warmup {
        "paused"
    } else {
        "table"
    };
    obj.insert("run_kind".into(), json!(run_kind));
    obj.insert("warmup".into(), json!(1));
    obj.insert("passes".into(), json!(args.passes));
    obj.insert("machine".into(), machine_info());
    obj.insert(
        "versions".into(),
        json!({
            "speech_rs_commit": git_commit(),
            "candle_core": "0.11.1",
            "rayon_num_threads": threads,
        }),
    );
    obj.insert(
        "matmul".into(),
        json!({
            "implementation": "candle-core default (gemm crate), Accelerate is not used",
            "version": "candle-core 0.11.1",
        }),
    );
    obj.insert(
        "files".into(),
        json!([
            {"role": "gguf", "path": std::fs::canonicalize(&args.model)?},
            {"role": "executable", "path": std::env::current_exe()?},
            {"role": "manifest", "path": std::fs::canonicalize(&args.manifest)?},
        ]),
    );
    if let Some(dir) = args.output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&result)? + "\n")?;
    println!("wrote {}", args.output.display());
    Ok(())
}

/// The memory points: the resident set size in use and the maximum so far after the load,
/// after the warmup and after the passes. Windows does not measure them, which the JSON says
/// with a note.
fn memory_points(load: Rss, warmup: Rss, passes: Rss) -> Value {
    if cfg!(unix) {
        json!({
            "after_load_rss_bytes": load.current,
            "after_warmup_rss_bytes": warmup.current,
            "after_passes_rss_bytes": passes.current,
            "after_load_max_rss_bytes": load.max,
            "after_warmup_max_rss_bytes": warmup.max,
            "after_passes_max_rss_bytes": passes.max,
        })
    } else {
        json!({"note": "memory points are not measured on this platform"})
    }
}

/// The run for the table: the whole transcription of every audio of the manifest.
fn run_transcriber(args: &Args, entries: &[Entry]) -> Result<Value> {
    let t = Instant::now();
    let transcriber = Transcriber::load(&args.model)?;
    let load_seconds = t.elapsed().as_secs_f64();
    println!("load: {load_seconds:.2} s");
    let after_load = rss();

    let mut audios = Vec::new();
    for e in entries {
        audios.push(read_wav_16k_mono(&e.wav)?);
    }
    let options = |e: &Entry| TranscribeOptions {
        language: Some(e.language),
        mode: e.mode,
    };
    transcriber.transcribe_samples(&audios[0], &options(&entries[0]))?;
    println!("warmup done");
    let after_warmup = rss();
    if args.pause_after_warmup {
        pause_for_vmmap()?;
    }

    let mut runs = Vec::new();
    for pass in 0..args.passes {
        for (e, samples) in entries.iter().zip(&audios) {
            let t = Instant::now();
            let transcription = transcriber.transcribe_samples(samples, &options(e))?;
            let seconds = t.elapsed().as_secs_f64();
            println!("pass {pass} {}: {seconds:.2} s", e.name);
            runs.push(json!({
                "pass": pass,
                "name": e.name,
                "audio_seconds": e.audio_seconds,
                "seconds": seconds,
                "text": transcription.text,
            }));
        }
    }
    Ok(json!({
        "load_seconds": load_seconds,
        "runs": runs,
        "memory_points": memory_points(after_load, after_warmup, rss()),
    }))
}

/// The run for the stages: the parts are loaded here and joined as `Transcriber` does, with the
/// time of each stage for one chunk of audio (the first FLEURS audio, which has one chunk).
fn run_stages(args: &Args, entries: &[Entry]) -> Result<Value> {
    let entry = entries
        .iter()
        .find(|e| e.group == "fleurs")
        .unwrap_or(&entries[0]);
    let t = Instant::now();
    let model = GgufModel::open(&args.model)?;
    let (encoder_config, mel) = configs_from_gguf(&model)?;
    // The processor config is parsed as in `Transcriber::load` to fail on the same input.
    split_config_from_json(model.string(KEY_PROCESSOR_CONFIG_JSON)?)?;
    let generation = GenerationConfig::from_gguf(&model)?;
    let encoder = Encoder::from_gguf(&model, &encoder_config)?;
    let decoder = Decoder::from_gguf(&model)?;
    let tokenizer = Tokenizer::from_json(model.string(KEY_TOKENIZER_JSON)?)?;
    drop(model);
    let load_seconds = t.elapsed().as_secs_f64();
    println!("load: {load_seconds:.2} s");
    let after_load = rss();

    let samples = read_wav_16k_mono(&entry.wav)?;
    let prompt = build_prompt(
        &tokenizer,
        generation.decoder_start_token_id,
        Some(entry.language),
        entry.mode,
    )?;
    let one_pass = || -> Result<(f64, f64, f64, usize)> {
        let t = Instant::now();
        let features = log_mel_spectrogram(&samples, &mel)?;
        let mel_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let encoded = encoder.encode_features(&features)?;
        let encoder_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let generated = decoder.generate(
            &encoded,
            &prompt,
            generation.max_length,
            generation.eos_token_id,
        )?;
        let decoder_seconds = t.elapsed().as_secs_f64();
        Ok((
            mel_seconds,
            encoder_seconds,
            decoder_seconds,
            generated.len(),
        ))
    };

    one_pass()?;
    println!("warmup done");
    let after_warmup = rss();
    if args.pause_after_warmup {
        pause_for_vmmap()?;
    }

    let mut stages = Vec::new();
    for pass in 0..args.passes {
        let (mel_seconds, encoder_seconds, decoder_seconds, tokens) = one_pass()?;
        println!(
            "pass {pass} {}: mel {mel_seconds:.3} s, encoder {encoder_seconds:.3} s, decoder {decoder_seconds:.3} s ({tokens} tokens)",
            entry.name
        );
        stages.push(json!({
            "pass": pass,
            "name": entry.name,
            "mel_seconds": mel_seconds,
            "encoder_seconds": encoder_seconds,
            "decoder_seconds": decoder_seconds,
            "decoder_tokens": tokens,
        }));
    }
    Ok(json!({
        "load_seconds": load_seconds,
        "runs": [],
        "stages": stages,
        "memory_points": memory_points(after_load, after_warmup, rss()),
    }))
}
