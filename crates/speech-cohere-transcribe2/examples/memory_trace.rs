//! Memory trace of the speech.rs transcriber, to find where the memory grows while long audios
//! are processed.
//!
//! The example runs the pipeline of `Transcriber` (split, mel, encoder, decoder) with the same
//! parts, and records the memory at the boundaries of the stages. It counts the allocations with
//! a `#[global_allocator]` wrapper, so that the bytes in use by live allocations are told apart
//! from the pages that the process keeps after they are freed (the resident set size and, on
//! macOS, `phys_footprint`). The wrapper adds work to every allocation, so do not use this
//! example for the timings of the table; `examples/bench.rs` is for those.
//!
//! ```text
//! RAYON_NUM_THREADS=4 target/release/examples/memory_trace \
//!     --model model.gguf --manifest manifest.json -o trace.json [--pause-at-end]
//! ```
//!
//! Options:
//! - `--pause-at-end`: after all the audios, print the process id to the standard error and wait
//!   for a line on the standard input, so that `vmmap --summary <pid>` and `heap <pid>` can be
//!   taken from outside.
//!
//! The JSON has these parts:
//! - `load`: marks after `GgufModel::open`, `Encoder::from_gguf`, `Decoder::from_gguf` and after
//!   the `GgufModel` is dropped; `after_load`, `after_warmup` and `after_all_audios` are single
//!   marks (the warmup is the first audio of the manifest, with its marks discarded).
//! - `audios`: for each audio, the chunks (the split is `split_audio`, as in
//!   `Transcriber::transcribe_samples`), each with the marks `mel`, `subsampling`, `layer_N`,
//!   `final_norm`, `bridge`, `encoder_done` (after the encoder's intermediate outputs are
//!   dropped), `decoder_start` and `decoder_generate` (the generation after `start`), and the
//!   texts of the chunks and of the audio.
//!
//! A mark has:
//! - `live_bytes`: bytes in live allocations now.
//! - `segment_peak_live_bytes`: the maximum of `live_bytes` since the previous mark.
//! - `big_allocations_at_peak_bytes`: sizes (descending) of the live allocations of 8 MiB or more
//!   at the time of that maximum.
//! - `rss_bytes`, `max_rss_bytes`: resident set size now and the maximum so far.
//! - `phys_footprint_bytes`: macOS only (`null` elsewhere).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use candle_core::quantized::gguf_file::Content;
use serde_json::{Value, json};
use speech_cohere_transcribe2::gguf::{KEY_PROCESSOR_CONFIG_JSON, KEY_TOKENIZER_JSON};
use speech_cohere_transcribe2::{
    Decoder, Encoder, GenerationConfig, GgufModel, Language, MelConfig, Tokenizer, TranscriptMode,
    build_prompt, configs_from_gguf, log_mel_spectrogram, split_config_from_json,
};
use speech_core::{join_chunk_texts, read_wav_16k_mono, split_audio, strip_py_whitespace};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Allocations of at least this size are listed.
const BIG: usize = 8 << 20;
/// Number of big allocations the table can hold at once.
const SLOTS: usize = 1024;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Bytes in live allocations.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// The maximum of `LIVE` since the last mark.
static SEGMENT_PEAK: AtomicUsize = AtomicUsize::new(0);
/// Set when the big allocations changed since `Tables::at_peak` was copied.
static DIRTY: AtomicBool = AtomicBool::new(false);
static LOCK: AtomicBool = AtomicBool::new(false);

/// `(address, size)` of the big allocations; an empty slot has size 0. The tables are fixed so
/// that the allocator never allocates.
struct Tables {
    now: [(usize, usize); SLOTS],
    at_peak: [(usize, usize); SLOTS],
}

struct Shared(UnsafeCell<Tables>);

// SAFETY: every access goes through `with_tables`, which holds `LOCK`.
unsafe impl Sync for Shared {}

static TABLES: Shared = Shared(UnsafeCell::new(Tables {
    now: [(0, 0); SLOTS],
    at_peak: [(0, 0); SLOTS],
}));

fn with_tables<R>(f: impl FnOnce(&mut Tables) -> R) -> R {
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
    // SAFETY: `LOCK` is held, so no other thread touches the tables.
    let result = f(unsafe { &mut *TABLES.0.get() });
    LOCK.store(false, Ordering::Release);
    result
}

fn add_live(size: usize) {
    let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    let previous = SEGMENT_PEAK.fetch_max(live, Ordering::Relaxed);
    if live > previous && DIRTY.load(Ordering::Relaxed) {
        with_tables(|t| {
            if DIRTY.swap(false, Ordering::Relaxed) {
                t.at_peak = t.now;
            }
        });
    }
}

fn added(address: usize, size: usize) {
    if size >= BIG {
        with_tables(|t| {
            if let Some(slot) = t.now.iter_mut().find(|s| s.1 == 0) {
                *slot = (address, size);
            }
            DIRTY.store(true, Ordering::Relaxed);
        });
    }
    add_live(size);
}

fn removed(address: usize, size: usize) {
    LIVE.fetch_sub(size, Ordering::Relaxed);
    if size >= BIG {
        with_tables(|t| {
            if let Some(slot) = t.now.iter_mut().find(|s| s.0 == address && s.1 != 0) {
                *slot = (0, 0);
            }
            DIRTY.store(true, Ordering::Relaxed);
        });
    }
}

struct CountingAllocator;

// SAFETY: every call is forwarded to `System`; the counting only reads the arguments and the
// returned pointer.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            added(ptr as usize, layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            added(ptr as usize, layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // Removed first: once `System` frees the block, another thread may get the address.
        removed(ptr as usize, layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.size() >= BIG || new_size >= BIG {
            // Allocate, copy and free, so that the table sees both blocks.
            // SAFETY: the caller guarantees `new_size` is valid for `layout.align()`.
            let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
            let new_ptr = unsafe { self.alloc(new_layout) };
            if !new_ptr.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
                    self.dealloc(ptr, layout);
                }
            }
            return new_ptr;
        }
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            add_live(new_size);
        }
        new_ptr
    }
}

/// The resident set size at one point, in bytes.
struct Rss {
    current: Option<u64>,
    max: Option<u64>,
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

/// The physical footprint of this process in bytes (the value Activity Monitor and
/// `/usr/bin/time -l` report), or `None` outside macOS.
#[cfg(target_os = "macos")]
fn phys_footprint_bytes() -> Option<u64> {
    // SAFETY: `proc_pid_rusage` writes one `rusage_info_v2` into the zeroed buffer.
    unsafe {
        let mut info: libc::rusage_info_v2 = std::mem::zeroed();
        let status = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            (&mut info as *mut libc::rusage_info_v2).cast(),
        );
        (status == 0).then_some(info.ri_phys_footprint)
    }
}

#[cfg(not(target_os = "macos"))]
fn phys_footprint_bytes() -> Option<u64> {
    None
}

/// Records the memory at marks, and starts a new segment at each mark.
struct Tracer {
    started: Instant,
}

impl Tracer {
    fn new() -> Self {
        let tracer = Self {
            started: Instant::now(),
        };
        tracer.mark("trace_start");
        tracer
    }

    /// Reads the memory and starts a new segment (the maximum restarts from the current value).
    fn mark(&self, label: &str) -> Value {
        let rss = Rss {
            current: current_rss_bytes(),
            max: max_rss_bytes(),
        };
        let phys_footprint = phys_footprint_bytes();
        let seconds = self.started.elapsed().as_secs_f64();
        let mut big = [0usize; SLOTS];
        let (live, peak) = with_tables(|t| {
            let live = LIVE.load(Ordering::Relaxed);
            let peak = SEGMENT_PEAK.load(Ordering::Relaxed).max(live);
            for (out, slot) in big.iter_mut().zip(&t.at_peak) {
                *out = slot.1;
            }
            // The next segment starts here: its peak is the current value, and the allocations
            // alive now are the ones at that peak.
            t.at_peak = t.now;
            DIRTY.store(false, Ordering::Relaxed);
            SEGMENT_PEAK.store(live, Ordering::Relaxed);
            (live, peak)
        });
        let mut sizes: Vec<usize> = big.into_iter().filter(|&s| s != 0).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        json!({
            "label": label,
            "seconds_since_start": seconds,
            "live_bytes": live,
            "segment_peak_live_bytes": peak,
            "big_allocations_at_peak_bytes": sizes,
            "rss_bytes": rss.current,
            "max_rss_bytes": rss.max,
            "phys_footprint_bytes": phys_footprint,
        })
    }
}

struct Args {
    model: PathBuf,
    manifest: PathBuf,
    output: PathBuf,
    pause_at_end: bool,
}

fn parse_args() -> Result<Args> {
    let mut model = None;
    let mut manifest = None;
    let mut output = None;
    let mut pause_at_end = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--manifest" => manifest = Some(PathBuf::from(value("--manifest")?)),
            "-o" | "--output" => output = Some(PathBuf::from(value("--output")?)),
            "--pause-at-end" => pause_at_end = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(Args {
        model: model.ok_or("--model is required")?,
        manifest: manifest.ok_or("--manifest is required")?,
        output: output.ok_or("--output is required")?,
        pause_at_end,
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
        "paused at the end: pid {}; take `vmmap --summary {}` and `heap {}`, then press Enter",
        std::process::id(),
        std::process::id(),
        std::process::id()
    );
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(())
}

/// The parts of the transcriber, loaded here as `Transcriber::load` does.
struct Parts {
    mel: MelConfig,
    split: speech_core::SplitConfig,
    generation: GenerationConfig,
    encoder: Encoder,
    decoder: Decoder,
    tokenizer: Tokenizer,
}

/// Loads the parts and records the memory after each step.
fn load_parts(path: &Path, tracer: &Tracer, marks: &mut Vec<Value>) -> Result<Parts> {
    let model = GgufModel::open(path)?;
    marks.push(tracer.mark("after_gguf_open"));
    let (encoder_config, mel) = configs_from_gguf(&model)?;
    let split = split_config_from_json(model.string(KEY_PROCESSOR_CONFIG_JSON)?)?;
    let generation = GenerationConfig::from_gguf(&model)?;
    let encoder = Encoder::from_gguf(&model, &encoder_config)?;
    marks.push(tracer.mark("after_encoder_from_gguf"));
    let decoder = Decoder::from_gguf(&model)?;
    marks.push(tracer.mark("after_decoder_from_gguf"));
    let tokenizer = Tokenizer::from_json(model.string(KEY_TOKENIZER_JSON)?)?;
    drop(model);
    marks.push(tracer.mark("after_model_dropped"));
    Ok(Parts {
        mel,
        split,
        generation,
        encoder,
        decoder,
        tokenizer,
    })
}

/// Index of the largest value; the smallest index among equal values (as the decoder does).
fn argmax_first(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// Transcribes one audio as `Transcriber::transcribe_samples` does, with a mark at each stage
/// of each chunk.
fn trace_audio(parts: &Parts, entry: &Entry, tracer: &Tracer) -> Result<Value> {
    let samples = read_wav_16k_mono(&entry.wav)?;
    let min = parts.mel.min_samples();
    if samples.len() < min {
        return Err(format!(
            "{} has {} samples, fewer than {min}",
            entry.name,
            samples.len()
        )
        .into());
    }
    let prompt = build_prompt(
        &parts.tokenizer,
        parts.generation.decoder_start_token_id,
        Some(entry.language),
        entry.mode,
    )?;
    let n_mels = parts.encoder.config().num_mel_bins;
    let mut chunks = Vec::new();
    let mut texts = Vec::new();
    for range in split_audio(&samples, &parts.split)? {
        let mut marks = Vec::new();
        tracer.mark("chunk_start");
        let features = log_mel_spectrogram(&samples[range.clone()], &parts.mel)?;
        marks.push(tracer.mark("mel"));
        let encoded = parts
            .encoder
            .forward_trace_with(&features.mel, features.valid_frames, n_mels, &mut |stage| {
                marks.push(tracer.mark(stage));
            })?
            .bridge;
        marks.push(tracer.mark("encoder_done"));

        let mut state = parts.decoder.start(&encoded)?;
        marks.push(tracer.mark("decoder_start"));
        let mut generated = Vec::new();
        let mut logits = parts.decoder.forward(&mut state, &prompt)?;
        loop {
            let last = logits.dim(0)? - 1;
            let next = argmax_first(&logits.get(last)?.to_vec1::<f32>()?);
            generated.push(next);
            if next == parts.generation.eos_token_id
                || prompt.len() + generated.len() >= parts.generation.max_length
            {
                break;
            }
            logits = parts.decoder.forward(&mut state, &[next])?;
        }
        marks.push(tracer.mark("decoder_generate"));

        let mut ids = prompt.to_vec();
        ids.extend_from_slice(&generated);
        let text = strip_py_whitespace(&parts.tokenizer.decode(&ids)?).to_string();
        chunks.push(json!({
            "start_sample": range.start,
            "end_sample": range.end,
            "encoder_frames": encoded.dim(0)?,
            "generated_tokens": generated.len(),
            "text": text,
            "marks": marks,
        }));
        texts.push(text);
    }
    let text = join_chunk_texts(&texts, Some(entry.language.code()));
    Ok(json!({
        "name": entry.name,
        "group": entry.group,
        "audio_seconds": entry.audio_seconds,
        "text": text,
        "chunks": chunks,
    }))
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let entries = read_manifest(&args.manifest)?;
    let precision = gguf_precision(&args.model)?;

    let tracer = Tracer::new();
    let mut load_marks = Vec::new();
    let parts = load_parts(&args.model, &tracer, &mut load_marks)?;
    let after_load = tracer.mark("after_load");
    println!("load done");

    // The warmup is the first audio, as in `bench`; its marks are discarded.
    trace_audio(&parts, &entries[0], &tracer)?;
    let after_warmup = tracer.mark("after_warmup");
    println!("warmup done");

    let mut audios = Vec::new();
    for e in &entries {
        let audio = trace_audio(&parts, e, &tracer)?;
        println!("{}: done", e.name);
        audios.push(audio);
    }
    let after_all = tracer.mark("after_all_audios");
    if args.pause_at_end {
        pause_for_vmmap()?;
    }

    let result = json!({
        "implementation": "speech.rs",
        "tool": "memory_trace",
        "precision": precision,
        "threads": std::env::var("RAYON_NUM_THREADS").ok(),
        "platform": std::env::consts::OS,
        "machine": std::env::consts::ARCH,
        "big_allocation_threshold_bytes": BIG,
        "model": std::fs::canonicalize(&args.model)?,
        "manifest": std::fs::canonicalize(&args.manifest)?,
        "load": load_marks,
        "after_load": after_load,
        "after_warmup": after_warmup,
        "audios": audios,
        "after_all_audios": after_all,
    });
    if let Some(dir) = args.output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&result)? + "\n")?;
    println!("wrote {}", args.output.display());
    Ok(())
}
