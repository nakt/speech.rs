//! Conversion of audio files to 16 kHz mono samples.
//!
//! The libraries accept 16 kHz mono samples only. This module reads wav, mp3 and m4a files
//! (and wav files in other formats) and converts them packet by packet, so that the decoded
//! audio of the whole input is never held in memory at its original sampling rate.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use hound::{SampleFormat, WavReader};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler, WindowFunction};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Sampling rate of the converted samples.
pub const TARGET_RATE: u32 = 16_000;

/// Target number of input frames in one FFT block of the resampler.
const RESAMPLER_BLOCK: usize = 1024;

/// Result of loading an audio file.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioInput {
    /// The file is a 16 kHz, mono, 16-bit integer wav file and needs no conversion.
    ///
    /// Pass it to `speech_core::read_wav_16k_mono`.
    Wav16kMono,
    /// 16 kHz mono samples converted from the file.
    Samples(Vec<f32>),
}

/// Loads an audio file.
///
/// A 16 kHz, mono, 16-bit integer wav file is not converted ([`AudioInput::Wav16kMono`]).
/// Every other file is decoded and converted to 16 kHz mono samples ([`AudioInput::Samples`]).
/// Errors include the path of the file. A file with no audio samples is an error.
pub fn load_audio(path: &Path) -> Result<AudioInput> {
    if let Some(frames) = wav_16k_mono_i16_frames(path) {
        if frames == 0 {
            bail!("no audio samples in {}", path.display());
        }
        return Ok(AudioInput::Wav16kMono);
    }
    let samples = decode_to_16k_mono(path)
        .with_context(|| format!("failed to read audio file {}", path.display()))?;
    Ok(AudioInput::Samples(samples))
}

/// Returns the number of frames if the file is a 16 kHz, mono, 16-bit integer wav file.
fn wav_16k_mono_i16_frames(path: &Path) -> Option<u32> {
    let reader = WavReader::open(path).ok()?;
    let spec = reader.spec();
    let matches = spec.sample_rate == TARGET_RATE
        && spec.channels == 1
        && spec.sample_format == SampleFormat::Int
        && spec.bits_per_sample == 16;
    matches.then(|| reader.duration())
}

/// Decodes an audio file and converts it to 16 kHz mono samples.
///
/// The channels are averaged per frame, and a sampling rate other than 16 kHz is converted
/// with a resampler. Delay and padding frames that the container reports are removed.
pub fn decode_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .with_context(|| format!("unsupported or unreadable format in {}", path.display()))?;
    let track = format
        .default_track(TrackType::Audio)
        .with_context(|| format!("no audio track in {}", path.display()))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .with_context(|| format!("no audio codec parameters in {}", path.display()))?;
    // Gapless is on by default: the decoder trims the delay and padding frames.
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .with_context(|| format!("unsupported audio codec in {}", path.display()))?;

    let mut converter = Converter::default();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(e) => return Err(e).context("failed to read a packet"),
        };
        if packet.track_id != track_id {
            continue;
        }
        let buffer = match decoder.decode(&packet) {
            Ok(buffer) => buffer,
            // A damaged packet is skipped; the rest of the file is still decoded.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(e).context("failed to decode a packet"),
        };
        let spec = buffer.spec();
        let channels = spec.channels().count();
        if channels == 0 || buffer.frames() == 0 {
            continue;
        }
        buffer.copy_to_vec_interleaved::<f32>(&mut interleaved);
        mono.clear();
        mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
        converter.push(spec.rate(), &mono)?;
    }
    let samples = converter.finish()?;
    if samples.is_empty() {
        bail!("no audio samples in {}", path.display());
    }
    Ok(samples)
}

/// Converts mono samples of one sampling rate to 16 kHz, a block at a time.
#[derive(Default)]
struct Converter {
    /// Sampling rate of the input, set by the first block.
    rate: Option<u32>,
    resampler: Option<Fft<f32>>,
    /// Input frames not yet taken by the resampler.
    pending: Vec<f32>,
    /// Output frames of the resampler per call.
    block: Vec<f32>,
    /// Frames at the start of the resampler output that are the resampler delay.
    skip: usize,
    /// Number of input frames received.
    frames_in: u64,
    /// Converted 16 kHz samples.
    out: Vec<f32>,
}

impl Converter {
    fn push(&mut self, rate: u32, mono: &[f32]) -> Result<()> {
        match self.rate {
            None => {
                if rate == 0 {
                    bail!("the sampling rate is 0 Hz");
                }
                self.rate = Some(rate);
                if rate != TARGET_RATE {
                    let resampler = new_resampler(rate)?;
                    self.skip = resampler.output_delay();
                    self.block = vec![0.0; resampler.output_frames_max()];
                    self.resampler = Some(resampler);
                }
            }
            Some(first) if first != rate => {
                bail!("the sampling rate changes in the file ({first} Hz to {rate} Hz)");
            }
            Some(_) => {}
        }
        self.frames_in += mono.len() as u64;
        if self.resampler.is_none() {
            self.out.extend_from_slice(mono);
            return Ok(());
        }
        self.pending.extend_from_slice(mono);
        self.drain_full_chunks()
    }

    /// Resamples the pending input while it holds at least one full chunk.
    fn drain_full_chunks(&mut self) -> Result<()> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(());
        };
        let mut consumed = 0;
        loop {
            let need = resampler.input_frames_next();
            if self.pending.len() - consumed < need {
                break;
            }
            let input = InterleavedSlice::new(&self.pending[consumed..consumed + need], 1, need)
                .context("failed to wrap the resampler input")?;
            let capacity = self.block.len();
            let mut output = InterleavedSlice::new_mut(&mut self.block, 1, capacity)
                .context("failed to wrap the resampler output")?;
            let (used, produced) = resampler
                .process_into_buffer(&input, &mut output, None)
                .context("resampling failed")?;
            consumed += used;
            append_skipping(&mut self.out, &mut self.skip, &self.block[..produced]);
        }
        self.pending.drain(..consumed);
        Ok(())
    }

    /// Flushes the resampler and returns the converted samples.
    fn finish(mut self) -> Result<Vec<f32>> {
        let Some(rate) = self.rate else {
            return Ok(Vec::new());
        };
        let Some(mut resampler) = self.resampler.take() else {
            return Ok(self.out);
        };
        // The converted length is the input length scaled by the ratio of the sampling rates.
        let expected = (self.frames_in * u64::from(TARGET_RATE)).div_ceil(u64::from(rate)) as usize;
        let mut remaining = self.pending.len();
        // The last chunk is the leftover input, followed by silence that flushes the delay.
        let mut guard = 0;
        while self.out.len() < expected {
            guard += 1;
            if guard > expected / 16 + 64 {
                bail!("the resampler did not produce the expected number of samples");
            }
            let need = resampler.input_frames_next();
            let mut chunk = vec![0.0f32; need];
            let take = remaining.min(need);
            chunk[..take].copy_from_slice(&self.pending[..take]);
            self.pending.drain(..take);
            remaining -= take;
            let input = InterleavedSlice::new(&chunk, 1, need)
                .context("failed to wrap the resampler input")?;
            let capacity = self.block.len();
            let mut output = InterleavedSlice::new_mut(&mut self.block, 1, capacity)
                .context("failed to wrap the resampler output")?;
            let indexing = rubato::Indexing {
                input_offset: 0,
                output_offset: 0,
                partial_len: Some(take),
                active_channels_mask: None,
            };
            let (_, produced) = resampler
                .process_into_buffer(&input, &mut output, Some(&indexing))
                .context("resampling failed")?;
            append_skipping(&mut self.out, &mut self.skip, &self.block[..produced]);
        }
        self.out.truncate(expected);
        Ok(self.out)
    }
}

/// Creates a resampler from `rate` to 16 kHz with one FFT block per call.
///
/// The block sizes on both sides are even. `rubato` reports the delay of the `Fft` resampler as
/// half the block size rounded down, which is half a frame short when a block size is odd, and
/// the output would be shifted by that fraction of a frame.
fn new_resampler(rate: u32) -> Result<Fft<f32>> {
    let (rate_in, rate_out) = (rate as usize, TARGET_RATE as usize);
    let min_in = rate_in / gcd(rate_in, rate_out);
    // The block holds an even multiple of the smallest block (in / gcd, out / gcd).
    let pairs = RESAMPLER_BLOCK.div_ceil(2 * min_in).max(1);
    let block = 2 * pairs * min_in;
    Fft::<f32>::new_custom(
        rate_in,
        rate_out,
        block,
        1,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Input,
    )
    .context("failed to create the resampler")
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Appends `block` to `out` after dropping the first `skip` frames (the resampler delay).
fn append_skipping(out: &mut Vec<f32>, skip: &mut usize, block: &[f32]) {
    let drop = (*skip).min(block.len());
    *skip -= drop;
    out.extend_from_slice(&block[drop..]);
}
