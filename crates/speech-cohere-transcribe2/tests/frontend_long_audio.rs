//! Mel of the audios added for long-audio splitting against the official mel, using the large
//! reference data (the mel is not stored in the repository for these three audios).

mod common;

use speech_cohere_transcribe2::frontend::{MelConfig, log_mel_spectrogram};

const AUDIOS: [&str; 3] = ["es_clean_unsplit", "zh_verbatim_over35", "en_verbatim_long"];
const MAX_TOLERANCE: f32 = 1e-3;
const MEAN_TOLERANCE: f64 = 1e-5;

#[test]
fn mel_of_long_audios_matches_official() {
    let Some(data_dir) = common::large_data_dir() else {
        eprintln!(
            "SKIPPED: large reference data not found (SPEECH_RS_DATA_DIR / ~/.cache/speech-rs)"
        );
        return;
    };
    let dir = common::fixtures_dir();
    let config = MelConfig::default();
    let mut compared = 0;
    for name in AUDIOS {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let audio =
            speech_core::read_wav_16k_mono(dir.join(meta["audio_file"].as_str().unwrap())).unwrap();
        let tensors = data_dir.join(format!("{name}.safetensors"));
        assert!(tensors.is_file(), "{} not found", tensors.display());
        for (c, chunk) in meta["chunks"].as_array().unwrap().iter().enumerate() {
            let start = chunk["start_sample"].as_u64().unwrap() as usize;
            let end = chunk["end_sample"].as_u64().unwrap() as usize;
            let (expected, shape) = common::read_f32_tensor(&tensors, &format!("chunk{c}.mel"));
            assert_eq!(shape.len(), 2);
            assert_eq!(shape[0], chunk["mel_frames"].as_u64().unwrap() as usize);
            let out = log_mel_spectrogram(&audio[start..end], &config).unwrap();
            assert_eq!(out.mel.len(), expected.len(), "{name} chunk{c}: shape");
            let n = out.valid_frames * config.n_mels;
            assert!(out.mel[n..].iter().all(|&v| v == 0.0));
            let max = out
                .mel
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mean = out.mel[..n]
                .iter()
                .zip(&expected[..n])
                .map(|(a, b)| f64::from((a - b).abs()))
                .sum::<f64>()
                / n as f64;
            println!("{name} chunk{c}: max {max:e} mean {mean:e}");
            assert!(
                max <= MAX_TOLERANCE,
                "{name} chunk{c}: max abs diff {max:e}"
            );
            assert!(
                mean <= MEAN_TOLERANCE,
                "{name} chunk{c}: mean abs diff {mean:e}"
            );
            compared += 1;
        }
    }
    println!("COMPARED {compared} chunks");
    assert!(compared > 0);
}
