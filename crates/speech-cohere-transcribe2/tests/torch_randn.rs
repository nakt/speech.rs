mod common;

use speech_cohere_transcribe2::torch_randn;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn matches_small_fixtures() {
    let path = common::fixtures_dir().join("frontend_reference.safetensors");
    for len in [16usize, 17, 31, 1000, 16001] {
        let (expected, shape) = common::read_f32_tensor(&path, &format!("randn.{len}"));
        assert_eq!(shape, vec![len]);
        let actual = torch_randn(len as u64, len).unwrap();
        let diff = max_abs_diff(&expected, &actual);
        println!("randn.{len}: max abs diff {diff:e}");
        assert!(diff <= 1e-5, "randn.{len}: max abs diff {diff:e}");
    }
}

#[test]
fn matches_official_dither_noise() {
    let Some(dir) = common::large_data_dir() else {
        eprintln!(
            "SKIPPED: large reference data not found (SPEECH_RS_DATA_DIR / ~/.cache/speech-rs)"
        );
        return;
    };
    let path = dir.join("ja_verbatim_short.safetensors");
    if !path.is_file() {
        eprintln!("SKIPPED: {} not found", path.display());
        return;
    }
    let (expected, _) = common::read_f32_tensor(&path, "chunk0.dither.noise");
    let actual = torch_randn(160320, 160320).unwrap();
    let diff = max_abs_diff(&expected, &actual);
    println!("COMPARED chunk0.dither.noise: max abs diff {diff:e}");
    assert!(diff <= 1e-5, "max abs diff {diff:e}");
}
