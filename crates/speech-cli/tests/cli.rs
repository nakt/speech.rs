use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use speech_cohere_transcribe2::testing::write_tiny_model;
use tempfile::TempDir;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cohere-transcribe2")
}

fn audio(name: &str) -> PathBuf {
    fixtures().join("audio").join(name)
}

fn speech() -> Command {
    Command::new(env!("CARGO_BIN_EXE_speech"))
}

/// Writes the tiny model and converts it to a GGUF file.
fn tiny_gguf(dir: &TempDir) -> PathBuf {
    let model_dir = dir.path().join("model");
    std::fs::create_dir(&model_dir).unwrap();
    write_tiny_model(&model_dir, &fixtures().join("tokenizer.json")).unwrap();
    let gguf = dir.path().join("tiny.gguf");
    let output = speech()
        .arg("convert")
        .arg(&model_dir)
        .arg("-o")
        .arg(&gguf)
        .output()
        .unwrap();
    assert!(output.status.success(), "convert failed: {output:?}");
    gguf
}

fn inputs() -> Vec<PathBuf> {
    [
        "en_clean_short.wav",
        "en_clean_short.mp3",
        "en_clean_short.m4a",
        "en_clean_short_22k_stereo.wav",
    ]
    .iter()
    .map(|name| audio(name))
    .collect()
}

fn transcribe(gguf: &Path, extra: &[&str], files: &[PathBuf]) -> Output {
    speech()
        .arg("transcribe")
        .arg("-m")
        .arg(gguf)
        .args(extra)
        .args(files)
        .output()
        .unwrap()
}

#[test]
fn transcribes_four_formats_as_json_lines() {
    let dir = TempDir::new().unwrap();
    let gguf = tiny_gguf(&dir);
    let files = inputs();
    let output = transcribe(&gguf, &["--format", "json"], &files);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "{stdout}");
    for (line, file) in lines.iter().zip(&files) {
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        let object = value.as_object().unwrap();
        assert_eq!(object.len(), 2);
        assert_eq!(object["path"], file.to_string_lossy().as_ref());
        assert!(object["text"].is_string());
    }
}

#[test]
fn text_format_prints_a_header_per_file() {
    let dir = TempDir::new().unwrap();
    let gguf = tiny_gguf(&dir);
    let files = inputs();
    let output = transcribe(&gguf, &["--format", "text"], &files);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let headers: Vec<&str> = stdout.lines().filter(|l| l.starts_with("==> ")).collect();
    let expected: Vec<String> = files
        .iter()
        .map(|f| format!("==> {} <==", f.display()))
        .collect();
    assert_eq!(headers, expected);
}

#[test]
fn single_input_text_has_no_header() {
    let dir = TempDir::new().unwrap();
    let gguf = tiny_gguf(&dir);
    let output = transcribe(&gguf, &[], &[audio("en_clean_short.wav")]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
    assert!(!stdout.starts_with("==>"));
}

#[test]
fn a_missing_file_fails_but_the_others_are_processed() {
    let dir = TempDir::new().unwrap();
    let gguf = tiny_gguf(&dir);
    let missing = dir.path().join("missing.wav");
    let files = vec![
        audio("en_clean_short.wav"),
        missing.clone(),
        audio("en_clean_short.mp3"),
    ];
    let output = transcribe(&gguf, &["--format", "json"], &files);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let values: Vec<serde_json::Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(values.len(), 3);
    assert!(values[0]["text"].is_string());
    assert_eq!(values[1].as_object().unwrap().len(), 2);
    assert_eq!(values[1]["path"], missing.to_string_lossy().as_ref());
    assert!(values[1]["error"].is_string());
    assert!(values[2]["text"].is_string());
    assert!(!String::from_utf8(output.stderr).unwrap().is_empty());
}

#[test]
fn an_unsupported_language_fails_before_loading_the_model() {
    let missing_model = Path::new("does-not-exist.gguf");
    let output = transcribe(
        missing_model,
        &["--language", "xx"],
        &[audio("en_clean_short.wav")],
    );
    assert_ne!(output.status.code(), Some(0));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("unsupported language"), "{stderr}");
}

#[test]
fn help_lists_the_formats() {
    let output = speech().args(["transcribe", "--help"]).output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("wav, mp3 and m4a"), "{stdout}");
    assert!(stdout.contains("16 kHz mono"), "{stdout}");
}
