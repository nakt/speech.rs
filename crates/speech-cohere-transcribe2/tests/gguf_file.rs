//! Reads the converted Nano GGUF back through `GgufModel::open`.

mod common;

use speech_cohere_transcribe2::GgufModel;
use speech_cohere_transcribe2::gguf::KEY_PRECISION;

#[test]
fn reads_converted_nano_gguf() {
    let Some(path) = common::gguf_path() else {
        eprintln!("skipping: the converted GGUF is not available");
        return;
    };
    let model = GgufModel::open(&path).unwrap();
    assert_eq!(model.tensor_count(), 915);
    let dims = |name: &str| model.tensor(name).unwrap().dims().to_vec();
    assert_eq!(dims("encoder.pre_encode.out.weight"), [768, 4096]);
    assert_eq!(
        dims("encoder.layers.23.conv.depthwise_conv.weight"),
        [768, 1, 9]
    );
    assert_eq!(
        dims("transf_decoder._decoder.encoder_bridge.weight"),
        [1024, 768]
    );
    assert_eq!(model.string(KEY_PRECISION).unwrap(), "f32");
}
