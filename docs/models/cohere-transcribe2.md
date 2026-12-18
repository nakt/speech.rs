# Cohere Transcribe 2 Nano: model specification

This note describes the structure and the preprocessing of `CohereLabs/cohere-transcribe-2.0-nano` at a level of detail sufficient to re-implement inference in Rust.
It is the input for the reference-data tooling, the GGUF converter, and the later implementation milestones.
Everything below was read from the files of the model repository and from the transformers implementation, not from the model card.

## Sources and revisions

| Item | Value |
| --- | --- |
| Model repository | `CohereLabs/cohere-transcribe-2.0-nano` (not gated, Apache-2.0) |
| Model revision | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` |
| transformers repository | `huggingface/transformers`, branch `main` |
| transformers commit | `c354f11433419623ffe961c10ff62c0293430883` (committed 2026-12-09T23:09:15Z) |
| `model_type` | `cohere_asr_v2` |
| Model class | `CohereAsrV2ForConditionalGeneration` |
| Processor class | `CohereAsrV2Processor`, with the feature extractor `CohereAsrFeatureExtractor` |

The transformers files read, all at the commit above:

- `src/transformers/models/cohere_asr_v2/configuration_cohere_asr_v2.py`
- `src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py`
- `src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py`
- `src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py` (the feature extractor of `cohere_asr_v2` is registered in `models/auto/feature_extraction_auto.py` as `CohereAsrFeatureExtractor` and lives in the `cohere_asr` package)
- `src/transformers/conversion_mapping.py` (entry `cohere_asr_v2`: the renaming from checkpoint tensor names to transformers names)
- `src/transformers/audio_utils.py` (`mel_filter_bank`, `hertz_to_mel`, `mel_to_hertz`)

The reference implementation is run on CPU in float32.
The checkpoint stores weights in bfloat16, and every computation described here is done after converting them to float32.

Cross-checks used while writing this note:

- nyosegawa/speech.cpp `docs/models/cohere-transcribe.md` and `src/families/cohere-transcribe/frontend.cpp` agree with the long-audio splitting and the dither procedure described below.

## Files of the model repository

All files listed in the repository at the revision above.
"Used" means the file is needed to run transcription.

| File | Used | Purpose |
| --- | --- | --- |
| `model.safetensors` | yes | Weights, 939 tensors, bfloat16 except 24 int64 scalars (see [Tensor inventory](#tensor-inventory)) |
| `config.json` | yes | Encoder and decoder hyperparameters |
| `processor_config.json` | yes | Feature extractor settings, the prompt template, word-alignment settings |
| `generation_config.json` | yes | Special token ids and `max_length` of decoding |
| `tokenizer.json` | yes | BPE tokenizer: vocabulary, merges, normalizer, decoder, 255 added (special) tokens |
| `chat_template.jinja` | no | Builds the decoder prompt string; the prompt is simple enough to build directly (see [Decoder prompt](#decoder-prompt)) |
| `tokenizer_config.json`, `special_tokens_map.json` | no | Names of bos, eos, pad and unk; the same ids are in `config.json` and `generation_config.json` |
| `fp8_scales.safetensors` | no | Per-layer float32 scales for an FP8 GPU runtime (metadata format `fast-gpu-asr.cohere-fp8-scales.v2`); not part of the official transformers path |
| `alignment_tokenizer/` (`tokenizer.json`, `tokenizer_config.json`) | no | Vocabulary of the word-timestamp CTC head, used only by `align_word_timestamps` |
| `README.md`, `assets/*.png` | no | Model card and images |
| `tests/audio/*.wav`, `tests/samples.json` | no | FLEURS sample clips and their expected texts, two clips per language; candidates for test audio |
| `.gitattributes` | no | Git LFS settings |

## Configuration

Values from `config.json`.
Keys that are not in `config.json` and are taken from the defaults of the transformers configuration classes are marked "default".

### Encoder hyperparameters

| Parameter | Value |
| --- | --- |
| `hidden_size` | 768 |
| `num_hidden_layers` | 24 |
| `num_attention_heads` | 8 (`head_dim` = 768 / 8 = 96; `num_key_value_heads` is forced equal to the head count, so there is no GQA) |
| `intermediate_size` | 2304 |
| `hidden_act` | `silu` |
| `rms_norm_eps` | 2.44140625e-10 (that is 2^-32) |
| `rope_parameters` | `rope_type` `default`, `rope_theta` 10000.0 |
| `attention_bias` | false (q, k, v projections have no bias) |
| `mlp_bias` | true (feed-forward projections have a bias) |
| `convolution_bias` | true |
| `conv_kernel_size` | 9 (depthwise convolution in the conformer convolution module) |
| `subsampling_factor` | 8 |
| `subsampling_conv_channels` | 256 |
| `subsampling_conv_kernel_size` | 3 |
| `subsampling_conv_stride` | 2 |
| `num_mel_bins` | 128 |
| `subsampler_hidden_act` | `silu` (default; `config.json` carries the key `subsampling_act` with the same value, which is not a field of the configuration class) |
| `max_position_embeddings` | 5000 (default; only sizes a cache, the rotary embedding is computed from positions on the fly) |

### Decoder hyperparameters

| Parameter | Value |
| --- | --- |
| `vocab_size` | 16384 |
| `hidden_size` | 1024 |
| `num_hidden_layers` | 4 |
| `num_attention_heads` | 8 |
| `num_key_value_heads` | 4 (grouped-query attention, 2 query heads per key-value head) |
| `head_dim` | 128 (so the attention width is 8 x 128 = 1024 for queries and 4 x 128 = 512 for keys and values in self-attention) |
| `intermediate_size` | 3072 |
| `hidden_act` | `silu` |
| `rms_norm_eps` | 2.44140625e-10 |
| `rope_parameters` | `rope_type` `default`, `rope_theta` 10000.0 (`partial_rotary_factor` is 1.0, so all 128 dimensions are rotated) |
| `attention_bias`, `mlp_bias` | false, false |
| `max_position_embeddings` | 4096 |
| `encoder_hidden_size` | 768 |

### Top level

| Parameter | Value |
| --- | --- |
| `dtype` | bfloat16 |
| `vocab_size` | 16384 |
| `tie_word_embeddings` | true (the output projection reuses the token embedding matrix) |
| `pad_token_id` | 2 (`<pad>`) |
| `bos_token_id` | 4 (`<\|startoftranscript\|>`) |
| `eos_token_id` | 3 (`<\|endoftext\|>`) |
| `decoder_start_token_id` | 13764 (the token `▁`) |
| `alignment_head_config` | word-timestamp and word-boundary heads, not needed for transcription (see [Alignment heads](#alignment-heads)) |

### Keys in `config.json` that the implementation does not read

`qk_norm`, `feed_forward_residual_scale`, `attention_output_bias` and `subsampling_act` appear in the encoder section of `config.json` but are not fields of `CohereAsrV2EncoderConfig`.
The implementation hard-codes the corresponding behavior with the same values: QK normalization is always applied, the attention output projection always has a bias, the feed-forward residual scale is the literal `0.5`, and the subsampling activation defaults to `silu`.
A re-implementation can hard-code the same.

## Audio front end

The front end is `CohereAsrFeatureExtractor.__call__`.
Settings come from the `feature_extractor` section of `processor_config.json`.

| Parameter | Value |
| --- | --- |
| `sampling_rate` | 16000 (other rates raise an error; no resampling is done by the feature extractor) |
| `feature_size` (mel bins) | 128 |
| `n_fft` | 512 |
| `win_length` | 400 (25 ms) |
| `hop_length` | 160 (10 ms) |
| `preemphasis` | 0.97 |
| `dither` | 1e-05 |
| `padding_value`, `padding_side` | 0.0, `right` |
| `max_audio_clip_s` | 35 |
| `overlap_chunk_second` | 5 |

`min_energy_window_samples` (1600) is not in `processor_config.json`; it is the class default.

### Procedure

Input is mono float32 audio at 16 kHz with samples in [-1, 1].
The steps, for one chunk of `L` samples (long audio is first split into chunks, see [Long audio](#long-audio)):

1. Dither: add `dither * noise[i]` to sample `i` for `i` in `0 .. L`, in float32, with the noise defined in [Dither](#dither).
2. Pre-emphasis: `y[0] = x[0]` and `y[t] = x[t] - 0.97 * x[t-1]` for `t >= 1`.
   The dithered samples are the input `x`.
   In a padded batch the padding region is set to 0 afterwards; for a single chunk there is no padding.
3. STFT: `torch.stft` with `n_fft = 512`, `hop_length = 160`, `win_length = 400`, `center = True`, `pad_mode = "constant"` (zero padding of `n_fft / 2 = 256` samples on both sides), `return_complex = True`.
   - The window is `torch.hann_window(400, periodic=False)`, the symmetric Hann window `w[n] = 0.5 - 0.5 * cos(2 * pi * n / 399)` for `n` in `0 .. 399`.
   - The window is zero-padded on both sides to 512 samples, 56 zeros each (centered), as `torch.stft` does for `win_length < n_fft`.
   - Frame `t` covers input samples `t * 160 - 256 .. t * 160 + 256`.
   - The result has `L // 160 + 1` frames and 257 frequency bins.
4. Power spectrum: `|X|^2`.
   The implementation computes `sqrt(re^2 + im^2)^2`, which equals `re^2 + im^2` up to rounding.
5. Mel filter bank: `mel = F @ power`, where `F` has shape (128, 257), see [Mel filter bank](#mel-filter-bank).
6. Log: `log(mel + 2^-24)` (natural logarithm; `2^-24` is `LOG_ZERO_GUARD_VALUE`).
7. Layout: transpose to (frames, 128).
8. Valid length: `T = L // 160` frames are valid.
   The extra last frame (index `T`) produced by `center = True` is excluded: the attention mask is `frame_index < T`.
9. Normalization: for each of the 128 mel bins independently, over the `T` valid frames only,
   - `mean = sum(x[0..T]) / T`,
   - `var = sum((x[0..T] - mean)^2) / (T - 1)` (unbiased, divisor `T - 1`),
   - `x = (x - mean) / (sqrt(var) + 1e-5)`,
   - then frames at or beyond `T` are multiplied by 0.
   The constant is `EPSILON = 1e-5` and it is added to the standard deviation, not to the variance.

The output `input_features` has shape (`T + 1`, 128) per chunk, with the last row set to zero, and `attention_mask` has `T` ones followed by one zero.
A batch is right-padded to the longest chunk; this note describes one chunk at a time.

### Mel filter bank

Built by `transformers.audio_utils.mel_filter_bank(num_frequency_bins=257, num_mel_filters=128, min_frequency=0.0, max_frequency=8000.0, sampling_rate=16000, norm="slaney", mel_scale="slaney", dtype=float32)`.

- Slaney mel scale: for `f < 1000` Hz, `mel = 3 f / 200`; for `f >= 1000`, `mel = 15 + ln(f / 1000) * 27 / ln(6.4)`.
  The inverse is `f = 200 mel / 3` below 15 mel and `f = 1000 * exp((mel - 15) * ln(6.4) / 27)` above.
- 130 points are spaced linearly in mel between `mel(0)` and `mel(8000)` (`np.linspace(mel_min, mel_max, 130)`) and converted back to Hz: `f_0 .. f_129`.
- FFT bin frequencies are `k * 31.25` Hz for `k` in `0 .. 256` (`np.linspace(0, 8000, 257)`).
- The triangles are built in the Hz domain.
  For filter `m` in `0 .. 127` and bin frequency `g`: `down = (g - f_m) / (f_{m+1} - f_m)`, `up = (f_{m+2} - g) / (f_{m+2} - f_{m+1})`, `weight = max(0, min(down, up))`.
- Slaney area normalization: filter `m` is multiplied by `2 / (f_{m+2} - f_m)`.
- The triangles are computed in float64 and cast to float32 before the normalization (documented behavior of `mel_filter_bank`, bit-exact with `librosa.filters.mel(norm="slaney")`).
  The matrix is stored transposed, as (128, 257), and applied as `F @ power`.

`model.safetensors` also contains `preprocessor.featurizer.fb` (shape 1 x 128 x 257) and `preprocessor.featurizer.window` (shape 400), both bfloat16.
transformers ignores them (`_keys_to_ignore_on_load_unexpected = [r"preprocessor\.featurizer\..*"]`) and computes the filter bank and the window as described above in float32.
The reference data follows the computed values, not these stored tensors.

### Dither

- Amplitude: `1e-05` (`dither` in `processor_config.json`), multiplied with standard-normal noise and added to samples in [-1, 1].
- Enabled at inference: yes.
  `_apply_dither` runs unconditionally in `__call__` whenever `dither > 0`; there is no training flag.
  Setting `dither` to 0.0 would disable it.
- Seeded and deterministic: yes.
  For every chunk, a fresh `torch.Generator` on the device of the waveform (CPU) is created and `manual_seed(valid_samples)` is called, where `valid_samples` is the number of samples of the chunk (`L`).
  Then `torch.randn(L, dtype=float32, generator=generator)` supplies the noise.
  The noise therefore depends only on the chunk length, and is the same for any batch composition.
- Random number generator: the PyTorch CPU generator, which is a Mersenne Twister (`mt19937`) seeded with the low 32 bits of the seed.
  The procedure to reproduce `torch.randn` for a float32 tensor of 16 or more elements, as implemented by speech.cpp (`torch_randn`) and reported by it to match the official features:
  1. Draw `L` uniform floats: `u = (mt19937() & (2^24 - 1)) * 2^-24`.
  2. For each consecutive block of 16 values `d[0..16]`: for `j` in `0 .. 8`, `u1 = 1 - d[j]`, `u2 = d[j+8]`, `radius = sqrt(-2 * ln(u1))`, `theta = 2 * pi * u2`, `d[j] = radius * cos(theta)`, `d[j+8] = radius * sin(theta)` (all float32).
  3. If `L` is not a multiple of 16, the last 16 values (positions `L-16 .. L`) are overwritten with 16 fresh uniform draws that go through the same step 2.
  A chunk with fewer than 16 samples follows a different code path in PyTorch; such chunks are not produced by real audio.
  The reference-data tooling ran this check (see `fixtures/cohere-transcribe2/README.md` and `fixtures/cohere-transcribe2/dither_check.json`):
  - `torch.randn(L)` from a `torch.Generator` seeded with `manual_seed(L)` is bit-exactly equal to the noise of the official feature extractor.
  - A re-implementation of the procedure above (mt19937 plus Box-Muller) differs from the official noise by at most about 2e-6, and about 64 % of the values are bit-exactly equal; the difference comes from the `log`, `cos` and `sin` implementations.
  The reference-data tooling stores both the seed and the noise itself so that a Rust implementation can be checked against it.

## Encoder

Name in code: `CohereAsrV2Encoder`.
The structure is a Conformer with macaron feed-forward modules, pre-RMSNorm, rotary position embeddings and per-head QK normalization.
Checkpoint tensor prefix: `encoder.`.

Data flow:

```text
input_features (frames, 128)
  -> subsampling (8x in time)         encoder.pre_encode.*
  -> 24 x conformer block             encoder.layers.{i}.*
  -> RMSNorm                          encoder.final_norm
  -> encoder output (T', 768)
```

### Subsampling

`CohereAsrV2EncoderSubsamplingConv2D`.
The input is treated as a one-channel image of height = time (frames) and width = 128 mel bins, shape (1, frames, 128).

| Index | Layer | Checkpoint tensors |
| --- | --- | --- |
| 0 | Conv2d(1 -> 256), kernel 3x3, stride 2, padding 1 | `encoder.pre_encode.conv.0.{weight,bias}` |
| 1 | SiLU | none |
| 2 | Conv2d depthwise (256 channels, `groups = 256`), kernel 3x3, stride 2, padding 1 | `encoder.pre_encode.conv.2.*` |
| 3 | Conv2d pointwise 256 -> 256, kernel 1x1 | `encoder.pre_encode.conv.3.*` |
| 4 | SiLU | none |
| 5 | Conv2d depthwise, as index 2 | `encoder.pre_encode.conv.5.*` |
| 6 | Conv2d pointwise, as index 3 | `encoder.pre_encode.conv.6.*` |
| 7 | SiLU | none |

- The number of strided convolutions is `log2(subsampling_factor) = 3`.
- Both axes are halved three times: time `L -> floor((L - 1) / 2) + 1` per stage, mel `128 -> 64 -> 32 -> 16`.
- After the last SiLU the tensor (256, T', 16) is rearranged to (T', 256 * 16 = 4096) with the channel as the slower index (flatten order `c * 16 + f`), then a Linear 4096 -> 768 with bias (`encoder.pre_encode.out.{weight,bias}`, weight shape (768, 4096)).
- Valid-frame masking: the input frames are multiplied by the attention mask before the first convolution, and after every Conv2d the output frames at or beyond the current valid length are multiplied by 0.
  The valid length after each strided convolution is `(len - 1) // 2 + 1`; pointwise convolutions keep it.
  Consequence for a single chunk: the zeroed last STFT frame produces one extra output frame at the end whenever it changes the rounded length, and that frame is masked out afterwards (see below).
  Computing the subsampling over the `T` valid frames only, with zero padding at the edges, gives the same values on the valid frames.
- Computing it in time chunks (64 encoder frames with 16 input frames of overlap on each side, start positions at multiples of 8) gives the same values: with three convolutions of kernel 3, stride 2 and padding 1, the zero padding at a cut edge affects only the outermost 1 output frame, which lies inside the 2 frames that are discarded with the overlap.
  Every output is the sum of the same terms in the same order, and the last linear layer is applied once to the joined result, so the matrix product has the same size as without chunks.
- Encoder valid length: three applications of `n -> (n - 1) // 2 + 1` to `T`, which is `ceil(T / 8)`.
  The tensor itself has the length obtained from `T + 1` frames and can be one frame longer; frames beyond the valid length are masked in attention (below) and zeroed in the convolution module.

### Rotary position embedding

- `rope_theta = 10000`, `dim = head_dim = 96`, `inv_freq[k] = 1 / theta^(2k / 96)` for `k` in `0 .. 48`.
- Positions are `0 .. T'-1` for the encoder sequence of each chunk (no offset).
- `freqs = position * inv_freq`, `emb = concat(freqs, freqs)`, `cos = cos(emb)`, `sin = sin(emb)` (computed in float32).
- Rotation is the "rotate half" form: `x' = x * cos + rotate_half(x) * sin`, where `rotate_half(x) = concat(-x[48..96], x[0..48])`.
- Applied to queries and keys, after QK normalization.

### Conformer block

`CohereAsrV2EncoderBlock`, 24 blocks, `hidden_size = 768`.
All RMSNorms are `x * rsqrt(mean(x^2) + eps) * weight`, with the mean over the last dimension, computed in float32, `eps = 2.44140625e-10`.

```text
x = x + 0.5 * FFN1( norm_feed_forward1(x) )
x = x + SelfAttention( norm_self_att(x) )
x = x + ConvModule( norm_conv(x) )
x = x + 0.5 * FFN2( norm_feed_forward2(x) )
```

There is no norm after the last residual of a block.
The block outputs go to the next block, and after block 23 a final RMSNorm (`encoder.final_norm`) is applied.

Feed-forward module (`feed_forward1`, `feed_forward2`): SwiGLU with bias.

```text
FFN(x) = down_proj( silu(gate_proj(x)) * up_proj(x) )
```

with `gate_proj`, `up_proj`: 768 -> 2304 and `down_proj`: 2304 -> 768, all with bias.

Self-attention (`self_attn`): bidirectional multi-head attention, 8 heads of 96.

1. `q = linear_q(x)`, `k = linear_k(x)`, `v = linear_v(x)`, each 768 -> 768 without bias; reshape to (heads = 8, T', 96).
2. `q = RMSNorm_q(q)`, `k = RMSNorm_k(k)`, applied per head over the 96 dimensions with weights `q_norm.weight`, `k_norm.weight` of shape (96); `v` is not normalized.
3. Rotary embedding on `q` and `k`.
4. `scores = q k^T / sqrt(96)`, keys at invalid (padded or beyond-valid-length) positions masked out, softmax in float32, `out = softmax(scores) v`.
5. Heads concatenated and `linear_out`: 768 -> 768 with bias.

Convolution module (`conv`), input and output shape (T', 768):

1. Transpose to (768, T').
2. `pointwise_conv1`: Conv1d 768 -> 1536, kernel 1, with bias.
3. GLU over the channel dimension: `out = a * sigmoid(b)`, where `a` is the first 768 channels and `b` the last 768.
4. Frames beyond the valid length are set to 0.
5. `depthwise_conv`: Conv1d 768 -> 768, kernel 9, stride 1, padding 4, `groups = 768`, with bias.
6. `batch_norm`: BatchNorm1d(768) in inference mode, using `running_mean`, `running_var`, `weight`, `bias` and the PyTorch default `eps = 1e-5`: `(x - running_mean) / sqrt(running_var + 1e-5) * weight + bias`.
7. SiLU (`hidden_act`).
8. `pointwise_conv2`: Conv1d 768 -> 768, kernel 1, with bias.
9. Transpose back to (T', 768).

The residual of the convolution module is added with scale 1 (no 0.5).

## Decoder

Name in code: `CohereAsrV2Decoder`, plus `CohereAsrV2MultiModalProjector`.
Checkpoint tensor prefix: `transf_decoder._decoder.`.
It is an autoregressive Transformer decoder with pre-RMSNorm, rotary positions, grouped-query self-attention, cross-attention over the encoder, and a SwiGLU feed-forward.

Data flow:

```text
token ids -> embedding (16384 x 1024)
encoder output (T', 768) -> encoder_bridge Linear 768 -> 1024, no bias  (encoder_states)
4 x decoder layer
final RMSNorm (transf_decoder._decoder.final_norm)
logits = hidden @ embedding^T                (tied output projection, no bias)
```

- The embedding is a plain lookup without scaling.
  There is no separate output projection tensor in the checkpoint; the logits use the transpose of `transf_decoder._decoder.embedding.token_embedding.weight`.
- `encoder_states` is computed once per audio chunk and used by the cross-attention of every layer and step.

Decoder layer (`CohereAsrV2DecoderLayer`), with the checkpoint names in parentheses:

```text
x = x + SelfAttention( RMSNorm_1(x) )                     (self_norm, self_attention)
x = x + CrossAttention( RMSNorm_2(x), encoder_states )    (cross_norm, cross_attention)
x = x + FFN( RMSNorm_3(x) )                               (ffn_norm, ffn)
```

Self-attention (`self_attention`): causal, grouped-query.

1. `q_proj`: 1024 -> 1024 (8 heads of 128); `k_proj`, `v_proj`: 1024 -> 512 (4 key-value heads of 128); `o_proj`: 1024 -> 1024.
   None has a bias.
2. Per-head RMSNorm of `q` and `k` over the 128 dimensions (`q_norm.weight`, `k_norm.weight`, shape (128)); `v` is not normalized.
3. Rotary embedding on `q` and `k`: `theta = 10000`, `dim = 128`, rotate-half form, as in the encoder, with `position = (number of tokens already in the cache) + index within the current input`.
4. Key and value heads are repeated 2 times each (`repeat_interleave` order: query head `h` uses key-value head `h // 2`).
5. `scores = q k^T / sqrt(128)`, causal mask, softmax in float32.

Cross-attention (`cross_attention`): full attention over the encoder frames, no rotary embedding.

1. `q_proj`, `k_proj`, `v_proj`, `o_proj`: all 1024 -> 1024 without bias, 8 heads of 128 (no grouping).
   `k_proj` and `v_proj` read `encoder_states` (width 1024 after the bridge).
2. Per-head RMSNorm on `q` and `k` (`q_norm`, `k_norm`, shape (128)); `v` is not normalized.
3. `scores = q k^T / sqrt(128)`, keys at invalid encoder frames masked out, softmax in float32.
4. Keys and values are computed once and reused for all decoding steps.

Feed-forward (`ffn`): `down_proj( silu(gate_proj(x)) * up_proj(x) )`, with `gate_proj`, `up_proj`: 1024 -> 3072, `down_proj`: 3072 -> 1024, no bias.

## Decoder prompt

The decoder is run on a prompt and then generates the transcript tokens.

### Prompt tokens

The prompt is six tokens, in this order:

| Position | Token | Id | Meaning |
| --- | --- | --- | --- |
| 0 | `▁` | 13764 | Decoder start token (`decoder_start_token_id`), added by the processor |
| 1 | `<\|startofcontext\|>` | 7 | Fixed |
| 2 | `<\|startoftranscript\|>` | 4 | Fixed (also `bos_token_id`) |
| 3 | `<\|pnc\|>` | 5 | Fixed; punctuation and capitalization on; there is no switch for it in the API |
| 4 | `<\|verbatim\|>` or `<\|clean\|>` | 221 or 222 | Transcript mode |
| 5 | language token or `<\|unklang\|>` | see below | Language |

- Transcript mode: `<|verbatim|>` keeps fillers and repetitions, `<|clean|>` removes them.
  The processor default is `verbatim` (`prompt_slots.transcript_mode.default` in `processor_config.json`).
- Language: one of the 14 supported languages, or `<|unklang|>` (id 21) when the language is not given and the model detects it.
  The chat template accepts exactly these 14 and raises an error for others.

| Language | Token | Id | Language | Token | Id |
| --- | --- | --- | --- | --- | --- |
| ar | `<\|ar\|>` | 28 | it | `<\|it\|>` | 97 |
| de | `<\|de\|>` | 76 | ja | `<\|ja\|>` | 98 |
| el | `<\|el\|>` | 77 | ko | `<\|ko\|>` | 110 |
| en | `<\|en\|>` | 62 | nl | `<\|nl\|>` | 60 |
| es | `<\|es\|>` | 169 | pl | `<\|pl\|>` | 148 |
| fr | `<\|fr\|>` | 69 | pt | `<\|pt\|>` | 149 |
| vi | `<\|vi\|>` | 194 | zh | `<\|zh\|>` | 50 |

How the prompt is built in transformers:

- `chat_template.jinja` renders the string `<|startofcontext|><|startoftranscript|><|pnc|>` followed by `<|{transcript_mode}|>` and `<|{language}|>` (or `<|unklang|>`).
- The processor tokenizes it with `add_special_tokens = False`; each special token maps to a single id.
- The processor then prepends the id of `▁` (13764), which no text tokenizes to by itself, to form `decoder_input_ids`.
- `processor_config.json` lists the same template under `prompt_template`: `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"]`.

The whole prompt is processed in one forward pass (positions 0 to 5), and each following step feeds the previous token with the position equal to the number of tokens already processed.

### Generation

- Decoding is greedy (the default of `generate`: no sampling, one beam); `generation_config.json` contains no sampling parameters, no suppressed tokens and no forced tokens.
- End condition: the token `<|endoftext|>` (id 3, `eos_token_id`) is generated.
- Maximum length: `max_length = 512` from `generation_config.json`.
  In `generate`, `max_length` counts the whole decoder sequence including the six prompt tokens, so at most 506 tokens are generated.
  speech.cpp reports the same limit (506 tokens per chunk).
  `max_new_tokens` is not set anywhere, so this limit comes from the configuration file, not from the code of the model.
- The returned sequence contains the prompt; the text is obtained by decoding with special tokens skipped (`skip_special_tokens=True`) and stripping surrounding whitespace.

### Tokenizer

`tokenizer.json` is a byte-fallback BPE tokenizer.

- Model: BPE with 16384 vocabulary entries and 23069 merges, `byte_fallback = true`, `fuse_unk = true`, `unk_token = <unk>`.
- Normalizer: a sequence of a `Precompiled` character map (SentencePiece-style), `Prepend("▁")` and `Replace(" ", "▁")`.
- No pre-tokenizer.
- Decoder: `Replace("▁", " ")`, `ByteFallback`, `Fuse`, `Strip(" ", 1 at the start)`.
- Added tokens: 255 special tokens with ids 0 to 254, among them `<unk>` (0), `<|nospeech|>` (1), `<pad>` (2), `<|endoftext|>` (3), `<|startoftranscript|>` (4), `<|pnc|>` (5), `<|startofcontext|>` (7), `<|unklang|>` (21), `<|verbatim|>` (221), `<|clean|>` (222) and the language tokens.
  The byte tokens `<0x00>` to `<0xFF>` have ids 255 to 510.
- `▁` is id 13764.

The Rust implementation does only the decoding (token ids to text) by itself and does not use the `tokenizers` crate, which would pull in C dependencies (onig) by default.
Encoding (text to ids) is not implemented, because the decoder prompt is built only by looking up the ids of special tokens.

- Decoding steps: drop special tokens, map each id to its string, replace `▁` with a space, join `<0xNN>` byte tokens, concatenate everything, and remove one leading space.
- ByteFallback: after special tokens are dropped, a run of consecutive `<0xNN>` tokens is handled as one group.
  If the whole group is valid UTF-8, it becomes that string.
  If any part is invalid, every byte of the group becomes its own U+FFFD (for example `E3 81 82 FF` gives four U+FFFD), as in the official tokenizer.

## Long audio

The splitting is implemented in `CohereAsrFeatureExtractor`, not in the model.

Where each value is decided:

| Value | Number | Decided by |
| --- | --- | --- |
| `max_audio_clip_s` | 35 s (560000 samples) | `feature_extractor.max_audio_clip_s` in `processor_config.json` (the class default is also 35.0) |
| `overlap_chunk_second` | 5 s (80000 samples) | `feature_extractor.overlap_chunk_second` in `processor_config.json` (the class default is also 5.0) |
| Length above which splitting starts | 30 s | Implementation code: `fast_path_threshold_s = max(0, max_audio_clip_s - overlap_chunk_second)` in `CohereAsrFeatureExtractor.__call__`; not a configuration key |
| Energy window | 1600 samples (0.1 s) | Implementation code: `min_energy_window_samples`, a constructor default not present in `processor_config.json` |

Procedure for one audio of `N` samples, with `chunk_size = round(35 * 16000) = 560000` and `context = round(5 * 16000) = 80000`:

1. If `N / 16000 <= 30`, the audio is one chunk, unsplit.
2. Otherwise it is split by `_split_audio_chunks_energy`:
   1. If `N <= chunk_size`, the result is a single chunk (the whole audio; a 30 to 35 s audio is not cut).
   2. Otherwise, with `idx = 0`, repeat:
      1. If `idx + chunk_size >= N`: emit `(idx, N)` and stop.
      2. `search_start = max(idx, idx + chunk_size - context)` and `search_end = min(idx + chunk_size, N)`.
      3. If `search_end <= search_start`, `split = idx + chunk_size`; otherwise `split` is the result of the energy search below.
      4. `split = max(idx + 1, min(split, N))`.
      5. Emit `(idx, split)` and set `idx = split`.
3. The chunks do not overlap.
   Each is decoded independently, with the same prompt.

Energy search (`_find_split_point_energy(waveform, start, end)`), on the waveform before dither and pre-emphasis:

- If `end - start <= 1600`, return `(start + end) // 2`.
- Otherwise, for `i` in `range(0, (end - start) - 1600, 1600)` (the range excludes its upper bound, so the last 1600-sample window at the very end is never tested): `energy = sqrt(mean(x[start + i .. start + i + 1600]^2))` in float32.
- Return `start + i` of the first window with the smallest energy (strict `<` comparison, so ties keep the earlier one).
  The returned point is the start of the quietest window.

The dither of each chunk is seeded with that chunk's own length, as described in [Dither](#dither).

Details that matter for matching the official splitting exactly:

- Python's `round` rounds half to even, so `chunk_size` and `context` are computed with round-half-to-even, not round-half-up.
- The check in step 1 is a floating-point comparison of `N / sr` with the threshold (`N / 16000 <= 30`), not an integer comparison of `N` with `30 * 16000`.
  The Rust implementation uses the same `f64` division and comparison.
- The Rust implementation is in `crates/speech-core/src/long_audio.rs`.
  Its split points match the official ones for the six reference audios and for the synthetic waveform cases in `fixtures/cohere-transcribe2/split_cases.json`, where the cases also cover a search range shorter than the window, ties between windows and rounding.
- The three audios added for long-audio coverage (`es_clean_unsplit`, `zh_verbatim_over35`, `en_verbatim_long`) have a final text from the per-chunk path (`text`) equal to the text from the batch path (`batch_path_text`).

Text joining (`CohereAsrV2Processor.decode` with `audio_chunk_index`, and `_reassemble_chunk_texts`):

1. Each chunk is decoded to text and stripped.
2. Empty or whitespace-only chunk texts are dropped.
3. The first text is right-stripped, the others are stripped on both sides.
4. They are joined with an empty string when the language of the prompt is `ja` or `zh`, and with one space otherwise.
5. When the language is not given (`<|unklang|>`), the join is empty if more than half of the letters of the unspaced joined text are Chinese characters or kana, and a space otherwise.
   A letter is a character whose Unicode category starts with `L`.
   The character ranges counted as Chinese or kana are 0x4E00-0x9FFF, 0x3400-0x4DBF, 0x20000-0x2A6DF, 0x2A700-0x2B73F, 0x2B740-0x2B81F, 0x2B820-0x2CEAF, 0xF900-0xFAFF, 0x2F800-0x2FA1F, 0x3040-0x30FF, 0x31F0-0x31FF and 0xFF66-0xFF9F.

Details that matter for matching the official joining exactly:

- The characters removed by stripping are those of Python's `str.strip()`: Rust's `char::is_whitespace` set plus U+001C to U+001F.
  Rust's `str::trim` does not remove U+001C to U+001F, so it is not used.
- "Letter" follows the Unicode 15.0 general category of the official Python environment (`unicodedata`), not Rust's `char::is_alphabetic`, which uses the Alphabetic property and counts, for example, Arabic vowel signs (U+064E, category Mn).
  The Rust implementation uses a generated table of ranges (`crates/speech-core/src/unicode_letters.rs`), produced by the reference-data script from Python 3.12 (Unicode 15.0).
- The Rust implementation is in `crates/speech-core/src/text_join.rs`.

## Tensor inventory

From the header of `model.safetensors` (the 8-byte little-endian header length followed by the JSON header).
The file has 939 tensors and 456,018,847 elements; the 24 int64 scalars account for the 24 elements beyond the 456,018,823 parameters reported by the Hugging Face API.

File metadata: `{"residual_stream_scale": "64"}`.
Nothing in the transformers implementation reads this key, and no scaling by 64 appears in the transformers code or its tensor renaming.

All tensors are BF16 except `encoder.layers.{i}.conv.batch_norm.num_batches_tracked`, which is I64 with shape `[]`.
In shapes, `i` is the layer index.
Weights of Linear layers are stored as (out, in); Conv layers as (out, in / groups, kernel...).

### Encoder tensors

Layer index `i` runs over 0 to 23.

| Tensor name | Shape | dtype |
| --- | --- | --- |
| `encoder.pre_encode.conv.0.weight` / `.bias` | (256, 1, 3, 3) / (256) | BF16 |
| `encoder.pre_encode.conv.2.weight` / `.bias` (depthwise) | (256, 1, 3, 3) / (256) | BF16 |
| `encoder.pre_encode.conv.3.weight` / `.bias` (pointwise) | (256, 256, 1, 1) / (256) | BF16 |
| `encoder.pre_encode.conv.5.weight` / `.bias` (depthwise) | (256, 1, 3, 3) / (256) | BF16 |
| `encoder.pre_encode.conv.6.weight` / `.bias` (pointwise) | (256, 256, 1, 1) / (256) | BF16 |
| `encoder.pre_encode.out.weight` / `.bias` | (768, 4096) / (768) | BF16 |
| `encoder.layers.{i}.norm_feed_forward1.weight` | (768) | BF16 |
| `encoder.layers.{i}.feed_forward1.gate_proj.weight` / `.bias` | (2304, 768) / (2304) | BF16 |
| `encoder.layers.{i}.feed_forward1.up_proj.weight` / `.bias` | (2304, 768) / (2304) | BF16 |
| `encoder.layers.{i}.feed_forward1.down_proj.weight` / `.bias` | (768, 2304) / (768) | BF16 |
| `encoder.layers.{i}.norm_self_att.weight` | (768) | BF16 |
| `encoder.layers.{i}.self_attn.linear_q.weight` | (768, 768) | BF16 |
| `encoder.layers.{i}.self_attn.linear_k.weight` | (768, 768) | BF16 |
| `encoder.layers.{i}.self_attn.linear_v.weight` | (768, 768) | BF16 |
| `encoder.layers.{i}.self_attn.q_norm.weight` | (96) | BF16 |
| `encoder.layers.{i}.self_attn.k_norm.weight` | (96) | BF16 |
| `encoder.layers.{i}.self_attn.linear_out.weight` / `.bias` | (768, 768) / (768) | BF16 |
| `encoder.layers.{i}.norm_conv.weight` | (768) | BF16 |
| `encoder.layers.{i}.conv.pointwise_conv1.weight` / `.bias` | (1536, 768, 1) / (1536) | BF16 |
| `encoder.layers.{i}.conv.depthwise_conv.weight` / `.bias` | (768, 1, 9) / (768) | BF16 |
| `encoder.layers.{i}.conv.batch_norm.weight` / `.bias` | (768) / (768) | BF16 |
| `encoder.layers.{i}.conv.batch_norm.running_mean` / `.running_var` | (768) / (768) | BF16 |
| `encoder.layers.{i}.conv.batch_norm.num_batches_tracked` | () | I64 |
| `encoder.layers.{i}.conv.pointwise_conv2.weight` / `.bias` | (768, 768, 1) / (768) | BF16 |
| `encoder.layers.{i}.norm_feed_forward2.weight` | (768) | BF16 |
| `encoder.layers.{i}.feed_forward2.gate_proj.weight` / `.bias` | (2304, 768) / (2304) | BF16 |
| `encoder.layers.{i}.feed_forward2.up_proj.weight` / `.bias` | (2304, 768) / (2304) | BF16 |
| `encoder.layers.{i}.feed_forward2.down_proj.weight` / `.bias` | (768, 2304) / (768) | BF16 |
| `encoder.final_norm.weight` | (768) | BF16 |

### Decoder tensors

Layer index `i` runs over 0 to 3.

| Tensor name | Shape | dtype |
| --- | --- | --- |
| `transf_decoder._decoder.embedding.token_embedding.weight` | (16384, 1024) | BF16 |
| `transf_decoder._decoder.encoder_bridge.weight` | (1024, 768) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_norm.weight` | (1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.q_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.k_proj.weight` | (512, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.v_proj.weight` | (512, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.o_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.q_norm.weight` | (128) | BF16 |
| `transf_decoder._decoder.layers.{i}.self_attention.k_norm.weight` | (128) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_norm.weight` | (1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.q_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.k_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.v_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.o_proj.weight` | (1024, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.q_norm.weight` | (128) | BF16 |
| `transf_decoder._decoder.layers.{i}.cross_attention.k_norm.weight` | (128) | BF16 |
| `transf_decoder._decoder.layers.{i}.ffn_norm.weight` | (1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.ffn.gate_proj.weight` | (3072, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.ffn.up_proj.weight` | (3072, 1024) | BF16 |
| `transf_decoder._decoder.layers.{i}.ffn.down_proj.weight` | (1024, 3072) | BF16 |
| `transf_decoder._decoder.final_norm.weight` | (1024) | BF16 |

### Alignment head tensors

These tensors serve word timestamps only and are not used for transcription.
They are listed so that a converter can account for every tensor.
Block index `b` runs over 0 to 3 (one block per entry of `word_boundary_dilations = [1, 2, 4, 8]`).

| Tensor name | Shape | dtype |
| --- | --- | --- |
| `aux_ctc.heads.8.net.1.weight` / `.bias` (word-timestamp CTC head on encoder block 8) | (14965, 768, 1) / (14965) | BF16 |
| `aux_ctc.boundary_head.enc_proj.weight` / `.bias` | (256, 768) / (256) | BF16 |
| `aux_ctc.boundary_head.sub` | (8, 256) | BF16 |
| `aux_ctc.boundary_head.mel_proj.weight` / `.bias` | (256, 128, 5) / (256) | BF16 |
| `aux_ctc.boundary_head.blocks.{b}.norm.weight` / `.bias` | (256) / (256) | BF16 |
| `aux_ctc.boundary_head.blocks.{b}.conv.weight` / `.bias` | (256, 256, 5) / (256) | BF16 |
| `aux_ctc.boundary_head.blocks.{b}.pw.weight` / `.bias` | (256, 256, 1) / (256) | BF16 |
| `aux_ctc.boundary_head.out.weight` / `.bias` | (2, 256, 1) / (2) | BF16 |

### Other tensors in `model.safetensors`

| Tensor name | Shape | dtype | Use |
| --- | --- | --- | --- |
| `preprocessor.featurizer.fb` | (1, 128, 257) | BF16 | Ignored by transformers (see [Mel filter bank](#mel-filter-bank)) |
| `preprocessor.featurizer.window` | (400) | BF16 | Ignored by transformers |

### Name mapping to transformers

The checkpoint uses NeMo-style names; `conversion_mapping.py` renames them on load.
The Rust port keeps the checkpoint tensor names (see [Tensors](#tensors) in the GGUF file format); the mapping is listed to ease reading the transformers code.

| Checkpoint | transformers |
| --- | --- |
| `encoder.pre_encode.conv.` / `encoder.pre_encode.out.` | `encoder.subsampler.layers.` / `encoder.subsampler.linear.` |
| `encoder.final_norm.` | `encoder.out_norm.` |
| `self_attn.linear_q` / `linear_k` / `linear_v` / `linear_out` | `self_attn.q_proj` / `k_proj` / `v_proj` / `o_proj` |
| `conv.batch_norm` | `conv.norm` |
| `transf_decoder._decoder.embedding.token_embedding` | `decoder.embed_tokens` |
| `transf_decoder._decoder.encoder_bridge` | `multi_modal_projector.linear` |
| `transf_decoder._decoder.final_norm` | `decoder.norm` |
| `layers.{i}.self_norm` / `self_attention` | `layers.{i}.input_layernorm` / `self_attn` |
| `layers.{i}.cross_norm` / `cross_attention` | `layers.{i}.post_attention_layernorm` / `encoder_attn` |
| `layers.{i}.ffn_norm` / `ffn` | `layers.{i}.final_layernorm` / `mlp` |

The weights are only renamed: the mapping has no reshaping, splitting or scaling for this model.

## Components that this model does not have

Components that a reader may expect from related ASR models (Parakeet, Canary, Whisper) and that are absent in Nano, with the evidence.

| Component | Evidence |
| --- | --- |
| Relative positional attention (`linear_pos`, `pos_bias_u`, `pos_bias_v`) | No such tensors in the header; the encoder attention applies rotary embeddings (`CohereAsrV2EncoderAttention`, `CohereAsrV2EncoderRotaryEmbedding`); `_init_weights` comments that the relative-position attention of Parakeet "does not" exist here |
| Learned or sinusoidal absolute position embeddings in the decoder | No position tensor in the header; the decoder uses `CohereAsrV2RotaryEmbedding` |
| Biases on the q, k, v projections (encoder and decoder), on all decoder projections | `attention_bias: false`, `mlp_bias: false` (decoder) in `config.json`; only the encoder `linear_out` and the encoder feed-forward and convolution layers have bias tensors |
| LayerNorm | Every normalization is a weight-only RMSNorm (`CohereAsrV2RMSNorm`), apart from the BatchNorm1d in the convolution module and the GroupNorm in the boundary head |
| Per-block output norm in the encoder | A block has exactly four norms (`norm_feed_forward1`, `norm_self_att`, `norm_conv`, `norm_feed_forward2`); `CohereAsrV2EncoderBlock` is documented as "without a per-block output norm" |
| Grouped-query attention in the encoder | `CohereAsrV2EncoderConfig.__post_init__` sets `num_key_value_heads = num_attention_heads`; `k_proj` and `v_proj` are (768, 768) |
| Cross-attention grouping in the decoder | `CohereAsrV2CrossAttention.num_key_value_groups = 1`; `k_proj` and `v_proj` are (1024, 1024) |
| Sliding-window attention | `CohereAsrV2Attention.sliding_window` is `None` because the config has no `layer_types` |
| Separate output projection (`lm_head`) | `tie_word_embeddings: true`; no output projection tensor in the header |
| Scaling of the token embedding | `embed_tokens` is a plain `nn.Embedding` and the decoder uses its output directly |
| Residual-stream scaling by 64 | The metadata key `residual_stream_scale` is not read anywhere in the transformers implementation, and the tensor mapping applies no scale |
| Logits processors in generation | `generation_config.json` has no suppress, forced or sampling settings |
| Separate language-identification head | No such tensors; with `<\|unklang\|>` the decoder itself chooses the transcript language, and transformers does not output the detected language (processor docstring: "under which the model doesn't output the language it detected") |

## Alignment heads

`alignment_head_config` in `config.json` configures two extra heads on the encoder: a word-timestamp CTC head reading the output of encoder block 8 (vocabulary of 14965 classes plus blank, 80 ms frames) and a word-boundary head with four dilated residual blocks reading block 18 and the log-mel features (10 ms resolution).
They are used by `CohereAsrV2Processor.align_word_timestamps` and have no effect on the transcript.
They are outside the scope of the first release and their tensors are listed above only for completeness.

## Facts to carry into later work

- The checkpoint contains 24 `num_batches_tracked` tensors of dtype int64; inference does not use them, and the converter skips them (see [GGUF file format](#gguf-file-format)).
- `preprocessor.featurizer.*` and `aux_ctc.*` are not needed for transcription; the converter still writes them as f32.
- The encoder tensor has up to one more frame than the valid length; any implementation must pass the valid length `ceil(T / 8)` (with `T = L // 160`) to attention and to the convolution module, or compute only over valid frames.
- Dither noise is part of the official features.
  The Rust implementation re-implements the PyTorch procedure described in [Dither](#dither) (mt19937 plus Box-Muller) and does not aim for bit-exact noise.
  The mel features are accepted when, per chunk, the maximum element-wise absolute difference from the official features is at most 1e-3 and the mean over the valid frames is at most 1e-5.
  Measured on macOS with the re-implemented noise: the maximum difference is 7.4e-5 to 2.2e-4 and the mean is 3.4e-7 to 1.4e-6 over the four reference chunks (about the same with the official noise).
- The Rust splitting of long audio compares window energies in `f64`, and does not reproduce the summation order of the official float32 `sqrt(mean(x^2))`.
  Its split points equal the official ones, sample for sample, for every audio of the reference data.
  For an audio whose smallest and second smallest window energies differ only by about the float32 rounding error, it may split at a different position than the official implementation.
  In the reference data the smallest relative difference between these two energies is 0.4 %, far above that error.
- The Rust encoder computes one chunk at a time over the `T` valid mel frames only (the extra last row of the mel features is not used) and handles no attention or convolution masks.
  The number of encoder frames is `ceil(T / 8)`, from applying `n -> (n - 1) / 2 + 1` three times.
  With the official encoder, running `T` rows and running `T + 1` rows with the last row masked give the same values on the valid frames for `T = 994` to `1002`: exactly the same when `T mod 8` is not 0, and a maximum difference of 3.7e-5 (encoder bridge) when it is 0.
  All four reference chunks have `T mod 8 = 2`, so the extra-frame path and the masks are not covered by the comparison with the reference data.
- The encoder is accepted when, per chunk and per compared tensor, over the valid frames only, the relative error `||got - ref||_F / ||ref||_F` is at most 1.12e-4 and the maximum absolute difference divided by the maximum absolute value of the reference is at most 1e-3.
  The compared tensors are the subsampler output, the output of each of the 24 blocks, the output of the final norm and the output of the encoder bridge.
  Basis: running the official encoder in float64 gives a largest relative error of 3.72e-5 (block 23, chunk 1 of `ja_verbatim_long`), and 1.12e-4 is three times that; the largest ratio of the maximum difference to the maximum reference value is 1.05e-4 (encoder bridge), so 1e-3 is kept.
- Measured on macOS, the worst values over the four reference chunks, as `relative error / maximum difference ratio`:

  | Tensor | Official mel | Rust mel |
  | --- | --- | --- |
  | Subsampler | 1.2e-6 / 2.3e-6 | 3.1e-6 / 2.5e-6 |
  | Blocks (worst over 24) | 2.7e-5 / 6.4e-5 | 3.8e-5 / 7.8e-5 |
  | Final norm | 2.0e-5 / 6.0e-5 | 2.4e-5 / 1.1e-4 |
  | Encoder bridge | 2.1e-5 / 5.7e-5 | 2.4e-5 / 1.1e-4 |

  "Official mel" feeds the mel features stored in the reference data to the encoder, so it shows the error of the encoder alone.
  "Rust mel" computes the mel features from the wav file with the Rust front end, so it also includes the difference of the mel features.
  Both are well inside the accepted range.
- The numerical check of the encoder on Windows is done in the M4 check of the Windows .exe.
- The decoder logits are accepted when, per chunk, the maximum element-wise absolute difference from the official logits over all steps and the whole vocabulary is at most 2e-4 and the mean is at most 1e-5.
  The comparison uses teacher forcing: the official `decoder.generated_ids` are fed one token at a time through the same KV cache path as real generation.
  Measured on macOS: the maximum difference is 1.2e-5 to 1.6e-5 and the mean is 1.4e-6 to 1.5e-6 over the four reference chunks.
- Free-running greedy decoding matches the official token ids and text exactly for all four reference chunks.
- The decoder receives only the valid frames of the encoder output (shape `(valid frames, 1024)`, after the 768 to 1024 bridge) and applies no mask in cross-attention.
  Deferred: when several chunks are processed as a batch, cross-attention needs a mask for the padded frames.
- Deferred to the work that connects M2 (the encoder) and M3 (the decoder):
  - checking that the token ids and text still match when the Rust encoder output is the input;
  - sharing parts that the decoder and the encoder duplicate, such as RMSNorm;
  - tidying the test helpers duplicated between `tests/decoder.rs` and `tests/common/mod.rs`.
- `Transcriber` (M4, second half) runs split, mel, encoder and greedy decoding for each chunk and joins the texts.
  On macOS (release build), `SPEECH_RS_REQUIRE_DATA=1 cargo test --release -p speech-cohere-transcribe2 --test transcribe_reference -- --nocapture` passes: for all six reference audios, the final text and the text of every chunk equal the official ones exactly, and the chunk sample ranges and generated ids also match.
  The result on Windows is checked by the `model-check` workflow, not recorded here.
- With the Nano split settings (35 s chunks, 5 s overlap), no chunk shorter than the minimum mel length is produced: every chunk, including the last, is longer than 3200 samples.
  An audio shorter than the minimum number of samples for the mel features (320 with the default settings) is rejected with an error, because the official normalization gives NaN for it.
- The decoding of mp3 and m4a and the resampling in `speech-cli` have no official reference, so they are checked only for working behavior, not for equality with the official values.
  The check is that the converted audio is 16 kHz mono, its length is within 50 ms of the original (the m4a fixture is 448 samples, 28 ms, longer because symphonia 0.6 does not apply gapless information for isomp4), and its normalized cross-correlation with the original 16 kHz audio is at least 0.9 (measured: mp3 0.9995, m4a 0.9913, 22.05 kHz stereo wav 0.9995).
  Transcribing these inputs with the real weights gave the same text as the official one on macOS, but that is not an acceptance criterion.
- q8 (`--precision q8`, `Q8_0` weights for the linear layers and the token embedding) is accepted by two checks in `tests/q8.rs` (the numbers below come from `SPEECH_RS_REQUIRE_DATA=1 cargo test --release -p speech-cohere-transcribe2 --test q8 -- --nocapture`; debug gave the same values on macOS):
  - (a) For the six reference audios (10 segments, 684 steps), the test gives the prompt to `Decoder::forward`, takes the top-1 token of each step (the smallest id among equal logits) and compares it with the official `generated_ids[step]`, then feeds the official token to go to the next step.
    Feeding the official token keeps the steps after a mismatch comparable; a free greedy run diverges after the first mismatch and would hide a mismatch to a token other than the official second choice, or a difference in length only.
    Until the first mismatch the computation equals that of `generate`.
    The official gap between the top two logits and the official top two tokens come from `fixtures/cohere-transcribe2/decoder_top2.json`.
    The numbers of segments (10) and steps (684) are asserted on every platform.
  - (b) For the 56 FLEURS transcriptions (28 audios in `tests/samples.json` of the model repository, verbatim and clean, each with its language), the character error rate of q8 against the official text is at most 0.25 % on every platform.
    The rate is the sum of the edit distances over the Unicode scalar values (trimmed text) divided by the number of official characters.
  - Criterion of (a) by platform (`judge_deviations`):
    - macOS aarch64: no mismatch is allowed, which is the same as the greedy ids equalling the official ids.
    - x86_64, on any OS (the Q8_0 kernel path is chosen by the CPU, not by the OS): a mismatch is allowed only when the official gap is below 0.05 (`X86_MAX_ALLOWED_GAP`) and the Rust token is the official second choice, that is, a swap at a near tie.
      Any other mismatch fails.
      Basis: the first mismatch of every x86 run of pull request 9 was a swap to the second choice at step 7 of segment 0 of `zh_verbatim_over35`, at a gap of 0.0194, so 0.05 is about 2.5 times that gap; the all-step comparison below later found a second swap at step 41 (gap 0.0018), also inside the limit.
      The rule relies on the fixture having at most 3 steps with an official gap below 0.05 and none of them having EOS as the first or second choice, which `near_ties_in_the_fixture_are_few_and_do_not_involve_eos` in `tests/decoder_top2_fixture.rs` asserts; if that test fails after the fixture is regenerated, review this rule.
      On x86_64 the test also runs a free greedy generation of each segment and prints the Rust and official token counts and the character error rate of each audio's final text (printed, not judged).
    - other platforms: mismatches are printed and not judged (no measurement, no criterion).
  - Measured on macOS aarch64 (M3 by hand, M1 virtual machine in CI, same values): (a) 10 of 10 segments equal, no mismatch.
    (b) q8 0.0294 % (3 of 10194 characters), 54 of 56 equal to the official text; f32 0.0000 %, 56 of 56 equal.
    The two differences are `fr_fr-1735__row_000425` verbatim (`émigrant` became `immigrant`, 2 characters) and `cmn_hans_cn-1759__row_000709` clean (`,` became `。`, 1 character).
  - Measured on x86_64 (pull request 9: `model-check` run 50059610055 and `bench-windows` run 50059632954, two attempts) with the earlier comparison that stopped at the first mismatch:

    | Run | Path | (a) | (b) q8 | (b) f32 |
    | --- | --- | --- | --- | --- |
    | Windows, Intel Xeon Platinum 8573C, default | 256 elements (AVX512-VNNI) | 9/10, step 7 of segment 0 of `zh_verbatim_over35` | 0.0490 % (5/10194), 53/56 | 0.0000 %, 56/56 |
    | Windows, same CPU, `MISTRALRS_FORCE_AVX2=1` | 32 elements | 9/10, same step | 0.0687 % (7/10194), 51/56 | 0.0000 %, 56/56 |
    | Windows, Intel, x86-64-v3 build, default | 256 elements | 9/10, same step | 0.0490 % (5/10194), 53/56 | 0.0000 %, 56/56 |
    | Windows, AMD EPYC 9V74, x86-64-v3 build, default | 256 elements | 9/10, same step | 0.0687 % (7/10194), 53/56 | 0.0000 %, 56/56 |

    - The mismatch in every x86 run is step 7 of segment 0 of `zh_verbatim_over35`: the official gap is 0.0194, the Rust token 537 is the official second choice, and the official token is 4609.
      After it Rust produced 131 tokens and the official implementation 130.
      This mismatch is inside the allowed range.
    - That comparison stopped at the first mismatch, so the steps after step 7 were not compared there.
  - Measured on x86_64 with the all-step comparison (pull request 11: `model-check` run 50099812843 on AMD EPYC 9V45 with AVX512-VNNI, and run 50174784319 on AMD EPYC 7763 without AVX512 or VNNI):

    | Run | Path | (a) mismatches, all allowed | (b) q8 | (b) f32 |
    | --- | --- | --- | --- | --- |
    | Windows, AMD EPYC 9V45, default | 256 elements (AVX512-VNNI) | 2 of 684 steps | 0.0490 % (5/10194), 53/56 | 0.0000 %, 56/56 |
    | Windows, same CPU, `MISTRALRS_FORCE_AVX2=1` | 32 elements | 2 of 684 steps | 0.0687 % (7/10194), 51/56 | 0.0000 %, 56/56 |
    | Windows, AMD EPYC 7763 (no VNNI), default | 32 elements | 1 of 684 steps | 0.0687 % (7/10194), 53/56 | 0.0000 %, 56/56 |
    | Windows, same CPU, `MISTRALRS_FORCE_AVX2=1` | 32 elements | 1 of 684 steps | 0.0687 % (7/10194), 53/56 | 0.0000 %, 56/56 |

    - On the AMD EPYC 9V45 runner, on both paths, the two mismatches are in segment 0 of `zh_verbatim_over35`: step 7 (official gap 0.0194, Rust 537, official 4609) and step 41 (official gap 0.0018, Rust 13829, official 14662); in both the Rust token is the official second choice, so both are allowed and the judgement passed.
      Step 61 (official gap 0.0236), the third step below 0.05, matched.
    - On the AMD EPYC 7763 runner (no AVX512, no VNNI, so the default path is the 32-element path), on both paths, the only mismatch is step 41 (the same swap, allowed); step 7 matched.
      Its free greedy generation gave the official token count in every segment, including segment 0 of `zh_verbatim_over35` (130), but the final text of `zh_verbatim_over35` still differs (character error rate 1.77 %, 2 of 113 characters); the other final texts equal the official ones.
    - On the AMD EPYC 9V45 runner the free greedy generation (printed, not judged) gave the official token counts in every segment except segment 0 of `zh_verbatim_over35` (131 against 130); the final texts equal the official ones except `zh_verbatim_over35` (character error rate 1.77 %, 2 of 113 characters), on both paths.
    - In the same run, macOS gave no mismatch in 684 steps and q8 0.0294 % (3/10194), 54 of 56.
    - The CPU of the `model-check` Windows runner changes from run to run: Intel Xeon Platinum 8573C with AVX512-VNNI (the pull request 9 `model-check` run and `bench-windows` attempt 1), AMD EPYC 9V74 (attempt 2), AMD EPYC 9V45 (the first pull request 11 `model-check` run), all of which chose the 256-element path, and AMD EPYC 7763 without AVX512 or VNNI (the last pull request 11 `model-check` run), which chose the 32-element path.
      `MISTRALRS_FORCE_AVX2=1` changes only the stage of the quantized matrix product; f32 `gemm` and other operations still use the AVX512 instructions where the CPU has them, so on the VNNI runners it is not the same as a real machine without VNNI, which the AMD EPYC 7763 run measured.
    - With the same 256-element path, the AMD EPYC 9V74 run (`x86-64-v3` build) gave a different (b) result (0.0687 %) from the Intel runs (0.0490 %), while the AMD EPYC 9V45 run (default build) gave the same 0.0490 % as Intel; the cause was not investigated.
      All x86 runs stayed below 0.25 %; the largest was 0.0687 %.
    - On x86 the final text of `zh_verbatim_over35` differs from the official one: the q8 match count of the `bench-windows` runs is 29 of 31 (this audio and `fr_fr-1735__row_000425`).
      The f32 match count is 31 of 31.
  - Basis of the 0.25 % limit: simulating the same `Q8_0` range with the official implementation gave all 10 segments equal and a character error rate of 0.020 % (2 characters) against the official f32 texts; quantizing the 1x1 convolutions as well gives 0.049 %, so they stay f32.
    The limit is about five times the latter, because with only a few edited characters a smaller margin could be exceeded by a difference in rounding order alone.
  - Conversion of Nano to q8 took about 1.3 s with a maximum of about 250 MB of memory.
  - Speed and memory are in [Performance](#performance).
  - The `model-check` workflow runs `tests/q8.rs` on Windows (the default path, and `MISTRALRS_FORCE_AVX2=1`) and on macOS, and judges (a) and (b).
    The default Windows step tests the 256-element path only when the runner CPU has VNNI; on a runner without it (such as AMD EPYC 7763) both Windows steps run the 32-element path.
    The run still passes then, because the runner CPU cannot be chosen, but a step after the default one shows a warning ("q8 256-element path not tested"); the job summary of every Windows run shows the level that the default step ran with, and the `level=` line is also in the `q8-Windows` artifact.
    `SPEECH_RS_Q8_REPORT_ONLY=1` still makes the tests print without judging (the counts of segments, steps and outputs are still asserted); `bench-windows` runs q8 with it.
  - If the judgement fails after merging on a CPU that was not measured (the Windows runner CPU changes per run; only the four CPUs above were measured), do not pass it by re-running.
    Record the list of mismatches, report it, and confirm the criterion with the user first, because a re-run cannot tell a wrong criterion from a q8 defect.
  - Besides that, the weight-free CI test `small_model_q8_is_close_to_f32` (`tests/decoder.rs`) bounds the relative error between f32 and q8 by 10 %.
- Step 41 of segment 0 of `zh_verbatim_over35` has a difference of only 0.0018 between the official first and second logits.
  With q8 the result can flip depending on how the rounding comes out: a one-ulp difference in the dither changes the q8 encoder output by 3 to 5 % (relative) through the rounding of the inputs of the `Q8_0` products, which is as large as the difference between q8 and f32.
  Before the dither fix below, this step was wrong in the release build.
  A simulation that quantizes the inputs in blocks of 256 (the path of x86 CPUs with VNNI, where candle uses 256-element blocks when k is a multiple of 256) was wrong at this step, and its FLEURS rate was 0.079 %.
  On real x86 machines step 41 flipped to the second choice in every all-step comparison (on both paths), and step 7 (gap 0.0194) also flipped on the VNNI runner but not on the runner without VNNI.
- The Windows target-cpu rule: the distributed Windows .exe keeps the default `x86-64`; an `x86-64-v3` .exe is added only if, in two runs, the real-time factor of both f32 and q8 rises by 15 % or more.
  Two `bench-windows` runs compared the default build with an `x86-64-v3` build (median of 3 launches, ratio of v3 to default):

  | Runner CPU | f32 default | f32 v3 | f32 ratio | q8 default | q8 v3 | q8 ratio |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Intel Xeon Platinum 8573C | 4.632 | 4.644 | 1.003 | 8.590 | 8.808 | 1.025 |
  | AMD EPYC 9V74 | 6.060 | 6.096 | 1.006 | 9.830 | 10.133 | 1.031 |

  Neither run reached 15 % (the largest was 3.1 %), so no `x86-64-v3` .exe is added, and `release.yml` and `.cargo/config.toml` are unchanged.
  The `transcribe_reference` test passed with the `x86-64-v3` build in both runs, so the final texts of the six reference audios equal the official ones also with that build, and the executables did not depend on the VCRUNTIME and MSVCP DLLs (`+crt-static` stays in effect).
- The dither noise (`torch_randn`) changed by one ulp with the build profile, because an optimized build merges `cos` and `sin` into one `sincos` call.
  The two calls are now kept apart with `black_box`, so the noise no longer depends on the build profile (commit 7e76f5a).

## Performance

Speed and memory of five implementations, measured on one machine.
The procedure and the scripts are in `tools/bench/README.md`.

### Conditions

- Machine: Apple M3, macOS 26.6.2, CPU only, 4 threads.
- Audios: 31 in total, the 28 FLEURS clips of the model repository (9.96 to 25.8 s) and three reference audios that are split into several chunks (`ja_verbatim_long`, `en_verbatim_long`, `zh_verbatim_over35`).
  The mode is verbatim.
- Warmup: after loading the model, the first audio is transcribed once in each process and not recorded.
  The measured run is 3 passes over all 31 audios.
- Real-time factor (RTFx): the audio seconds of one pass divided by the transcription seconds of the pass (larger is faster); the table shows the median of the passes.
  The transcription seconds start when the samples are given and end when the final text is returned; loading the model is not included.
- p50 and p90: the transcription seconds of each audio, over the FLEURS audios of all passes.
- Load: the seconds to load the model, measured after the weights were read once to fill the OS cache.
- Peak RSS: the maximum resident set size of the whole process, from `/usr/bin/time -l`.
- Matches: the number of the 31 audios whose text equals the official text after trimming white space.
  It shows that the implementations did the same work and is not a pass or fail.

### Versions

- Official transformers float32: transformers commit `c354f11433419623ffe961c10ff62c0293430883`, torch 2.15.0 (matrix products by Accelerate), model revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`.
- speech.cpp F32 and Q8_0: speech.cpp 0.19.0 (commit `c659394d7bcd912fd7e0c8721c42e3c39e428670`, ggml commit `2e0321200c448d94b3528ff69e432125967a8430`), run with `--device cpu`.
- speech.rs f32 and q8: commit `455ac2014e006bca4b0419af0c7ca2d7aed3f942` (before pull request 10), candle-core 0.11.1 (the default `gemm` crate, Accelerate is not used).
- speech.rs in the table of the subsampling change: `da268d1` (before) and `a004118` (after), the same candle-core.

### Five implementations

All five rows were measured in the same time window, so the machine state is the same.

| Implementation | RTFx | p50 (s) | p90 (s) | Load (s) | Peak RSS (GiB) | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| official transformers float32 | 18.18 | 0.80 | 1.36 | 0.61 | 4.76 | 31/31 |
| speech.cpp F32 | 10.01 | 1.63 | 2.64 | 0.34 | 2.00 | 31/31 |
| speech.cpp Q8_0 | 22.51 | 0.74 | 1.14 | 0.16 | 0.76 | 31/31 |
| speech.rs f32 | 12.90 | 1.18 | 2.19 | 1.26 | 3.04 | 31/31 |
| speech.rs q8_0 | 21.96 | 0.68 | 1.28 | 0.20 | 3.07 | 30/31 |

- The one mismatch of speech.rs q8 is `fr_fr-1735__row_000425` (`émigrant` became `immigrant`), inside the 0.25 % limit of (b).
- The official implementation uses about as much CPU time as real time (116 s and 110 s), because Accelerate (AMX) does the matrix products; speech.rs f32 uses 377 s of CPU time over 152 s of real time, because the 4-thread `gemm` keeps the cores busy.
- speech.rs q8 is about equal to speech.cpp Q8_0 in RTFx and faster in p50; speech.rs f32 is faster than speech.cpp F32 and slower than the official implementation.

### After the memory and speed changes (pull request 10)

Pull request 10 changed two things: `GgufModel` reads each tensor from the file when it is needed instead of reading all tensors at open, and the decoder keeps the attention keys in a contiguous transposed layout.
Commit `ada06d7` is the one that was measured.
After that, commit `8f7cf92` changed only `encoder.rs`: when building the encoder from a q8 file, each quantized tensor is read once instead of 2 to 3 times.
The computation is unchanged.
In an f32 file only the bridge weight (`transf_decoder._decoder.encoder_bridge.weight`) is now read once instead of twice; every other f32 tensor is read once both before and after the change.
The effect of this commit on the load time and memory was not measured.
The values below are those of `ada06d7`.

The two rows of each implementation were measured one after the other in a different time window from the five-implementation table, so the values (for example q8 22.0 and 20.6) are not comparable with that table.
Only the before and after pair inside this table is comparable.

| Implementation | Build | RTFx | p50 (s) | p90 (s) | Load (s) | Peak RSS (GiB) | Matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f32 | before (`77bf2c3`) | 12.73 | 1.19 | 2.21 | 1.33 | 3.55 | 31/31 |
| f32 | after (`ada06d7`) | 14.43 | 1.08 | 1.83 | 0.95 | 3.53 | 31/31 |
| q8_0 | before (`77bf2c3`) | 20.60 | 0.84 | 1.30 | 0.19 | 2.71 | 30/31 |
| q8_0 | after (`ada06d7`) | 28.61 | 0.77 | 0.91 | 0.18 | 2.54 | 30/31 |

- RTFx rose by 13 % for f32 (12.73 to 14.43) and by 39 % for q8 (20.60 to 28.61).
- The texts of the 31 audios (`--passes 1`) are equal before and after, for f32 and q8.
- The peak RSS of f32 varies from 3.03 to 3.54 GiB between launches of the same code, because it is decided by the peak while loading and by what malloc holds (see below); a difference of this size between two launches is not a change of the code.
- In a 30 s `sample` of q8, the samples of `copy_strided_src` (copies of non-contiguous tensors) fell from 5366 to 1044 (about 80 %).
  The remaining callers are `ConvModule::forward` of the encoder (54 %), `SelfAttention::forward` (28 %), `repeat_kv` of the decoder (7 %) and `Decoder::start` (6 %).

### After the subsampling change (pull request 13)

Pull request 13 changed two things in the subsampling of the encoder.
The depthwise convolutions (`groups` equal to the number of channels) are computed by a plain Rust loop over the `f32` values of the tensor, with the channels split over `candle_core::utils::get_num_threads()` threads, instead of candle's `conv2d`.
The subsampling is computed in fixed chunks of 64 encoder frames, with 16 frames of overlap on each side in the input mel, and the linear layer `encoder.pre_encode.out` is applied once to the joined result.
The computation order of every output is unchanged, so the values are unchanged.

The two builds were measured one after the other in the same time window (2026-12-18, Apple M3, macOS 26.6.2, 4 threads, 31 audios, 1 warmup audio, 3 passes), with the executables of `da268d1` and `a004118`.
The values are not comparable with the five-implementation table or with the table of pull request 10, which were measured in other time windows.

| Implementation | Build | RTFx | p50 (s) | p90 (s) | Load (s) | Peak RSS (GiB) | Matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f32 | before (`da268d1`) | 14.78 | 1.09 | 1.82 | 1.03 | 3.53 | 31/31 |
| f32 | after (`a004118`) | 14.89 | 1.14 | 1.82 | 1.03 | 1.94 | 31/31 |
| q8_0 | before (`da268d1`) | 29.05 | 0.57 | 0.88 | 0.17 | 2.96 | 30/31 |
| q8_0 | after (`a004118`) | 29.79 | 0.56 | 0.86 | 0.17 | 1.36 | 30/31 |

- RTFx did not fall: f32 14.78 to 14.89 (+0.7 %), q8 29.05 to 29.79 (+2.5 %).
- The peak RSS fell by 1.59 GiB for f32 (3.53 to 1.94) and by 1.60 GiB for q8 (2.96 to 1.36).
- The one mismatch of q8 is `fr_fr-1735__row_000425` (`émigrant` became `immigrant`), the same as before the change.
- The texts of the 31 audios (`--passes 1`) are equal to those of `da268d1` as strings, for f32 and q8.

#### Candidates that were not chosen

These were tried (or ruled out) on 2026-12-18 before the change, so that they are not examined again.

- `malloc_zone_pressure_relief`, called at the end of each segment and after the encoder: with NULL and with `malloc_default_zone()` the number of returned bytes was 0 in every call, and the q8 peak RSS stayed at 3.10 to 3.17 GiB on macOS 26.6.2.
- The environment variable `MallocLargeCache=0`: the q8 peak RSS of `bench --passes 1` fell from 2.49 to 1.46 GiB and RTFx fell by about 8 % (28.14 to 25.79; a reference value, because the load average was 4 to 7).
  It must be set before the process starts, so a library cannot set it.
- mimalloc and jemalloc: not tried.
  They build C code, which does not fit the pure Rust build and the static build on Windows.
- Splitting the subsampling alone, with candle's depthwise convolution, lowered the q8 RTFx by 5 to 7 %, because candle calls the convolution once per group (256) and splitting in time multiplies the calls.
  Replacing the depthwise convolution by the loop removed the fall.

### Time by stage and by function (before pull request 10, commit `455ac20`)

These values are from before pull request 10 and do not describe the current code; the stage shares and the function shares will have changed, most of all `copy_strided_src`.

The stage times are the median of 3 runs on `ar_eg-1672__row_000408` (10 s, 58 tokens):

| | mel | encoder | decoder |
| --- | ---: | ---: | ---: |
| f32 | 0.018 s (2 %) | 0.446 s (49 %) | 0.438 s (49 %) |
| q8 | 0.018 s (4 %) | 0.263 s (59 %) | 0.162 s (36 %) |

The shares of functions in the work (waiting and spinning excluded) of a 30 s `sample`:

- q8: i8mm `Q8_0` matrix product 38.3 %, f32 `gemm` 14.4 %, `copy_strided_src` 10.9 %, `Q8_0` `gemv` (one-row products of the decoder) 12.5 %, `conv2d` 5.4 %, `expf` 4.4 %, quantizing the inputs to `Q8_0` 2.0 %.
- f32: f32 `gemm` 78 % (the 4x4x4 micro kernel 56.1 %, `gemm_basic` 15.1 %, packing 6.8 %), `copy_strided_src` 7.1 %, `conv2d` 3.8 %, `expf` 2.5 %.
- The workers of candle's `BarrierPool` spin while waiting; in q8 these samples were 51 % of the work (f32 18 %).
  Setting `CANDLE_BARRIER_POOL_SPIN_LIMIT` to 0 or 2500 changed the real-time factor by at most 2.4 %, so the spin does not lengthen the real time.

### Memory (after pull request 10)

Live allocations are the bytes that the code holds; RSS also contains what malloc keeps after freeing.
The values in this section are those of pull request 10 unless a line says that they are after pull request 13.
The change after it is in the section above and is summarized in the item that starts with "Addressed by pull request 13".

- Peak live allocation while loading (`ada06d7`): f32 3.03 GiB before and 1.66 GiB after; q8 0.78 GiB before and 0.57 GiB after.
  After all audios the live allocation is the same before and after (f32 1.671 GiB, q8 0.976 GiB).
- At pull request 10, the peak RSS of the whole process did not fall for f32 (3.55 to 3.53 GiB).
  After that change, malloc keeps about 1.7 GB of freed large regions (`MALLOC_LARGE (empty)`) while the audios are processed, and this decides the peak; before the change these regions were reused by later allocations (265 MB), so the peak was decided by loading (not confirmed).
- Addressed by pull request 13, q8 and f32: the live allocation of q8 stays at 0.97 to 1.02 GiB from the end of the warmup, but at pull request 10 its RSS grew each time a longer segment was processed (0.855 GiB after loading, 1.272 after the warmup, 2.251 after a 25 s audio, 2.793 after a 44.8 s audio, 3.056 at the end, in the run of `77bf2c3`) and did not fall.
  About 1.7 to 1.9 GiB of it was freed memory that the macOS malloc keeps (`MALLOC_LARGE (empty)`, all resident), because large temporary tensors whose size depends on the segment length, mainly the output and the work area of the first subsampling convolution ((256, 1750, 64) in f32, 115 MB for a 35 s segment), were allocated again for every segment.
  The subsampling now works on chunks of a fixed size and the depthwise convolutions use no work area of the segment length, so these temporaries are smaller and of a constant size (see the section above and `Subsampling`).
  With `memory_trace` (the live allocation is unchanged after all audios, 0.976 GiB for q8 and 1.671 GiB for f32): the RSS after all audios fell from 2.866 to 1.260 GiB for q8 and from 3.491 to 1.988 GiB for f32, so what malloc keeps (RSS minus the live allocation) fell from 1.89 to 0.28 GiB for q8 and from 1.82 to 0.32 GiB for f32.
  The peak RSS of `bench` is in the table of pull request 13 (q8 2.96 to 1.36 GiB, f32 3.53 to 1.94 GiB).
- Not addressed, q8: the live allocation grows by 0.415 GiB between the load and the end of the warmup, which matches the repacked copy of the `Q8_0` weights (`repacked_qs`, Q8_0x4, the same size as the original) that candle makes at the first matrix product and keeps next to the original.
  It is recorded only; whether the original can be released depends on the inside of candle.
- The largest live allocation within a segment is in the subsampling.
  At pull request 10 (`ada06d7` and before) it was 1.20 GiB for a 35 s segment in q8 (0.21 GiB above the live allocation at the start of the segment) and 1.90 GiB for f32; after pull request 13 it is 1.041 GiB for q8 and 1.736 GiB for f32 (`memory_trace`).
  The encoder layers and the decoder add less than 30 MB.
- For reference, the peak of speech.cpp Q8_0 is 0.76 GiB (its file is 0.49 GB).

## GGUF file format

`speech convert <model directory> -o <output.gguf>` converts the official files into one GGUF file that holds the weights, the configuration and the tokenizer.
The layout is specific to this project and is not compatible with other GGUF consumers.
The converter reads `model.safetensors`, `config.json`, `processor_config.json`, `generation_config.json` and `tokenizer.json`.
`fp8_scales.safetensors` and `alignment_tokenizer/` are not read, because they are not used for transcription.

### Tensors

- Tensor names are the names in the official `model.safetensors`, unchanged (see [Tensor inventory](#tensor-inventory)).
- With `--precision f32` (the default), every floating-point tensor is written as f32, including `aux_ctc.*` and `preprocessor.featurizer.*`.
- With `--precision q8`, the tensors listed below are written as GGML `Q8_0` (blocks of 32 values, each with one f16 scale and 32 int8 values) and every other floating-point tensor is written as f32.
  The converter decides this in one place, by tensor name.
  The `Q8_0` tensors are the 2-dimensional weights of the linear layers of the encoder and the decoder, and the token embedding (shared with the output projection):
  - the last 4096 to 768 projection of the subsampler, the FFN and attention weights of every conformer block, and the encoder bridge;
  - the self-attention, cross-attention and FFN weights of the decoder;
  - `transf_decoder._decoder.embedding.token_embedding.weight`.
- These tensors stay f32 in a q8 file: all convolution weights (the 1x1 and depthwise convolutions of the conformer blocks and the subsampler convolutions), norms, biases, BatchNorm values, `aux_ctc.*` and `preprocessor.featurizer.*`.
  Nano's q8 file has 287 `Q8_0` tensors and 628 f32 tensors and is 653,186,144 bytes (about 0.65 GB; the f32 file is 1,825,969,248 bytes).
  The largest tensors left in f32 are the 1x1 convolutions of the conformer blocks (about 170 MB) and `aux_ctc.*` (about 50 MB).
- A `Q8_0` tensor whose last dimension is not a multiple of 32 stops the conversion with an error that names the tensor and its shape; it is never written as f32 instead.
- The quantization converts the safetensors values to f32 and then uses candle's `QTensor::quantize`.
  candle uses different implementations on aarch64 (NEON) and on other CPUs (scalar), so for a value whose scaled quotient has a fraction of exactly 0.5 the bytes of the file may differ between operating systems and CPUs.
- Reading accepts two tensor types, F32 and `Q8_0`; any other type is an error.
  The reader keeps a `Q8_0` tensor quantized and uses it for matrix products (candle's `QMatMul`); `GgufModel::tensor` returns it dequantized to f32.
- Exclusion rule: tensors whose name ends in `num_batches_tracked` and whose dtype is int64 are not written.
  A tensor with that name and another dtype follows the other rules: a floating-point one is written as f32, and any other one stops the conversion.
  They are int64 scalars that inference does not use; Nano has 24 of them, so the GGUF has the number of safetensors tensors minus 24 (915 of 939).
- Any other tensor whose dtype is not floating point stops the conversion with an error that names the tensor and its dtype.
- A floating-point rank-0 (scalar) tensor is written with shape `[1]`, because GGUF cannot hold rank-0 tensors.
  Nano has no such tensor.

### Conversion and reading

- The converter reads only the header of `model.safetensors` first, then reads the tensors from the file one at a time and writes them to the GGUF one at a time, so it does not hold all tensors in memory.
  The GGUF is written by this project's own writer, which produces the same bytes as candle's `gguf_file::write`.
  The target is a maximum resident set size of 500 MB or less for Nano.
- The output is written to a temporary file in the directory of the output file (the name is the output name plus `.tmp` and the process ID), flushed with `sync_all`, and then renamed to the output name.
  When the conversion fails, the temporary file is removed and nothing is left at the output path; an existing file at the output path is not changed.
- A tensor with five or more dimensions stops the conversion with an error that names the tensor and its rank, because candle reads at most four dimensions and the file could not be read back.
- Reading checks `speech.model_type` and `speech.format_version` before it reads any tensor, so a file of another kind fails without reading about 1.8 GB.

### Metadata keys

| Key | Type | Value |
| --- | --- | --- |
| `general.architecture` | string | `cohere_asr_v2` |
| `speech.model_type` | string | `cohere-transcribe2` |
| `speech.format_version` | u32 | Version of this layout, currently `1`; it changes when the layout changes incompatibly. Adding `Q8_0` tensors did not change it, because a version 1 reader dequantizes every tensor to f32 and can read a q8 file |
| `speech.precision` | string | Precision of the weights: `f32` or `q8_0` (a q8 file still holds some f32 tensors, see [Tensors](#tensors)) |
| `speech.cohere_transcribe2.config_json` | string | Content of `config.json`, as is |
| `speech.cohere_transcribe2.processor_config_json` | string | Content of `processor_config.json`, as is |
| `speech.cohere_transcribe2.generation_config_json` | string | Content of `generation_config.json`, as is |
| `speech.cohere_transcribe2.tokenizer_json` | string | Content of `tokenizer.json`, as is |
