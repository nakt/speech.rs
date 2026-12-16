//! Tokenizer of Cohere Transcribe 2 (decoding only).
//!
//! The tokenizer is built from the text of `tokenizer.json`. Only the lookup of token
//! strings and the decoding of token ids into text are implemented; encoding text into
//! ids is not needed because the prompt is assembled from special tokens.
//!
//! The decoding follows the `decoder` section of `tokenizer.json`:
//! `Sequence[Replace("▁", " "), ByteFallback, Fuse, Strip(" ", start 1, stop 0)]`,
//! applied after the special tokens are removed.

use std::collections::HashMap;

use serde_json::Value;
use thiserror::Error;

/// Errors of the tokenizer.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// The text is not valid JSON.
    #[error("tokenizer.json is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A required part of `tokenizer.json` is missing or has an unexpected type.
    #[error("tokenizer.json is malformed: {0}")]
    Malformed(String),
    /// A token id is outside the vocabulary.
    #[error("token id {0} is outside the vocabulary")]
    IdOutOfRange(u32),
}

/// Tokenizer built from `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    token_to_id: HashMap<String, u32>,
    /// Token string of each id, `None` for ids that no token uses.
    id_to_token: Vec<Option<String>>,
    special: Vec<bool>,
}

impl Tokenizer {
    /// Builds the tokenizer from the text of `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let root: Value = serde_json::from_str(json)?;
        let vocab = root
            .pointer("/model/vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| TokenizerError::Malformed("`model.vocab` is missing".into()))?;

        let mut entries: Vec<(String, u32, bool)> = Vec::new();
        for (token, id) in vocab {
            entries.push((token.clone(), to_id(id, token)?, false));
        }
        if let Some(added) = root.get("added_tokens") {
            let added = added.as_array().ok_or_else(|| {
                TokenizerError::Malformed("`added_tokens` is not an array".into())
            })?;
            for item in added {
                let content = item.get("content").and_then(Value::as_str).ok_or_else(|| {
                    TokenizerError::Malformed("an added token has no `content`".into())
                })?;
                let id = item.get("id").ok_or_else(|| {
                    TokenizerError::Malformed(format!("added token {content} has no `id`"))
                })?;
                let special = item
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                entries.push((content.to_string(), to_id(id, content)?, special));
            }
        }

        let len = entries.iter().map(|e| e.1 as usize + 1).max().unwrap_or(0);
        let mut token_to_id = HashMap::new();
        let mut id_to_token = vec![None; len];
        let mut special = vec![false; len];
        for (token, id, is_special) in entries {
            let i = id as usize;
            if is_special {
                special[i] = true;
            }
            // `added_tokens` come after `model.vocab` and take precedence.
            if is_special || id_to_token[i].is_none() {
                id_to_token[i] = Some(token.clone());
            }
            token_to_id.insert(token, id);
        }
        Ok(Self {
            token_to_id,
            id_to_token,
            special,
        })
    }

    /// Number of ids, that is the largest id plus one.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Looks up the id of a token string in `added_tokens` and `model.vocab`.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Decodes token ids into text, dropping special tokens.
    ///
    /// Consecutive `<0xNN>` tokens are gathered into one byte string; it is read as UTF-8,
    /// and if any byte sequence is invalid every byte of the group becomes U+FFFD.
    /// One leading space of the whole text is removed; nothing else is trimmed.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut out = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let i = id as usize;
            let token = self
                .id_to_token
                .get(i)
                .and_then(|t| t.as_deref())
                .ok_or(TokenizerError::IdOutOfRange(id))?;
            if self.special[i] {
                continue;
            }
            if let Some(byte) = parse_byte_token(token) {
                bytes.push(byte);
                continue;
            }
            flush_bytes(&mut bytes, &mut out);
            out.push_str(&token.replace('\u{2581}', " "));
        }
        flush_bytes(&mut bytes, &mut out);
        if out.starts_with(' ') {
            out.remove(0);
        }
        Ok(out)
    }
}

fn to_id(value: &Value, token: &str) -> Result<u32, TokenizerError> {
    value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| TokenizerError::Malformed(format!("the id of {token} is not an integer")))
}

/// Parses `<0xNN>` into the byte it stands for.
fn parse_byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn flush_bytes(bytes: &mut Vec<u8>, out: &mut String) {
    if bytes.is_empty() {
        return;
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => out.push_str(s),
        Err(_) => out.extend(std::iter::repeat_n('\u{FFFD}', bytes.len())),
    }
    bytes.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = r#"{
        "added_tokens": [{"id": 0, "content": "<s>", "special": true}],
        "model": {"vocab": {"<s>": 0, "▁a": 1, "<0xE3>": 2, "<0x81>": 3, "<0x82>": 4}}
    }"#;

    #[test]
    fn decodes_bytes_and_strips_one_space() {
        let t = Tokenizer::from_json(JSON).unwrap();
        assert_eq!(t.decode(&[0, 1, 2, 3, 4]).unwrap(), "a\u{3042}");
        assert_eq!(t.decode(&[2, 3]).unwrap(), "\u{FFFD}\u{FFFD}");
        assert!(matches!(
            t.decode(&[9]),
            Err(TokenizerError::IdOutOfRange(9))
        ));
    }

    #[test]
    fn rejects_missing_vocab() {
        assert!(matches!(
            Tokenizer::from_json("{}"),
            Err(TokenizerError::Malformed(_))
        ));
        assert!(matches!(
            Tokenizer::from_json("nope"),
            Err(TokenizerError::Json(_))
        ));
    }
}
