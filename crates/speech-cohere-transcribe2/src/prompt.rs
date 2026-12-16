//! Decoder prompt of Cohere Transcribe 2.
//!
//! The prompt has six tokens: the decoder start token, `<|startofcontext|>`,
//! `<|startoftranscript|>`, `<|pnc|>`, the transcript mode and the language.
//! Ids are looked up in the tokenizer by token string.

use std::str::FromStr;

use thiserror::Error;

use crate::tokenizer::Tokenizer;

/// Errors while building the prompt.
#[derive(Debug, Error)]
pub enum PromptError {
    /// The language code is not one of the 14 supported languages.
    #[error("unsupported language code {0:?}")]
    UnsupportedLanguage(String),
    /// The transcript mode is neither `verbatim` nor `clean`.
    #[error("unsupported transcript mode {0:?}")]
    UnsupportedMode(String),
    /// The tokenizer has no token with this string.
    #[error("token {0} is not in the tokenizer")]
    MissingToken(String),
}

/// Transcript mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptMode {
    /// Keeps fillers and repetitions.
    #[default]
    Verbatim,
    /// Removes fillers and repetitions.
    Clean,
}

impl TranscriptMode {
    /// Name used in the token `<|{name}|>`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Clean => "clean",
        }
    }
}

impl FromStr for TranscriptMode {
    type Err = PromptError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "verbatim" => Ok(Self::Verbatim),
            "clean" => Ok(Self::Clean),
            _ => Err(PromptError::UnsupportedMode(s.to_string())),
        }
    }
}

/// The 14 supported languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Ar,
    De,
    El,
    En,
    Es,
    Fr,
    It,
    Ja,
    Ko,
    Nl,
    Pl,
    Pt,
    Vi,
    Zh,
}

impl Language {
    /// Builds a language from its ISO 639-1 code such as `ja`.
    pub fn from_code(code: &str) -> Result<Self, PromptError> {
        Ok(match code {
            "ar" => Self::Ar,
            "de" => Self::De,
            "el" => Self::El,
            "en" => Self::En,
            "es" => Self::Es,
            "fr" => Self::Fr,
            "it" => Self::It,
            "ja" => Self::Ja,
            "ko" => Self::Ko,
            "nl" => Self::Nl,
            "pl" => Self::Pl,
            "pt" => Self::Pt,
            "vi" => Self::Vi,
            "zh" => Self::Zh,
            _ => return Err(PromptError::UnsupportedLanguage(code.to_string())),
        })
    }

    /// ISO 639-1 code.
    pub fn code(self) -> &'static str {
        match self {
            Self::Ar => "ar",
            Self::De => "de",
            Self::El => "el",
            Self::En => "en",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::It => "it",
            Self::Ja => "ja",
            Self::Ko => "ko",
            Self::Nl => "nl",
            Self::Pl => "pl",
            Self::Pt => "pt",
            Self::Vi => "vi",
            Self::Zh => "zh",
        }
    }
}

impl FromStr for Language {
    type Err = PromptError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_code(s)
    }
}

fn lookup(tokenizer: &Tokenizer, token: &str) -> Result<u32, PromptError> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| PromptError::MissingToken(token.to_string()))
}

/// Builds the six prompt ids. `language` is `None` when the model should detect it.
pub fn build_prompt(
    tokenizer: &Tokenizer,
    decoder_start_token_id: u32,
    language: Option<Language>,
    mode: TranscriptMode,
) -> Result<[u32; 6], PromptError> {
    let language_token = match language {
        Some(l) => format!("<|{}|>", l.code()),
        None => "<|unklang|>".to_string(),
    };
    Ok([
        decoder_start_token_id,
        lookup(tokenizer, "<|startofcontext|>")?,
        lookup(tokenizer, "<|startoftranscript|>")?,
        lookup(tokenizer, "<|pnc|>")?,
        lookup(tokenizer, &format!("<|{}|>", mode.as_str()))?,
        lookup(tokenizer, &language_token)?,
    ])
}
