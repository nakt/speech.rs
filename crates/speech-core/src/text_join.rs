//! Joins the texts of the chunks of a long audio into one text.
//!
//! Follows `CohereAsrV2Processor.decode` of transformers: every text is stripped, empty texts
//! are dropped, and the rest is joined with no separator for `ja` and `zh` (and for an
//! unspecified language that is mostly Han or kana) or with one space otherwise.

use crate::unicode_letters::LETTER_RANGES;

/// Ranges (both ends included) of `_is_chinese_or_japanese_char` of the official processor.
const CJK_RANGES: [(u32, u32); 11] = [
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF66, 0xFF9F),
];

/// Whether Python's `str.strip()` removes the character.
///
/// This is `char::is_whitespace` plus U+001C to U+001F, which Rust does not treat as white space.
fn is_py_whitespace(c: char) -> bool {
    c.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&c)
}

/// Strips white space from both ends of the text as Python's `str.strip()` does.
///
/// Rust's `str::trim` keeps U+001C to U+001F, which Python removes.
pub fn strip_py_whitespace(text: &str) -> &str {
    text.trim_matches(is_py_whitespace)
}

/// Whether the Unicode general category of the character starts with `L` (Unicode 15.0).
fn is_letter(c: char) -> bool {
    let cp = c as u32;
    LETTER_RANGES
        .binary_search_by(|&(first, last)| {
            if last < cp {
                std::cmp::Ordering::Less
            } else if first > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    CJK_RANGES
        .iter()
        .any(|&(first, last)| first <= cp && cp <= last)
}

/// Whether more than half of the letters are Han or kana.
fn is_mostly_cjk(text: &str) -> bool {
    let (mut letters, mut cjk) = (0usize, 0usize);
    for c in text.chars().filter(|&c| is_letter(c)) {
        letters += 1;
        if is_cjk(c) {
            cjk += 1;
        }
    }
    2 * cjk > letters
}

/// Joins the texts of the chunks into one text.
///
/// `language` is the language code of the prompt (`None` when no language is specified).
/// The code is not validated. The same result is returned whether or not the texts are
/// already stripped.
pub fn join_chunk_texts<S: AsRef<str>>(texts: &[S], language: Option<&str>) -> String {
    let stripped: Vec<&str> = texts
        .iter()
        .map(|t| strip_py_whitespace(t.as_ref()))
        .filter(|t| !t.is_empty())
        .collect();
    let no_space = match language {
        Some(lang) => lang == "ja" || lang == "zh",
        None => is_mostly_cjk(&stripped.concat()),
    };
    stripped.join(if no_space { "" } else { " " })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode_letters::LETTER_RANGES;

    #[test]
    fn letter_ranges_are_ascending_and_disjoint() {
        for &(first, last) in LETTER_RANGES {
            assert!(first <= last);
        }
        for w in LETTER_RANGES.windows(2) {
            assert!(w[0].1 < w[1].0, "{:?} then {:?}", w[0], w[1]);
        }
    }

    #[test]
    fn letter_classification_edges() {
        assert!(is_letter('a'));
        assert!(is_letter('ー'));
        assert!(!is_letter('・'));
        assert!(!is_letter('\u{064E}'));
        assert!(!is_letter(' '));
    }

    #[test]
    fn strips_python_whitespace() {
        assert_eq!(
            join_chunk_texts(&["\u{1C}a\u{3000}", "\u{A0}b\u{1F}"], Some("en")),
            "a b"
        );
    }

    #[test]
    fn strip_py_whitespace_removes_both_ends_only() {
        assert_eq!(strip_py_whitespace("\u{1C} a b\u{1F}\u{3000}"), "a b");
        assert_eq!(strip_py_whitespace(" \u{1D}\n"), "");
    }

    #[test]
    fn no_letters_joins_with_space() {
        assert_eq!(join_chunk_texts(&["1", "2"], None), "1 2");
    }
}
