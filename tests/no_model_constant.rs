//! NO MODEL ID IS A CODE CONSTANT (ADR-1820). The model comes from the chart
//! value `model` and reaches boot as `RANK_MODEL_*`; a model swap is a values
//! change. So no source file names a candidate model (`ettin`, `MiniLM`,
//! `bge`), case-insensitive: not even in a comment, where a name is one edit
//! away from becoming a default.
//!
//! **MATCHED AS A WORD, NOT AS A RAW SUBSTRING.** `ettin` is a substring of
//! `setting` and of `forgetting`, both ordinary words in `src/`, so a raw
//! substring scan refuses the crate for English. Each source file is split into
//! words (on every non-alphanumeric character, and again at each lower-to-upper
//! camel-case step), and a word that STARTS with `ettin` or `bge`, or that
//! contains `minilm` anywhere, is a finding. So `Ettin`, `ettin_head`,
//! `loadEttin`, `EttinHead`, `bge-small` and `all-MiniLM-L6` are all found,
//! and `settings` and `forgetting` are not. `the_word_match_finds_every_spelling`
//! holds the matcher to both lists.

use std::path::{Path, PathBuf};

/// Every word in `text`: alphanumeric runs, each also split at camel-case
/// steps. Both the run and its parts are returned, lowercase.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for run in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if run.is_empty() {
            continue;
        }
        out.push(run.to_lowercase());
        let mut part = String::new();
        let mut previous_lower = false;
        for c in run.chars() {
            if c.is_ascii_uppercase() && previous_lower && !part.is_empty() {
                out.push(std::mem::take(&mut part).to_lowercase());
            }
            previous_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
            part.push(c);
        }
        out.push(part.to_lowercase());
    }
    out
}

/// The model name `text` contains, if any.
fn names_a_model(text: &str) -> Option<String> {
    words(text)
        .into_iter()
        .find(|w| w.starts_with("ettin") || w.starts_with("bge") || w.contains("minilm"))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_source_file_names_a_model() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    assert!(
        files.len() >= 5,
        "a walk that found nothing would pass: {files:?}"
    );
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        if let Some(word) = names_a_model(&text) {
            panic!(
                "{} names a model (`{word}`): a model is a chart value, never a code \
                 constant (ADR-1820)",
                file.display()
            );
        }
    }
}

#[test]
fn the_word_match_finds_every_spelling() {
    for found in [
        "Ettin",
        "the ettin head",
        "ettin_head",
        "loadEttin",
        "EttinHead",
        "ettin-reranker-32m",
        "bge-small-en",
        "BGE",
        "all-MiniLM-L6-v2",
        "MINILM",
        "minilm_v2",
    ] {
        assert!(names_a_model(found).is_some(), "{found} must be found");
    }
    for clean in [
        "model::Settings",
        "forgetting",
        "settings",
        "abridge",
        "letting in",
    ] {
        assert_eq!(names_a_model(clean), None, "{clean} names no model");
    }
}
