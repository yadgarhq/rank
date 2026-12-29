//! The model's files, read once, and their manifest digest (ADR-1658's
//! digest half, kept by ADR-1820).
//!
//! **EVERY FILE THE LOADER READS IS READ HERE, AND ONLY HERE.** The adapters
//! parse the bytes this module returns and never open a path themselves, so
//! the digest covers exactly what the model was built from: a file the loader
//! read but the digest skipped cannot exist.
//!
//! THE MANIFEST, as the plan defines it (Design, Rank): one line
//! `<sha256 of the file>  <path relative to the model directory>` per file,
//! sorted by path, joined with `\n` (no newline after the last), and the
//! digest is the SHA-256 of that text in lowercase hex. It is the
//! `checkpoint_sha256` the responses carry and the D17 `model_checkpoint_hash`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::{Family, LoadError};

/// The files the BERT loader reads, sorted: the encoder and its classifier
/// head share one weights file.
const BERT_FILES: [&str; 3] = ["config.json", "model.safetensors", "tokenizer.json"];

/// The files the ModernBERT loader reads, sorted: the base, then the pooling
/// module and the three head modules a sentence-transformers cross-encoder
/// carries, each in its own directory (F6).
const MODERNBERT_FILES: [&str; 10] = [
    "1_Pooling/config.json",
    "2_Dense/config.json",
    "2_Dense/model.safetensors",
    "3_LayerNorm/config.json",
    "3_LayerNorm/model.safetensors",
    "4_Dense/config.json",
    "4_Dense/model.safetensors",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
];

/// The files `family`'s loader reads, relative to the model directory, sorted
/// as the digest sorts them.
pub fn manifest_files(family: Family) -> &'static [&'static str] {
    match family {
        Family::Bert => &BERT_FILES,
        Family::ModernBert => &MODERNBERT_FILES,
    }
}

/// The bytes of every manifest file, by relative path.
pub struct ModelFiles {
    dir: PathBuf,
    bytes: BTreeMap<&'static str, Vec<u8>>,
}

impl ModelFiles {
    /// Read every file `family`'s loader uses under `dir`, refusing a missing
    /// directory or file by its path.
    pub fn read(dir: &Path, family: Family) -> Result<Self, LoadError> {
        match std::fs::metadata(dir) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                return Err(LoadError::Directory {
                    dir: dir.to_path_buf(),
                    reason: "it is not a directory".to_string(),
                })
            }
            Err(e) => {
                return Err(LoadError::Directory {
                    dir: dir.to_path_buf(),
                    reason: e.to_string(),
                })
            }
        }
        let mut bytes = BTreeMap::new();
        for &name in manifest_files(family) {
            let path = dir.join(name);
            // ADR-0523-UNWATCHED: the model is an OCI artifact pulled by digest onto a read-only volume before the process starts (ADR-1820); it cannot change under a running pod, and a new model is a new rollout.
            let read = std::fs::read(&path);
            let content = read.map_err(|e| LoadError::File {
                path: path.clone(),
                reason: e.to_string(),
            })?;
            bytes.insert(name, content);
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            bytes,
        })
    }

    /// The directory the files were read from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The bytes of `name`, one of [`manifest_files`].
    pub fn get(&self, name: &str) -> &[u8] {
        self.bytes.get(name).map_or(&[], Vec::as_slice)
    }

    /// Take the bytes of `name` out, for a parser that wants them owned.
    pub fn take(&mut self, name: &str) -> Vec<u8> {
        self.bytes.remove(name).unwrap_or_default()
    }

    /// The path of `name` under the model directory, for a refusal.
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// The manifest digest of the files as read.
    pub fn digest(&self) -> String {
        let lines: Vec<String> = self
            .bytes
            .iter()
            .map(|(name, bytes)| format!("{}  {name}", hex(&Sha256::digest(bytes))))
            .collect();
        hex(&Sha256::digest(lines.join("\n").as_bytes()))
    }
}

/// Lowercase hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_manifest_files_are_sorted_as_the_digest_sorts_them() {
        for family in [Family::Bert, Family::ModernBert] {
            let mut sorted = manifest_files(family).to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, manifest_files(family), "{family}");
        }
    }

    #[test]
    fn hex_is_lowercase_and_two_digits_a_byte() {
        assert_eq!(hex(&[0x00, 0x0f, 0xab]), "000fab");
    }
}
