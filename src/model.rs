//! The one model this process serves, loaded at boot (K1).
//!
//! **THE MODEL IS A CHART VALUE, NEVER A CODE CONSTANT (ADR-1820).** The chart
//! names it (`model.id`, `family`, `revision`, `digest`), the pod pulls its OCI
//! artifact by digest onto a read-only volume at `RANK_MODEL_DIR` before this
//! process starts, and boot:
//!
//! 1. reads the eight settings, refusing a bad family or pool size before any
//!    file is read ([`settings`]);
//! 2. reads every file the loader uses and recomputes the manifest digest,
//!    refusing a mismatch naming the directory and both digests ([`files`]);
//! 3. checks `config.json`'s `model_type` against the family, so a model is
//!    never fed to the wrong adapter;
//! 4. builds the tokenizer, the family's encoder and its cross-encoder head
//!    ([`adapter`]), refusing a head that cannot give one score per pair.
//!
//! The model is on a local volume when the process starts, so it is not a lazy
//! dependency: every failure here refuses the boot.

mod adapter;
mod files;
mod settings;

use serde_json::Value;

pub use adapter::{Activation, BertHead, Dense, ModernBertHead, Pooling, Scorer};
pub use files::{manifest_files, ModelFiles};
pub use settings::{
    Family, Settings, SettingsError, INFERENCE_BATCH_SIZE, INFERENCE_CONCURRENCY,
    INFERENCE_THREADS, MAX_BATCH_SIZE, MAX_POOL_SIZE, MODEL_DIR, MODEL_FAMILY, MODEL_ID,
    MODEL_REVISION, MODEL_SHA256, VARIABLES,
};

use std::path::PathBuf;

/// What boot knows about the loaded model: what the boot log names and what
/// a `Rerank` response reports (`model`, `checkpoint_sha256`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub family: Family,
    pub revision: String,
    /// The manifest digest, lowercase hex.
    pub digest: String,
}

/// A loaded model: its description, its tokenizer and its scorer.
#[derive(Debug)]
pub struct Model {
    info: ModelInfo,
    tokenizer: tokenizers::Tokenizer,
    scorer: Scorer,
}

impl Model {
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn scorer(&self) -> &Scorer {
        &self.scorer
    }
}

/// Why the model was refused. Each names the path or the values involved.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(
        "{MODEL_DIR}={} cannot be used: {reason}. The pod mounts the model artifact there \
         before rank starts (ADR-1820); without it there is nothing to serve.",
        dir.display()
    )]
    Directory { dir: PathBuf, reason: String },
    #[error("the model file {} cannot be read: {reason}", path.display())]
    File { path: PathBuf, reason: String },
    #[error(
        "the model in {} has manifest digest {actual}, but {MODEL_SHA256} states {stated}. \
         Refusing to serve a model other than the one the chart names in `model.digest` \
         (ADR-1658, ADR-1820)",
        dir.display()
    )]
    Digest {
        dir: PathBuf,
        stated: String,
        actual: String,
    },
    #[error(
        "{MODEL_FAMILY}={family}, but {}/config.json states model_type {model_type}: the \
         model in that directory is not a {family} model. Set `model.family` to the \
         model's family (bert or modernbert)",
        dir.display()
    )]
    Family {
        dir: PathBuf,
        family: Family,
        model_type: String,
    },
    #[error("the model file {} is refused: {reason}", path.display())]
    Invalid { path: PathBuf, reason: String },
}

/// Load the model `settings` names.
pub fn load(settings: &Settings) -> Result<Model, LoadError> {
    let mut files = ModelFiles::read(&settings.dir, settings.family)?;
    let actual = files.digest();
    if actual != settings.sha256 {
        return Err(LoadError::Digest {
            dir: settings.dir.clone(),
            stated: settings.sha256.clone(),
            actual,
        });
    }

    let config = adapter::json(&files, "config.json")?;
    let model_type = config.get("model_type").and_then(Value::as_str);
    if model_type != Some(settings.family.as_str()) {
        return Err(LoadError::Family {
            dir: settings.dir.clone(),
            family: settings.family,
            model_type: model_type.map_or_else(|| "(none)".to_string(), |t| format!("{t:?}")),
        });
    }

    let tokenizer =
        tokenizers::Tokenizer::from_bytes(files.get("tokenizer.json")).map_err(|e| {
            LoadError::Invalid {
                path: files.path("tokenizer.json"),
                reason: e.to_string(),
            }
        })?;
    let scorer = adapter::load(settings.family, &mut files, config)?;

    Ok(Model {
        info: ModelInfo {
            id: settings.id.clone(),
            family: settings.family,
            revision: settings.revision.clone(),
            digest: actual,
        },
        tokenizer,
        scorer,
    })
}
