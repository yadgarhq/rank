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

/// The most tokens a pair is given, whatever the model's own limit.
///
/// The engine scores with `max_length` 512 (F4), and DT-1 sized the pod's
/// memory at it. A model may state more (`max_position_embeddings`): a
/// ModernBERT checkpoint can carry thousands, and a pair of that length costs
/// far past the measured peak. So the limit is the model's own or this,
/// whichever is lower. It bounds a length, and names no model (ADR-1820).
/// It is a contract bound tied to DT-1's memory sizing, not a knob: a value an
/// operator could raise would raise the peak past the pod's limit, so it is
/// not configuration under ADR-0569. Decided under ADR-1804 (K2).
pub const MAX_PAIR_TOKENS: usize = 512;

/// A loaded model: its description, its tokenizer and its scorer.
#[derive(Debug)]
pub struct Model {
    info: ModelInfo,
    tokenizer: tokenizers::Tokenizer,
    scorer: Scorer,
    max_tokens: usize,
    pad_id: u32,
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

    /// The most tokens of one (query, document) pair, special tokens
    /// included: the model's `max_position_embeddings`, at most
    /// [`MAX_PAIR_TOKENS`].
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The token id a sub-batch is padded with: `config.json`'s
    /// `pad_token_id`. Padding is masked, so it only fills the shape.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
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
         (ADR-1658, ADR-1820). The digest is over the files the {MODEL_FAMILY}={family} \
         loader reads, so if the family is wrong, the manifest differs too: check \
         `model.family` as well as `model.digest`",
        dir.display()
    )]
    Digest {
        dir: PathBuf,
        family: Family,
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
            family: settings.family,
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

    let whole = |key: &str| {
        config
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| LoadError::Invalid {
                path: files.path("config.json"),
                reason: format!("it states no whole-number {key}"),
            })
    };
    let positions = whole("max_position_embeddings")?;
    let max_tokens = usize::try_from(positions)
        .unwrap_or(usize::MAX)
        .min(MAX_PAIR_TOKENS);
    let pad_id = u32::try_from(whole("pad_token_id")?).map_err(|_| LoadError::Invalid {
        path: files.path("config.json"),
        reason: "its pad_token_id is not a token id".to_string(),
    })?;
    let tokenizer = tokenizer(&files, max_tokens)?;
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
        max_tokens,
        pad_id,
    })
}

/// The model's tokenizer, set to cut a pair longest-first at `max_tokens`
/// and to pad nothing (`infer` pads each sub-batch). Whatever truncation or
/// padding `tokenizer.json` states is replaced, so the limit is the one
/// [`Model::max_tokens`] reports.
fn tokenizer(files: &ModelFiles, max_tokens: usize) -> Result<tokenizers::Tokenizer, LoadError> {
    use tokenizers::{TruncationDirection, TruncationParams, TruncationStrategy};
    let invalid = |reason: String| LoadError::Invalid {
        path: files.path("tokenizer.json"),
        reason,
    };
    let mut tokenizer = tokenizers::Tokenizer::from_bytes(files.get("tokenizer.json"))
        .map_err(|e| invalid(e.to_string()))?;
    tokenizer
        .with_truncation(Some(TruncationParams {
            direction: TruncationDirection::Right,
            max_length: max_tokens,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
        }))
        .map_err(|e| invalid(format!("truncation at {max_tokens} tokens is refused: {e}")))?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
}
