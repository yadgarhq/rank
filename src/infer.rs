//! Cross-encoder scoring (K2): each (query, document) pair through the
//! model, in sub-batches.
//!
//! **SUB-BATCHES BOUND THE PEAK MEMORY (DT-1).** A request of up to 200
//! documents is scored `batch_size` pairs at a time, one sub-batch after the
//! other, each padded to its own longest pair. The peak then depends on the
//! sub-batch size and not on the document count. The deadline is checked
//! before each sub-batch, so a request whose caller has gone stops within one
//! sub-batch and frees its permit.
//!
//! **TRUNCATION IS THE PAIR'S, LONGEST FIRST**, as sentence-transformers'
//! `CrossEncoder` tokenizes: when a pair passes the model's sequence limit,
//! the longer of the two texts loses tokens first. `truncated` is the
//! DOCUMENT's (rank.proto: "the text exceeded the model's sequence limit and
//! rank cut it"): it is set when the document's tokens in the pair are fewer
//! than the document's own, so a pair that cut only the query is not marked
//! (decided under ADR-1804). The tokenizer is configured at load (`model.rs`), so
//! nothing a `tokenizer.json` states about truncation or padding applies.
//!
//! **SCORES ARE RAW LOGITS**, one per pair, comparable within one checkpoint.

use std::time::Instant;

use candle_core::{Device, Tensor};

use crate::model::Model;
use crate::pool::Probe;

/// One pair's result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scored {
    /// The model's raw score.
    pub score: f32,
    /// The pair passed the model's sequence limit and was cut.
    pub truncated: bool,
}

/// Why scoring stopped.
#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("the caller's deadline passed between sub-batches")]
    Expired,
    #[error("a pair could not be tokenized: {0}")]
    Tokenize(String),
    #[error("the forward pass failed: {0}")]
    Model(String),
}

/// Score `query` against each of `documents`, in sub-batches of at most
/// `batch_size` pairs, stopping when `deadline` has passed before a
/// sub-batch. The results are in `documents`' order.
pub fn score(
    model: &Model,
    query: &str,
    documents: &[&str],
    batch_size: usize,
    deadline: Option<Instant>,
    probe: &Probe,
) -> Result<Vec<Scored>, InferError> {
    let mut out = Vec::with_capacity(documents.len());
    for chunk in documents.chunks(batch_size.max(1)) {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(InferError::Expired);
        }
        out.extend(sub_batch(model, query, chunk)?);
        probe.forward_pass(chunk.len());
    }
    Ok(out)
}

/// Whether the pair `encoding` holds fewer of `document`'s tokens than the
/// document alone has: its tokens in the pair carry sequence id 1, special
/// tokens none. The document alone is tokenized with no special tokens; the
/// tokenizer's own cut applies to it too, but at the whole limit, which is
/// more than the pair leaves it, so a cut document still counts short.
fn document_cut(
    model: &Model,
    encoding: &tokenizers::Encoding,
    document: &str,
) -> Result<bool, InferError> {
    if encoding.get_overflowing().is_empty() {
        return Ok(false);
    }
    let in_pair = encoding
        .get_sequence_ids()
        .iter()
        .filter(|s| **s == Some(1))
        .count();
    let alone = model
        .tokenizer()
        .encode(document, false)
        .map_err(|e| InferError::Tokenize(e.to_string()))?
        .len();
    Ok(in_pair < alone)
}

/// One forward pass over `documents`, padded to the longest pair.
fn sub_batch(model: &Model, query: &str, documents: &[&str]) -> Result<Vec<Scored>, InferError> {
    let encodings = documents
        .iter()
        .map(|d| model.tokenizer().encode((query, *d), true))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| InferError::Tokenize(e.to_string()))?;
    let width = encodings.iter().map(|e| e.len()).max().unwrap_or(0);
    let rows = encodings.len();
    let mut ids = Vec::with_capacity(rows * width);
    let mut types = Vec::with_capacity(rows * width);
    let mut mask = Vec::with_capacity(rows * width);
    for e in &encodings {
        let pad = width - e.len();
        ids.extend_from_slice(e.get_ids());
        ids.extend(std::iter::repeat_n(model.pad_id(), pad));
        types.extend_from_slice(e.get_type_ids());
        types.extend(std::iter::repeat_n(0, pad));
        mask.extend(std::iter::repeat_n(1u32, e.len()));
        mask.extend(std::iter::repeat_n(0u32, pad));
    }
    let tensor = |v: Vec<u32>| {
        Tensor::from_vec(v, (rows, width), &Device::Cpu)
            .map_err(|e| InferError::Model(e.to_string()))
    };
    let scores = model
        .scorer()
        .forward(&tensor(ids)?, &tensor(types)?, &tensor(mask)?)
        .and_then(|s| s.to_vec1::<f32>())
        .map_err(|e| InferError::Model(e.to_string()))?;
    scores
        .into_iter()
        .zip(&encodings)
        .zip(documents)
        .map(|((score, e), d)| {
            Ok(Scored {
                score,
                truncated: document_cut(model, e, d)?,
            })
        })
        .collect::<Result<Vec<_>, InferError>>()
}
