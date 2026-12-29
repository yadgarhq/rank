//! The tiny test models as `Rerank` serves them (K2): loaded through the
//! crate, behind a pool, with the fixture texts of the plan.
//!
//! Each case that uses this runs once per family (the plan, K2: "The `cargo
//! test` criteria run on both tiny random-weight models (K1), once per
//! family"), so they assert structure, never relevance.

use std::sync::Arc;

use yadgar_rank::cache::ScoreCache;
use yadgar_rank::model::{self, Family, Model, Settings};
use yadgar_rank::pb::yadgar::common::v1::Scope;
use yadgar_rank::pb::yadgar::rank::v1::{RerankDocument, RerankRequest};
use yadgar_rank::pool::Pool;
use yadgar_rank::service::Rank;

use super::{manifest_digest, manifest_files, test_model_dir, BERT, MODERNBERT};

/// The plan's fixture query `Q`.
pub const Q: &str = "how does the borrow checker work";
/// `D1`, a passage about Rust borrowing.
pub const D1: &str = "Rust's borrow checker enforces that a value has either one mutable \
     reference or any number of shared references at a time, and that no reference \
     outlives the value it points to.";
/// `D2`, a passage about the Python GIL.
pub const D2: &str = "CPython's global interpreter lock lets only one thread execute Python \
     bytecode at a time, so CPU-bound threads do not run in parallel.";

/// Both tiny models: the variable naming each, and its family.
pub fn families() -> [(&'static str, Family); 2] {
    [(BERT, Family::Bert), (MODERNBERT, Family::ModernBert)]
}

/// The settings a deployment renders for the tiny model `var` names.
pub fn settings(
    var: &str,
    family: Family,
    threads: usize,
    concurrency: usize,
    batch: usize,
) -> Settings {
    let dir = test_model_dir(var);
    let digest = manifest_digest(&dir, manifest_files(family.as_str()));
    let vars = [
        ("RANK_MODEL_DIR", dir.display().to_string()),
        ("RANK_MODEL_ID", format!("test/tiny-{family}")),
        ("RANK_MODEL_FAMILY", family.to_string()),
        ("RANK_MODEL_REVISION", "abc123".to_string()),
        ("RANK_MODEL_SHA256", digest),
        ("RANK_INFERENCE_THREADS", threads.to_string()),
        ("RANK_INFERENCE_CONCURRENCY", concurrency.to_string()),
        ("RANK_INFERENCE_BATCH_SIZE", batch.to_string()),
    ];
    Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
        .expect("a complete configuration")
}

/// The tiny model `var` names, loaded.
pub fn load(var: &str, family: Family) -> Model {
    model::load(&settings(var, family, 2, 1, 8))
        .unwrap_or_else(|e| panic!("{var} must load as {family}: {e}"))
}

/// A `Rank` over the tiny model, with its own pool, so its counters are this
/// case's alone.
pub fn rank(var: &str, family: Family, threads: usize, concurrency: usize, batch: usize) -> Rank {
    cached(
        var,
        family,
        threads,
        concurrency,
        batch,
        Arc::new(ScoreCache::disabled()),
    )
}

/// [`rank`] in front of `cache` (K3).
pub fn cached(
    var: &str,
    family: Family,
    threads: usize,
    concurrency: usize,
    batch: usize,
    cache: Arc<ScoreCache>,
) -> Rank {
    let settings = settings(var, family, threads, concurrency, batch);
    let model = model::load(&settings).unwrap_or_else(|e| panic!("{var}: {e}"));
    let pool = Pool::new(settings.threads, settings.concurrency).expect("a pool");
    Rank::new(Arc::new(model), pool, settings.batch_size, cache)
}

/// A scope, as `recall` sends one.
pub fn scope() -> Option<Scope> {
    Some(Scope {
        request_id: "req-1".to_string(),
        ..Default::default()
    })
}

/// A request for `Q` over `(id, text)` documents.
pub fn request(documents: &[(&str, &str)]) -> RerankRequest {
    RerankRequest {
        scope: scope(),
        query: Q.to_string(),
        documents: documents
            .iter()
            .map(|(id, text)| RerankDocument {
                id: id.to_string(),
                text: text.to_string(),
            })
            .collect(),
    }
}

/// `n` distinct short documents, `d000`..: each a different number of words,
/// so no two share a score by construction.
pub fn documents(n: usize) -> Vec<(String, String)> {
    (0..n)
        .map(|i| {
            let words: Vec<String> = (0..(5 + i % 23))
                .map(|w| format!("word{}", (i * 7 + w) % 97))
                .collect();
            (format!("d{i:03}"), words.join(" "))
        })
        .collect()
}

/// `documents` as borrowed pairs, for [`request`].
pub fn borrowed(documents: &[(String, String)]) -> Vec<(&str, &str)> {
    documents
        .iter()
        .map(|(i, t)| (i.as_str(), t.as_str()))
        .collect()
}
