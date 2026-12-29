//! `yadgar.rank.v1.RankService` (K2): the request bounds, the caller's
//! deadline, and the reranking.
//!
//! **EVERY REFUSAL IS DECIDED BEFORE A PERMIT IS ASKED FOR.** An absent
//! `Scope`, an empty query, no documents or more than 200, a document with
//! empty text, or two documents with one id answer INVALID_ARGUMENT, and no
//! inference runs. A request that finds no permit before its deadline answers
//! DEADLINE_EXCEEDED and runs none either, and a request with no deadline
//! that finds no permit free at once answers the same (`pool.rs`, #1392).
//!
//! **A CACHED PAIR RUNS NO INFERENCE (K3, ADR-1661).** Each pair is looked
//! up in the D17 score cache first, in one read bounded by the cache timeout
//! and the caller's deadline. Only the misses are scored, and their scores are
//! stored without the answer waiting. A request whose every pair is cached
//! asks for no permit. A cache fault is a miss: it never fails the request.
//!
//! **THE ORDER IS THE SCORE'S, THEN THE ID'S.** Descending score; equal
//! scores by id, ascending, so one request always gets one order.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use prost::Message;
use tonic::service::Routes;
use tonic::{Request, Response, Status};
use yadgar_cache::Key;
use yadgar_telemetry::grpc::status_name;
use yadgar_telemetry::observe::{Call, Outcome};
use yadgar_telemetry::pb::yadgar::telemetry::v1::Kind;

use crate::cache::ScoreCache;
use crate::infer::{self, InferError, Scored};
use crate::model::{Model, ModelInfo};
use crate::pb::yadgar::common::v1::Scope;
use crate::pb::yadgar::rank::v1::rank_service_server::{RankService, RankServiceServer};
use crate::pb::yadgar::rank::v1::{RankedDocument, RerankRequest, RerankResponse};
use crate::pool::{grpc_timeout, Pool, Refused};

/// The service label on every call record (D67).
pub const SERVICE: &str = "rank";

/// The most documents one request may carry (the proto's 1..200; `recall`
/// refuses to boot past it, R2).
pub const MAX_DOCUMENTS: usize = 200;

/// How long before the caller's deadline the handler gives up.
///
/// tonic's server cancels a call at its `grpc-timeout` with CANCELLED, on a
/// timer armed BEFORE this handler runs. A wait that ended at the deadline
/// itself would race that timer and lose, and the caller would read CANCELLED
/// where the contract says DEADLINE_EXCEEDED. Giving up this much earlier lets
/// the refusal leave first. The same reserve as embed's (embed#18). Decided
/// under ADR-1804.
pub const ANSWER_RESERVE: Duration = Duration::from_millis(50);

/// The `RankService` implementation: the model boot loaded, the pool its
/// inference runs on, and the sub-batch size (DT-1).
#[derive(Debug, Clone)]
pub struct Rank {
    model: Arc<Model>,
    pool: Pool,
    batch_size: usize,
    cache: Arc<ScoreCache>,
}

impl Rank {
    pub fn new(model: Arc<Model>, pool: Pool, batch_size: usize, cache: Arc<ScoreCache>) -> Self {
        Self {
            model,
            pool,
            batch_size,
            cache,
        }
    }

    /// The model this service was booted with.
    pub fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    /// The pool its inference runs on.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }
}

/// The telemetry scope of a request. `rank` reads no record, so the scope is
/// for the call record only (`request_id`, D67); the telemetry crate caps it.
fn tel_scope(scope: Option<&Scope>) -> yadgar_telemetry::observe::Scope {
    yadgar_telemetry::observe::Scope {
        request_id: scope.map(|s| s.request_id.clone()).unwrap_or_default(),
        instance_id: scope.map(|s| s.instance_id.clone()).unwrap_or_default(),
        user_id: scope.map(|s| s.user_id.clone()).unwrap_or_default(),
        project_id: scope.map(|s| s.project_id.clone()).unwrap_or_default(),
    }
}

/// The INVALID_ARGUMENT that refuses `req`, if any.
fn validate(req: &RerankRequest) -> Result<(), Status> {
    if req.scope.is_none() {
        return Err(Status::invalid_argument(
            "scope is required: a RerankRequest with no Scope is refused",
        ));
    }
    if req.query.is_empty() {
        return Err(Status::invalid_argument("query is empty"));
    }
    let count = req.documents.len();
    if count == 0 || count > MAX_DOCUMENTS {
        return Err(Status::invalid_argument(format!(
            "{count} documents: a request carries 1 to {MAX_DOCUMENTS}"
        )));
    }
    if let Some(i) = req.documents.iter().position(|d| d.text.is_empty()) {
        return Err(Status::invalid_argument(format!(
            "document {i} (id {:?}) has empty text",
            req.documents[i].id
        )));
    }
    let mut seen = HashSet::with_capacity(count);
    if let Some(d) = req.documents.iter().find(|d| !seen.insert(d.id.as_str())) {
        return Err(Status::invalid_argument(format!(
            "the id {:?} is sent twice: ids are unique within a request",
            d.id
        )));
    }
    Ok(())
}

/// The DEADLINE_EXCEEDED a late request answers.
fn expired() -> Status {
    Status::deadline_exceeded(
        "the caller's deadline passed before the rerank finished: no inference permit \
         was free in time (with no deadline, none was free at once), or the inference \
         ran past it",
    )
}

impl Rank {
    /// The answer to a valid request: each pair's score from the cache when
    /// it holds one, from the model when it does not (K3), in the score's
    /// order.
    async fn answer(
        &self,
        deadline: Option<tokio::time::Instant>,
        req: RerankRequest,
    ) -> Result<Response<RerankResponse>, Status> {
        validate(&req)?;
        let RerankRequest {
            query, documents, ..
        } = req;
        let info = self.model.info();
        let keys: Vec<Key> = documents
            .iter()
            .map(|d| self.cache.key(&info.digest, &query, &d.text))
            .collect();
        // ONE READ FOR EVERY PAIR, BEFORE A PERMIT IS ASKED FOR. It is
        // bounded by the cache timeout and by the caller's deadline, whichever
        // comes first; with no deadline, by the timeout alone (#1392). A
        // fault is a miss: the pair is computed (ADR-1661).
        let mut scores = self
            .cache
            .lookup(&keys, deadline.map(tokio::time::Instant::into_std))
            .await;
        let missing: Vec<usize> = (0..scores.len()).filter(|&i| scores[i].is_none()).collect();
        // EVERY PAIR CACHED, NO PERMIT: a request that needs no inference does
        // not wait for, or get refused by, a saturated pool.
        if !missing.is_empty() {
            let texts = missing.iter().map(|&i| documents[i].text.clone()).collect();
            let computed = self.infer(deadline, query, texts).await?;
            // Stored on a spawned task: the answer does not wait for the write.
            let _write = self.cache.store(
                missing
                    .iter()
                    .zip(&computed)
                    .map(|(&i, &scored)| (keys[i].clone(), scored))
                    .collect(),
            );
            for (i, scored) in missing.into_iter().zip(computed) {
                scores[i] = Some(scored);
            }
        }
        let mut ranked: Vec<RankedDocument> = documents
            .into_iter()
            .zip(scores)
            .filter_map(|(d, s)| {
                s.map(|s| RankedDocument {
                    id: d.id,
                    score: f64::from(s.score),
                    truncated: s.truncated,
                })
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        Ok(Response::new(RerankResponse {
            ranked,
            model: info.id.clone(),
            checkpoint_sha256: info.digest.clone(),
        }))
    }

    /// Scores `texts` against `query` on the pool, within the deadline.
    async fn infer(
        &self,
        deadline: Option<tokio::time::Instant>,
        query: String,
        texts: Vec<String>,
    ) -> Result<Vec<Scored>, Status> {
        let permit = self.pool.acquire(deadline).await.map_err(|e| match e {
            Refused::Expired => expired(),
            Refused::Closed => Status::internal("the inference permits are closed"),
        })?;
        let model = self.model.clone();
        let batch_size = self.batch_size;
        let job_deadline = deadline.map(tokio::time::Instant::into_std);
        let job = self.pool.run(permit, move |probe| {
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            infer::score(&model, &query, &texts, batch_size, job_deadline, probe)
        });
        let joined = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, job)
                .await
                .map_err(|_| expired())?,
            None => job.await,
        };
        joined
            .map_err(|e| Status::internal(format!("the inference job failed: {e}")))?
            .map_err(|e| match e {
                InferError::Expired => expired(),
                InferError::Tokenize(_) | InferError::Model(_) => Status::internal(e.to_string()),
            })
    }
}

#[tonic::async_trait]
impl RankService for Rank {
    async fn rerank(
        &self,
        request: Request<RerankRequest>,
    ) -> Result<Response<RerankResponse>, Status> {
        // The deadline is read FIRST, so the reserve is measured from as near
        // tonic's own timer as this handler can get.
        let deadline = grpc_timeout(request.metadata())
            .map(|timeout| tokio::time::Instant::now() + timeout.saturating_sub(ANSWER_RESERVE));
        let req = request.into_inner();
        let call = Call::start(SERVICE, "Rerank", Kind::Read, tel_scope(req.scope.as_ref()));
        call.run(
            self.answer(deadline, req),
            |response: &Response<RerankResponse>| Outcome {
                status: "OK",
                encoded_bytes: Some(response.get_ref().encoded_len() as u64),
                rows: u32::try_from(response.get_ref().ranked.len()).unwrap_or(u32::MAX),
                ..Default::default()
            },
            status_name,
        )
        .await
    }
}

/// The routes `main` serves: `RankService`, backed by the loaded model.
pub fn routes(rank: Rank) -> Routes {
    Routes::new(RankServiceServer::new(rank))
}
