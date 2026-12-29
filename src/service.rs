//! `yadgar.rank.v1.RankService`, as stage K1 serves it: routed, recorded,
//! and answering `UNIMPLEMENTED` (K2 serves the reranking).
//!
//! **THE STUB IS REGISTERED, NOT ABSENT.** tonic answers `UNIMPLEMENTED` with
//! an empty message for a method nobody registered, so an absent service and
//! this stub would share a status code. The message below is the difference,
//! and `tests/boot.rs` asserts it: a deleted `add_service` turns that case red.

use tonic::service::Routes;
use tonic::{Request, Response, Status};
use yadgar_telemetry::grpc::status_name;
use yadgar_telemetry::observe::{Call, Outcome};
use yadgar_telemetry::pb::yadgar::telemetry::v1::Kind;

use crate::model::ModelInfo;
use crate::pb::yadgar::common::v1::Scope;
use crate::pb::yadgar::rank::v1::rank_service_server::{RankService, RankServiceServer};
use crate::pb::yadgar::rank::v1::{RerankRequest, RerankResponse};

/// The service label on every call record (D67).
pub const SERVICE: &str = "rank";

/// What `Rerank` answers until K2.
pub const NOT_YET: &str = "Rerank is not served yet: stage K2 adds inference. This \
     process has loaded its model and checked its digest (K1)";

/// The `RankService` implementation. It holds what boot loaded, so K2 adds
/// inference without changing how `main` builds it.
#[derive(Debug, Clone)]
pub struct Rank {
    info: ModelInfo,
}

impl Rank {
    pub fn new(info: ModelInfo) -> Self {
        Self { info }
    }

    /// The model this service was booted with.
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

/// The telemetry scope of a request. `rank` reads no record, so the scope is
/// for the call record only (`request_id`, D67).
fn tel_scope(scope: Option<&Scope>) -> yadgar_telemetry::observe::Scope {
    yadgar_telemetry::observe::Scope {
        request_id: scope.map(|s| s.request_id.clone()).unwrap_or_default(),
        instance_id: scope.map(|s| s.instance_id.clone()).unwrap_or_default(),
        user_id: scope.map(|s| s.user_id.clone()).unwrap_or_default(),
        project_id: scope.map(|s| s.project_id.clone()).unwrap_or_default(),
    }
}

#[tonic::async_trait]
impl RankService for Rank {
    async fn rerank(
        &self,
        request: Request<RerankRequest>,
    ) -> Result<Response<RerankResponse>, Status> {
        let req = request.into_inner();
        let call = Call::start(SERVICE, "Rerank", Kind::Read, tel_scope(req.scope.as_ref()));
        call.run(
            async { Err(Status::unimplemented(NOT_YET)) },
            |_: &Response<RerankResponse>| Outcome::default(),
            status_name,
        )
        .await
    }
}

/// The routes `main` serves: `RankService`, backed by the loaded model.
pub fn routes(info: ModelInfo) -> Routes {
    Routes::new(RankServiceServer::new(Rank::new(info)))
}
