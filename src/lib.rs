//! `rank` — the rank module: one cross-encoder model, loaded at boot and
//! served over `yadgar.rank.v1` (ADR-1653).
//!
//! **It holds no store, and calls no other module (D4, F8).** There is no sqlx
//! and no `yadgar-store` in this crate's dependency tree, and no upstream: what
//! it serves is computed from the model alone, and the model arrives on a
//! read-only volume, pulled by digest before the process starts (ADR-1820).

#![forbid(unsafe_code)]

pub mod cache;
pub mod infer;
pub mod model;
pub mod pool;
pub mod rotate;
pub mod serve;
pub mod service;

/// The generated `yadgar.rank.v1` service and the `yadgar.common.v1` `Scope`
/// its request carries (`build.rs`, D70).
pub mod pb {
    pub mod yadgar {
        pub mod common {
            pub mod v1 {
                tonic::include_proto!("yadgar.common.v1");
            }
        }
        pub mod rank {
            /// **THE LINT IS ALLOWED FOR THE GENERATED FILE AND FOR NOTHING
            /// ELSE**, as `yadgarhq/task` allows it for its own packages: prost
            /// re-emits a wrapped proto comment line with a single leading
            /// space, which clippy reads as a lazy doc continuation.
            #[allow(clippy::doc_lazy_continuation)]
            pub mod v1 {
                tonic::include_proto!("yadgar.rank.v1");
            }
        }
    }
}
