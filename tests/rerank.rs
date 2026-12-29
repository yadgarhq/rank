//! `Rerank` (K2): inference, the request bounds, ordering, truncation and the
//! sub-batches, on both tiny random-weight models, once per family.
//!
//! **STRUCTURE, NOT RELEVANCE** (ADR-1659). The tiny models have random
//! weights, so no case here asserts that `D1` outranks `D2`; that is the
//! manual parity run (`examples/parity.rs`). What is asserted is what the
//! service does with whatever scores the model gives.
//!
//! Most cases call the service in-process through `RankService::rerank`, so
//! the pool counters and the telemetry sink they read are this case's alone.
//! `rerank_is_served_over_grpc` serves the same `routes` the binary serves.

mod support;

use std::collections::HashSet;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use candle_core::{DType, Device, Tensor};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Code, Request};

use support::tiny::{self, borrowed, documents, families, request, D1, D2};
use yadgar_rank::model::{Activation, Family, Pooling, Scorer};
use yadgar_rank::pb::yadgar::common::v1::Scope;
use yadgar_rank::pb::yadgar::rank::v1::rank_service_client::RankServiceClient;
use yadgar_rank::pb::yadgar::rank::v1::rank_service_server::RankService;
use yadgar_rank::pb::yadgar::rank::v1::{RerankDocument, RerankRequest, RerankResponse};
use yadgar_rank::service::Rank;

/// Call `rank` in-process and return its answer.
async fn call(rank: &Rank, req: RerankRequest) -> Result<RerankResponse, tonic::Status> {
    rank.rerank(Request::new(req)).await.map(|r| r.into_inner())
}

/// The criterion: `Rerank(Q, [D2, D1])` lists both ids once, in descending
/// score order, and names the boot model and digest.
#[tokio::test]
async fn rerank_lists_each_id_once_in_descending_score_order_naming_the_model() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let answer = call(&rank, request(&[("D2", D2), ("D1", D1)]))
            .await
            .unwrap_or_else(|s| panic!("{family}: {s:?}"));
        let ids: Vec<&str> = answer.ranked.iter().map(|r| r.id.as_str()).collect();
        let unique: HashSet<&str> = ids.iter().copied().collect();
        assert_eq!(ids.len(), 2, "{family}: {ids:?}");
        assert_eq!(unique, HashSet::from(["D1", "D2"]), "{family}");
        assert!(
            answer.ranked[0].score >= answer.ranked[1].score,
            "{family}: descending: {:?}",
            answer.ranked
        );
        assert!(
            answer.ranked.iter().all(|r| r.score.is_finite()),
            "{family}"
        );
        assert_eq!(answer.model, rank.info().id, "{family}");
        assert_eq!(answer.checkpoint_sha256, rank.info().digest, "{family}");
        assert_eq!(answer.checkpoint_sha256.len(), 64, "{family}");
    }
}

/// The criterion: the same request twice gives the same ids, in the same
/// order, with bit-identical scores.
#[tokio::test]
async fn the_same_request_twice_gives_bit_identical_scores() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let docs = documents(20);
        let first = call(&rank, request(&borrowed(&docs))).await.unwrap();
        let second = call(&rank, request(&borrowed(&docs))).await.unwrap();
        let bits = |a: &RerankResponse| -> Vec<(String, u64)> {
            a.ranked
                .iter()
                .map(|r| (r.id.clone(), r.score.to_bits()))
                .collect()
        };
        assert_eq!(bits(&first), bits(&second), "{family}");
    }
}

/// The criterion: two documents with equal text and ids `b` and `a` — `a`
/// comes first (ties by id).
#[tokio::test]
async fn equal_scores_are_ordered_by_id() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let answer = call(&rank, request(&[("b", D1), ("a", D1)])).await.unwrap();
        assert_eq!(
            answer.ranked[0].score.to_bits(),
            answer.ranked[1].score.to_bits(),
            "{family}: equal text gives an equal score"
        );
        let ids: Vec<&str> = answer.ranked.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["a", "b"], "{family}");
    }
}

/// The criterion: an empty query, no documents, 201 documents, a document
/// with empty text, or two documents with one id answer `INVALID_ARGUMENT`,
/// and no inference runs.
#[tokio::test]
async fn a_request_out_of_bounds_is_invalid_and_runs_no_inference() {
    let too_many = documents(201);
    let cases: Vec<(&str, RerankRequest)> = vec![
        ("an empty query", {
            let mut r = request(&[("D1", D1)]);
            r.query = String::new();
            r
        }),
        ("no documents", request(&[])),
        ("201 documents", request(&borrowed(&too_many))),
        (
            "a document with empty text",
            request(&[("D1", D1), ("D2", "")]),
        ),
        (
            "two documents with one id",
            request(&[("D1", D1), ("D1", D2)]),
        ),
        ("no scope", {
            let mut r = request(&[("D1", D1)]);
            r.scope = None;
            r
        }),
    ];
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        for (what, req) in &cases {
            let status = call(&rank, req.clone())
                .await
                .expect_err(&format!("{family}: {what} must be refused"));
            assert_eq!(
                status.code(),
                Code::InvalidArgument,
                "{family}: {what}: {status:?}"
            );
            assert!(!status.message().is_empty(), "{family}: {what} says why");
        }
        assert_eq!(
            rank.pool().stats().forward_passes,
            0,
            "{family}: a refused request runs no inference"
        );
    }
}

/// The criterion: a request with no `Scope` answers `INVALID_ARGUMENT`,
/// naming it.
#[tokio::test]
async fn a_request_with_no_scope_is_invalid_naming_it() {
    let rank = tiny::rank(support::BERT, Family::Bert, 2, 1, 8);
    let mut req = request(&[("D1", D1)]);
    req.scope = None;
    let status = call(&rank, req).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("scope"), "{status:?}");
}

/// The criterion: 200 documents give 200 entries; and, with sub-batch 8,
/// 25 forward passes, none above 8 pairs.
#[tokio::test]
async fn two_hundred_documents_give_two_hundred_entries_in_25_passes() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let docs = documents(200);
        let answer = call(&rank, request(&borrowed(&docs))).await.unwrap();
        assert_eq!(answer.ranked.len(), 200, "{family}");
        let ids: HashSet<&str> = answer.ranked.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids.len(), 200, "{family}: each id once");
        let stats = rank.pool().stats();
        assert_eq!(stats.forward_passes, 25, "{family}");
        assert_eq!(stats.max_pairs_per_pass, 8, "{family}");
    }
}

/// The criterion (DT-1): sub-batch 8 over 50 documents runs 7 passes of at
/// most 8 pairs, and its scores equal sub-batch 50's within 1e-4.
#[tokio::test]
async fn sub_batches_of_eight_match_one_batch_of_fifty() {
    for (var, family) in families() {
        let docs = documents(50);
        let by_eight = tiny::rank(var, family, 2, 1, 8);
        let by_fifty = tiny::rank(var, family, 2, 1, 50);
        let eight = call(&by_eight, request(&borrowed(&docs))).await.unwrap();
        let fifty = call(&by_fifty, request(&borrowed(&docs))).await.unwrap();
        let stats = by_eight.pool().stats();
        assert_eq!(stats.forward_passes, 7, "{family}");
        assert_eq!(stats.max_pairs_per_pass, 8, "{family}");
        assert_eq!(by_fifty.pool().stats().forward_passes, 1, "{family}");
        assert_eq!(by_fifty.pool().stats().max_pairs_per_pass, 50, "{family}");
        for entry in &eight.ranked {
            let other = fifty.ranked.iter().find(|r| r.id == entry.id).unwrap();
            assert!(
                (entry.score - other.score).abs() <= 1e-4,
                "{family} {}: {} against {}",
                entry.id,
                entry.score,
                other.score
            );
        }
    }
}

/// `truncated` IS THE DOCUMENT'S (rank.proto: "the text exceeded the
/// model's sequence limit and rank cut it"; the plan: "the response marks the
/// ids it truncated"). A long query with a short document cuts only the
/// query, so the short document is not marked; a long document beside the
/// same long query is. Decided under ADR-1804 (rank#17 review).
#[tokio::test]
async fn a_cut_query_does_not_mark_a_short_document_truncated() {
    let long: Vec<String> = (0..2_000).map(|i| format!("word{}", i % 97)).collect();
    let long = long.join(" ");
    let short = "one two three four five six seven eight nine ten";
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let mut req = request(&[("short", short), ("long", &long)]);
        req.query = long.clone();
        let answer = call(&rank, req).await.unwrap();
        let truncated = |id: &str| answer.ranked.iter().find(|r| r.id == id).unwrap().truncated;
        assert!(!truncated("short"), "{family}: only the query was cut");
        assert!(truncated("long"), "{family}: the long document was cut");
    }
}

/// The criterion: a document of 10,000 words is `truncated`, one of 10 words
/// is not.
#[tokio::test]
async fn a_long_document_is_marked_truncated_and_a_short_one_is_not() {
    let long: Vec<String> = (0..10_000).map(|i| format!("word{}", i % 97)).collect();
    let long = long.join(" ");
    let short = "one two three four five six seven eight nine ten";
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let answer = call(&rank, request(&[("long", &long), ("short", short)]))
            .await
            .unwrap();
        let truncated = |id: &str| answer.ranked.iter().find(|r| r.id == id).unwrap().truncated;
        assert!(truncated("long"), "{family}");
        assert!(!truncated("short"), "{family}");
    }
}

/// A sink that keeps every record line, for the thread that installs it.
#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl yadgar_telemetry::record::Sink for Lines {
    fn write_record(&self, line: &str) -> io::Result<()> {
        self.0.lock().unwrap().push(line.to_string());
        Ok(())
    }
}

/// The criterion: a `Scope.request_id` of 300 ASCII characters reaches the
/// call record as `yadgar_telemetry::request_id::capped` of it.
///
/// A CURRENT-THREAD RUNTIME, because the sink is thread-local and the record
/// is written where the handler runs.
#[tokio::test(flavor = "current_thread")]
async fn the_call_record_carries_the_capped_request_id() {
    for (var, family) in families() {
        let lines = Arc::new(Lines::default());
        let _guard = yadgar_telemetry::record::set_sink(lines.clone());
        let rank = tiny::rank(var, family, 2, 1, 8);
        let id = "r".repeat(300);
        let mut req = request(&[("D1", D1)]);
        req.scope = Some(Scope {
            request_id: id.clone(),
            ..Default::default()
        });
        call(&rank, req).await.unwrap();
        let lines = lines.0.lock().unwrap();
        let record: serde_json::Value = serde_json::from_str(
            lines
                .iter()
                .find(|l| l.contains("\"Rerank\""))
                .unwrap_or_else(|| panic!("{family}: no Rerank record: {lines:?}")),
        )
        .unwrap();
        let capped = yadgar_telemetry::request_id::capped(&id);
        assert_ne!(capped, id, "300 characters are over the cap");
        assert_eq!(record["request_id"], capped.as_ref(), "{family}: {record}");
        assert_eq!(record["outcome"], "OK", "{family}: {record}");
    }
}

/// The criterion's other half: no local copy of `capped` exists in the crate.
#[test]
fn no_source_file_defines_its_own_capped() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut stack = vec![src];
    let mut seen = 0;
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                seen += 1;
                let text = std::fs::read_to_string(&path).unwrap();
                for needle in ["fn capped", "CUT_MARKER", "fn cap_request_id"] {
                    assert!(
                        !text.contains(needle),
                        "{} holds `{needle}`: the cap is yadgar_telemetry::request_id::capped, \
                         written once (ledger 1255)",
                        path.display()
                    );
                }
            }
        }
    }
    assert!(seen >= 5, "a walk that found nothing would pass");
}

/// `Rerank` IS SERVED by the routes the binary serves: a real answer over
/// gRPC, for each family.
#[tokio::test]
async fn rerank_is_served_over_grpc() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(
            tonic::transport::Server::builder()
                .add_routes(yadgar_rank::service::routes(rank))
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        let mut client = RankServiceClient::connect(format!("http://127.0.0.1:{port}"))
            .await
            .unwrap();
        let answer = tokio::time::timeout(
            Duration::from_secs(30),
            client.rerank(request(&[("D2", D2), ("D1", D1)])),
        )
        .await
        .expect("answers within 30 s")
        .unwrap_or_else(|s| panic!("{family}: {s:?}"))
        .into_inner();
        assert_eq!(answer.ranked.len(), 2, "{family}");
        assert_eq!(answer.model, format!("test/tiny-{family}"));
    }
}

/// THE MODERNBERT HEAD IS RUN AS SENTENCE-TRANSFORMERS RUNS IT (#1386 item 4).
///
/// The score is recomputed here from the head's own weights, with the two
/// constants written in this test and not read from the crate: the layer
/// norm's epsilon is `torch.nn.LayerNorm`'s default, 1e-5, and `GELU` is
/// torch's exact (erf) form. The pooled input is scaled so that each choice
/// matters: small, so the norm's variance is near 1e-5 and a different epsilon
/// moves the score; then large, so tanh-GELU and erf-GELU differ.
#[test]
fn the_modernbert_head_uses_eps_1e_5_and_exact_gelu() {
    let model = tiny::load(support::MODERNBERT, Family::ModernBert);
    let Scorer::ModernBert { head, .. } = model.scorer() else {
        panic!("the modernbert adapter");
    };
    assert_eq!(head.dense.activation, Activation::Gelu);
    assert_eq!(head.score.activation, Activation::Identity);
    let hidden = head.dense.linear.weight().dim(1).unwrap();
    for scale in [2e-3_f32, 1e-2, 40.0] {
        let pooled: Vec<f32> = (0..hidden)
            .map(|i| scale * (((i * 37) % 11) as f32 - 5.0) / 5.0)
            .collect();
        let input = Tensor::from_vec(pooled.clone(), (1, hidden), &Device::Cpu).unwrap();
        let ours = head.score_pooled(&input).unwrap().to_vec1::<f32>().unwrap()[0];
        let reference = reference_head(head, &pooled);
        let gap = (f64::from(ours) - reference).abs();
        assert!(
            gap <= 1e-5 * reference.abs().max(1e-3),
            "scale {scale}: crate {ours} against reference {reference} (gap {gap})"
        );
    }
}

/// The ModernBERT head in f64, from its weights: dense, exact GELU, layer
/// norm with eps 1e-5, score.
fn reference_head(head: &yadgar_rank::model::ModernBertHead, pooled: &[f32]) -> f64 {
    let matrix =
        |t: &Tensor| -> Vec<Vec<f64>> { t.to_dtype(DType::F64).unwrap().to_vec2::<f64>().unwrap() };
    let vector =
        |t: &Tensor| -> Vec<f64> { t.to_dtype(DType::F64).unwrap().to_vec1::<f64>().unwrap() };
    let x: Vec<f64> = pooled.iter().map(|&v| f64::from(v)).collect();
    let w1 = matrix(head.dense.linear.weight());
    let mut h: Vec<f64> = w1
        .iter()
        .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum())
        .collect();
    if let Some(b) = head.dense.linear.bias() {
        for (v, b) in h.iter_mut().zip(vector(b)) {
            *v += b;
        }
    }
    let h: Vec<f64> = h
        .iter()
        .map(|&v| 0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2)))
        .collect();
    let n = h.len() as f64;
    let mean = h.iter().sum::<f64>() / n;
    let var = h.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let gamma = vector(head.norm.weight());
    let beta = vector(head.norm.bias().expect("the head's norm has a bias"));
    let normed: Vec<f64> = h
        .iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * gamma[i] + beta[i])
        .collect();
    let w2 = matrix(head.score.linear.weight());
    let mut s: f64 = w2[0].iter().zip(&normed).map(|(a, b)| a * b).sum();
    if let Some(b) = head.score.linear.bias() {
        s += vector(b)[0];
    }
    s
}

/// erf by its Maclaurin series, summed to f64 precision for |x| ≤ 6, and ±1
/// past that.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    let mut term = x;
    let mut sum = x;
    let mut n = 0.0;
    loop {
        n += 1.0;
        term *= -x * x / n;
        let add = term / (2.0 * n + 1.0);
        sum += add;
        if add.abs() < 1e-17 * sum.abs().max(1e-300) {
            break;
        }
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

/// THE POOLING THE HEAD STATES IS THE POOLING THAT RUNS. CLS pooling ignores
/// every token after the first; mean pooling over the same hidden states, with
/// the pad positions masked, is their masked average.
#[test]
fn the_pooling_follows_the_mode_and_masks_the_padding() {
    let model = tiny::load(support::MODERNBERT, Family::ModernBert);
    let Scorer::ModernBert { head, .. } = model.scorer() else {
        panic!("the modernbert adapter");
    };
    assert_eq!(head.pooling, Pooling::Cls);
    let hidden = Tensor::arange(0f32, 24., &Device::Cpu)
        .unwrap()
        .reshape((2, 3, 4))
        .unwrap();
    let mask = Tensor::new(&[[1u32, 1, 1], [1, 1, 0]], &Device::Cpu).unwrap();
    let cls = Pooling::Cls.apply(&hidden, &mask).unwrap();
    assert_eq!(
        cls.to_vec2::<f32>().unwrap(),
        hidden
            .narrow(1, 0, 1)
            .unwrap()
            .squeeze(1)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
    );
    let mean = Pooling::Mean
        .apply(&hidden, &mask)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(mean[0], [4.0, 5.0, 6.0, 7.0], "all three tokens");
    assert_eq!(
        mean[1],
        [14.0, 15.0, 16.0, 17.0],
        "the pad token is not averaged"
    );
}

/// The documents of a request arrive in the answer whatever their order in
/// the request: the same set reversed gives the same score per id.
#[tokio::test]
async fn a_score_does_not_depend_on_the_documents_position() {
    for (var, family) in families() {
        let rank = tiny::rank(var, family, 2, 1, 8);
        let docs: Vec<RerankDocument> = documents(8)
            .into_iter()
            .map(|(id, text)| RerankDocument { id, text })
            .collect();
        let mut req = request(&[]);
        req.documents = docs.clone();
        let forward = call(&rank, req.clone()).await.unwrap();
        req.documents.reverse();
        let backward = call(&rank, req).await.unwrap();
        for entry in &forward.ranked {
            let other = backward.ranked.iter().find(|r| r.id == entry.id).unwrap();
            assert!(
                (entry.score - other.score).abs() <= 1e-4,
                "{family} {}",
                entry.id
            );
        }
    }
}
