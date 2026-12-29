//! Boot: the ten variables, the pool bounds, the family check, the boot log and
//! the `Rerank` stub (K1).
//!
//! Every refusal here is the REAL binary's, run the way a pod runs it
//! (`support::Booted`, in its own mount namespace), so the order in which boot
//! reads its inputs is part of what is tested: a case that expects a refusal
//! naming one variable fails if boot dies on another first.

mod support;

use std::time::Duration;

use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;

use support::{cleartext_env, env_with, run_to_exit, Booted, MARGIN};
use yadgar_rank::model::{Family, ModelInfo, Settings};
use yadgar_rank::pb::yadgar::rank::v1::rank_service_client::RankServiceClient;
use yadgar_rank::pb::yadgar::rank::v1::{RerankDocument, RerankRequest};

/// Every variable boot requires, with no compiled-in default (ADR-0569).
const REQUIRED: [&str; 10] = [
    "RANK_MODEL_DIR",
    "RANK_MODEL_ID",
    "RANK_MODEL_FAMILY",
    "RANK_MODEL_REVISION",
    "RANK_MODEL_SHA256",
    "RANK_INFERENCE_THREADS",
    "RANK_INFERENCE_CONCURRENCY",
    "RANK_INFERENCE_BATCH_SIZE",
    "LISTEN",
    "METRICS_LISTEN",
];

/// The `Error: ` line of a refused boot.
fn refusal(vars: &[(&str, &str)]) -> String {
    let (status, output) = run_to_exit(vars);
    assert!(!status.success(), "a refused boot exits non-zero: {output}");
    output
        .lines()
        .rfind(|l| l.starts_with("Error: "))
        .unwrap_or_else(|| panic!("no `Error: ` line: {output}"))
        .to_string()
}

#[test]
fn each_required_variable_unset_or_empty_refuses_the_boot_naming_it() {
    for key in REQUIRED {
        for (how, value) in [("unset", None), ("empty", Some(""))] {
            let line = refusal(&env_with(key, value));
            // `starts_with`, not `contains`: LISTEN is a substring of
            // METRICS_LISTEN and of every LISTEN_TLS_* name.
            assert!(
                line.starts_with(&format!("Error: {key} is ")),
                "{key} {how}: {line}"
            );
        }
    }
}

#[test]
fn an_unsupported_family_is_refused_before_any_model_file_is_read() {
    let mut env = env_with("RANK_MODEL_FAMILY", Some("gpt2"));
    // A directory that does not exist: had boot read a model file first, the
    // refusal would name the path instead of the family.
    env.retain(|(k, _)| *k != "RANK_MODEL_DIR");
    env.push(("RANK_MODEL_DIR", "/nonexistent/yadgar-rank-model"));
    let line = refusal(&env);
    for word in ["gpt2", "bert", "modernbert", "RANK_MODEL_FAMILY"] {
        assert!(line.contains(word), "names {word}: {line}");
    }
    assert!(
        !line.contains("/nonexistent/yadgar-rank-model"),
        "no model file is read before the family is checked: {line}"
    );
}

#[test]
fn a_pool_size_out_of_range_is_refused_naming_the_variable() {
    for (key, value) in [
        ("RANK_INFERENCE_THREADS", "0"),
        ("RANK_INFERENCE_CONCURRENCY", "0"),
        ("RANK_INFERENCE_BATCH_SIZE", "0"),
        ("RANK_INFERENCE_BATCH_SIZE", "201"),
        ("RANK_INFERENCE_THREADS", "two"),
        ("RANK_INFERENCE_THREADS", "1025"),
        ("RANK_INFERENCE_CONCURRENCY", "1025"),
    ] {
        let line = refusal(&env_with(key, Some(value)));
        assert!(line.contains(key), "{key}={value}: {line}");
        assert!(
            line.contains(value),
            "{key}={value} names the value: {line}"
        );
    }
}

/// The bounds themselves, at the library seam: 1 and 200 are the sub-batch
/// limits (DT-1: a request carries at most 200 documents), and both are
/// accepted.
#[test]
fn the_sub_batch_bounds_are_one_and_two_hundred() {
    for (value, ok) in [("1", true), ("200", true), ("0", false), ("201", false)] {
        let env = env_with("RANK_INFERENCE_BATCH_SIZE", Some(value));
        let parsed = Settings::from_lookup(|k| {
            env.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        });
        assert_eq!(parsed.is_ok(), ok, "batch size {value}: {parsed:?}");
    }
}

/// `cleartext_env` pointed at the test model `var` names, under `family`, with
/// the digest of the files that family's loader reads.
fn env_for(var: &str, family: &'static str) -> Vec<(&'static str, &'static str)> {
    let dir = support::test_model_dir(var);
    let digest: &'static str =
        Box::leak(support::manifest_digest(&dir, support::manifest_files(family)).into_boxed_str());
    let dir: &'static str = Box::leak(dir.display().to_string().into_boxed_str());
    let mut env: Vec<_> = cleartext_env()
        .into_iter()
        .filter(|(k, _)| {
            !matches!(
                *k,
                "RANK_MODEL_DIR" | "RANK_MODEL_FAMILY" | "RANK_MODEL_SHA256"
            )
        })
        .collect();
    env.extend([
        ("RANK_MODEL_DIR", dir),
        ("RANK_MODEL_FAMILY", family),
        ("RANK_MODEL_SHA256", digest),
    ]);
    env
}

/// EACH TINY MODEL BOOTS THE REAL BINARY THROUGH ITS FAMILY'S ADAPTER, and
/// the boot log names the model id, the family, the revision and the digest.
/// Then SIGTERM drains it and it exits 0.
#[test]
fn the_boot_log_names_the_model_id_family_revision_and_digest() {
    for (var, family) in [(support::BERT, "bert"), (support::MODERNBERT, "modernbert")] {
        let env = env_for(var, family);
        let get = |k: &str| env.iter().find(|(n, _)| *n == k).unwrap().1;
        let mut booted = Booted::start(&env);
        let line = booted.wait_for_line(
            "the \"rank model loaded\" line",
            support::BOOT_DEADLINE,
            |l| l.contains("\"rank model loaded\""),
        );
        booted.wait_until_listening();
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("a JSON log line");
        let fields = &parsed["fields"];
        assert_eq!(fields["model_id"], get("RANK_MODEL_ID"), "{line}");
        assert_eq!(fields["family"], family, "{line}");
        assert_eq!(fields["revision"], get("RANK_MODEL_REVISION"), "{line}");
        assert_eq!(fields["digest"], get("RANK_MODEL_SHA256"), "{line}");
        booted.terminate();
        let status = booted.wait_for_exit("after SIGTERM", MARGIN);
        assert!(
            status.success(),
            "{family}: drains and exits zero: {status:?}"
        );
    }
}

/// THE MODERNBERT MODEL UNDER `RANK_MODEL_FAMILY=bert` REFUSES THE BOOT,
/// naming the family and the model directory.
#[test]
fn a_model_of_another_family_refuses_the_boot_naming_the_family_and_the_directory() {
    let env = env_for(support::MODERNBERT, "bert");
    let dir = env.iter().find(|(k, _)| *k == "RANK_MODEL_DIR").unwrap().1;
    let line = refusal(&env);
    assert!(line.contains("RANK_MODEL_FAMILY=bert"), "{line}");
    assert!(line.contains(dir), "names the model directory: {line}");
}

/// `Rerank` IS ROUTED, AND IT ANSWERS UNIMPLEMENTED WITH ITS OWN MESSAGE.
///
/// tonic answers UNIMPLEMENTED, with an empty message, for a method nobody
/// registered. So the code alone would pass with the service deleted from
/// `service::routes`; the message is what proves the stub is the one serving.
#[tokio::test]
async fn rerank_answers_unimplemented_from_the_registered_stub() {
    let info = ModelInfo {
        id: "test/tiny".to_string(),
        family: Family::Bert,
        revision: "abc123".to_string(),
        digest: "0".repeat(64),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_routes(yadgar_rank::service::routes(info))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut client = RankServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .expect("the loopback server accepts");
    let status = tokio::time::timeout(
        Duration::from_secs(10),
        client.rerank(RerankRequest {
            scope: None,
            query: "how does the borrow checker work".to_string(),
            documents: vec![RerankDocument {
                id: "d1".to_string(),
                text: "Rust borrowing".to_string(),
            }],
        }),
    )
    .await
    .expect("answers within 10 s")
    .expect_err("K1 serves no ranking");
    assert_eq!(status.code(), tonic::Code::Unimplemented);
    assert!(
        status.message().contains("K2"),
        "the stub's own message, not tonic's unrouted answer: {:?}",
        status.message()
    );
}

/// THE BINARY REFUSES WHAT THE CHART REFUSES: threads and permits are 1 to
/// 1024, the bound `values.schema.json` gives `inferenceThreads` and
/// `inferenceConcurrency`.
#[test]
fn the_pool_bounds_are_the_charts() {
    let schema: serde_json::Value =
        serde_json::from_str(include_str!("../chart/values.schema.json")).unwrap();
    for (key, var) in [
        ("inferenceThreads", "RANK_INFERENCE_THREADS"),
        ("inferenceConcurrency", "RANK_INFERENCE_CONCURRENCY"),
    ] {
        let max = schema["properties"][key]["maximum"]
            .as_u64()
            .unwrap_or_else(|| panic!("the schema bounds {key}"));
        assert_eq!(max, yadgar_rank::model::MAX_POOL_SIZE as u64, "{key}");
        for (value, ok) in [(max, true), (max + 1, false)] {
            let value: &'static str = Box::leak(value.to_string().into_boxed_str());
            let env = env_with(var, Some(value));
            let parsed = Settings::from_lookup(|k| {
                env.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            });
            assert_eq!(parsed.is_ok(), ok, "{var}={value}: {parsed:?}");
        }
    }
}
