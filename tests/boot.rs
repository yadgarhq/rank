//! Boot: the ten variables, the four cache variables (K3), the pool bounds, the family check, the boot log
//! (K1) and the empty model directory (K2).
//!
//! Every refusal here is the REAL binary's, run the way a pod runs it
//! (`support::Booted`, in its own mount namespace), so the order in which boot
//! reads its inputs is part of what is tested: a case that expects a refusal
//! naming one variable fails if boot dies on another first.

mod support;

use support::{cleartext_env, env_with, run_to_exit, Booted, MARGIN};
use yadgar_rank::model::Settings;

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

/// The score cache's four variables (K3), required with no default whether
/// the cache is enabled or not. The library names the variable first, as
/// `<NAME>: <why>`.
#[test]
fn each_cache_variable_unset_refuses_the_boot_naming_it() {
    for key in [
        "RANK_CACHE_ENABLED",
        "RANK_CACHE_TTL_SECONDS",
        "RANK_CACHE_MAX_ENTRY_BYTES",
        "RANK_CACHE_TIMEOUT_MS",
    ] {
        let line = refusal(&env_with(key, None));
        assert!(
            line.starts_with(&format!("Error: {key}: ")),
            "{key}: {line}"
        );
    }
}

/// An enabled cache with no hop configured is a deployment mistake, refused
/// at boot by name (the cache plan: "Configuration mistake: refuse boot").
#[test]
fn an_enabled_cache_with_no_valkey_address_refuses_the_boot() {
    let line = refusal(&env_with("RANK_CACHE_ENABLED", Some("1")));
    assert!(line.starts_with("Error: YADGAR_VALKEY_ADDR: "), "{line}");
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

/// AN EMPTY MODEL DIRECTORY REFUSES THE BOOT OF THE REAL BINARY (K2; O-R10,
/// #1369 variant A2: an image volume over a non-image artifact mounts empty,
/// with no error). The refusal names the first manifest file by path, and the
/// process never reaches its listener, so `Rerank` is never served.
#[test]
fn an_empty_model_directory_refuses_the_boot_before_the_listener() {
    let empty =
        std::env::temp_dir().join(format!("yadgar-rank-empty-model-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let dir: &'static str = Box::leak(empty.display().to_string().into_boxed_str());
    let (status, output) = run_to_exit(&env_with("RANK_MODEL_DIR", Some(dir)));
    let _ = std::fs::remove_dir(&empty);
    assert!(!status.success(), "{output}");
    let first = empty.join("config.json").display().to_string();
    assert!(output.contains(&first), "names {first}: {output}");
    assert!(
        !output.contains("rank listening"),
        "no listener opens: {output}"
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
