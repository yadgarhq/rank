//! K3, at the BINARY: `main` and boot wire the cache they parsed into `Rank`
//! and into the ADR-0523 watch set.
//!
//! Every case in `tests/cache.rs` builds `Rank` in-process, so none of them
//! notices a boot that parses an enabled cache and then serves a disabled one
//! (`Arc::new(ScoreCache::disabled())` in `src/boot.rs`), or a `main` that
//! hands `rotate::watch_set` a disabled one. These two cases close that gap
//! (yaadgaar 1401). The real binary runs through `support::Booted`, the way a
//! pod runs it.
//!
//! **NOT A SKIP.** `YADGAR_TEST_VALKEY` unset is a failure (ADR-0650).

mod support;

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tonic::Request;
use yadgar_cache::{Cache, CacheSettings, KeyBuilder, Kind, Namespace, ValkeyConfig};
use yadgar_rank::pb::yadgar::rank::v1::rank_service_client::RankServiceClient;

use support::tiny::{self, Q};
use support::{
    cleartext_env, manifest_digest, test_model_dir, Booted, BERT, BERT_FILES, BOOT_DEADLINE,
};

fn valkey() -> String {
    let Ok(addr) = std::env::var("YADGAR_TEST_VALKEY") else {
        panic!("YADGAR_TEST_VALKEY is not set: these tests need a plaintext Valkey (host:port)");
    };
    addr
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// `cleartext_env` with each of `overrides` replacing or adding its variable.
fn env(overrides: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut vars: Vec<_> = cleartext_env()
        .into_iter()
        .filter(|(k, _)| overrides.iter().all(|(o, _)| o != k))
        .collect();
    vars.extend_from_slice(overrides);
    vars
}

/// A loopback port free a moment ago: the boot log names the configured
/// address, not the bound one, so the case picks the port itself.
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.local_addr().expect("addr").port()
}

/// The `watching` count on the "rank listening" line of a boot with `vars`.
fn watching(vars: &[(&str, &str)]) -> u64 {
    let mut booted = Booted::start(vars);
    let line = booted.wait_for_line("the \"rank listening\" line", BOOT_DEADLINE, |l| {
        l.contains("\"rank listening\"")
    });
    let parsed: serde_json::Value = serde_json::from_str(&line).expect("a JSON log line");
    parsed["fields"]["watching"]
        .as_u64()
        .unwrap_or_else(|| panic!("no watching count: {line}"))
}

/// THE BINARY SERVES FROM THE CACHE IT PARSED. Booted with the cache enabled
/// against the live Valkey, it answers a text seeded under the plan's key with
/// the seeded score, which no model gives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_binary_serves_a_seeded_score_from_the_enabled_cache() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let text = format!("k3boot{nanos}x{} borrow checker", std::process::id());
    let digest = manifest_digest(&test_model_dir(BERT), &BERT_FILES);

    let seed_vars = [
        ("SEED_CACHE_ENABLED", "1".to_owned()),
        ("SEED_CACHE_TTL_SECONDS", "300".to_owned()),
        ("SEED_CACHE_MAX_ENTRY_BYTES", "256".to_owned()),
        ("SEED_CACHE_TIMEOUT_MS", "1000".to_owned()),
        ("YADGAR_VALKEY_ADDR", valkey()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ];
    let lookup = |name: &str| {
        seed_vars
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    };
    let ns = Namespace::new("rank").expect("ns");
    let key = KeyBuilder::new(&ns, &Kind::new("score").expect("kind"))
        .part(digest.as_bytes())
        .part(Q.as_bytes())
        .part(text.as_bytes())
        .finish();
    let seeder = Cache::new(
        ns,
        CacheSettings::from_lookup("SEED", &lookup).expect("settings"),
        ValkeyConfig::from_lookup(&lookup).expect("hop"),
    );
    tokio::time::timeout(Duration::from_secs(10), seeder.ready())
        .await
        .expect("the seeding cache connects");
    // The payload `src/cache.rs` pins: the f32 big-endian, then `truncated`.
    let mut payload = 1234.5f32.to_be_bytes().to_vec();
    payload.push(0);
    assert_eq!(seeder.put(key, payload).await.ok, 1, "the seed landed");

    let port = free_port();
    let vars = env(&[
        ("LISTEN", leak(format!("127.0.0.1:{port}"))),
        ("RANK_CACHE_ENABLED", "1"),
        ("RANK_CACHE_TIMEOUT_MS", "400"),
        ("YADGAR_VALKEY_ADDR", leak(valkey())),
        ("VALKEY_TLS_ENABLED", "0"),
    ]);
    let mut booted = Booted::start(&vars);
    booted.wait_until_listening();
    let mut client = RankServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .expect("the booted binary accepts");

    // The binary's warm-up dials in the background; a call before it has a
    // connection is a miss and computes. Retry until the hit, within 10 s.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let mut req = Request::new(tiny::request(&[("D1", text.as_str())]));
        req.metadata_mut()
            .insert("grpc-timeout", "5S".parse().expect("metadata"));
        let answer = client.rerank(req).await.expect("reranks").into_inner();
        if answer.ranked[0].score == 1234.5 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the binary never served the seeded score: it does not use the cache it parsed"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    booted.terminate();
    let status = booted.wait_for_exit("after SIGTERM", support::MARGIN);
    assert!(status.success(), "drains and exits zero: {status:?}");
}

/// THE BINARY WATCHES THE FILES ITS CACHE HOP READ. An enabled cache with a
/// password file adds that file to the watch set the boot log counts. (A TLS
/// hop adds its CA, leaf and key the same way, `tests/assembly.rs`.) Nothing
/// listens at the address: the warm-up's dials fail and nothing waits.
#[test]
fn the_binary_watches_the_password_file_of_an_enabled_cache() {
    let dir = std::env::temp_dir().join(format!("rank-cache-boot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let file = dir.join("password");
    std::fs::write(&file, "s3cret\n").expect("password file");
    let password = leak(file.display().to_string());

    let disabled = watching(&cleartext_env());
    let enabled = watching(&env(&[
        ("RANK_CACHE_ENABLED", "1"),
        ("YADGAR_VALKEY_ADDR", "127.0.0.1:1"),
        ("VALKEY_TLS_ENABLED", "0"),
        ("YADGAR_VALKEY_PASSWORD_FILE", password),
    ]));
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(enabled, disabled + 1, "the password file is watched");
}
