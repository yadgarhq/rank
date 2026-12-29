//! K3: with Valkey unreachable, `Rerank` logs one warning per 60 s at most
//! (D77, ADR-1661), and the warning carries no query, document or key.
//!
//! ITS OWN BINARY, because a log capture is process-wide: every `rank` cache
//! warns under the one namespace `rank`, so a case in `tests/cache.rs` that
//! faults on purpose would land in this count.
//!
//! **THE READS ARE COUNTED TOO.** The library's warm-up warns on its own when
//! it cannot dial, so one warning alone would pass on a `rank` that never
//! read its cache. The `yadgar_rank_cache_lookups_total{result="error"}`
//! count says each call DID read, and faulted.

mod support;

use std::io::Write;
use std::sync::{Arc, Mutex, PoisonError};

use metrics_util::debugging::{DebugValue, DebuggingRecorder};
use tonic::Request;

use support::tiny::{self, D1, Q};
use support::BERT;
use yadgar_rank::cache::ScoreCache;
use yadgar_rank::model::Family;
use yadgar_rank::pb::yadgar::rank::v1::rank_service_server::RankService;

struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn fifty_calls_with_valkey_unreachable_log_one_warning_and_no_text() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    tracing_subscriber::fmt()
        .with_writer(move || Sink(Arc::clone(&sink)))
        .with_ansi(false)
        .init();
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    recorder.install().expect("one recorder per test binary");

    let closed = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr").to_string()
    };
    let vars = [
        ("RANK_CACHE_ENABLED", "1"),
        ("RANK_CACHE_TTL_SECONDS", "3600"),
        ("RANK_CACHE_MAX_ENTRY_BYTES", "256"),
        ("RANK_CACHE_TIMEOUT_MS", "25"),
        ("YADGAR_VALKEY_ADDR", closed.as_str()),
        ("VALKEY_TLS_ENABLED", "0"),
    ];
    let cache = ScoreCache::from_lookup(&|name| {
        vars.iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_owned())
    })
    .expect("settings");
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 8, Arc::new(cache));

    let text = format!("k3logsecret {D1}");
    for _ in 0..50 {
        let answer = rank
            .rerank(Request::new(tiny::request(&[("D1", text.as_str())])))
            .await
            .expect("Rerank answers with Valkey unreachable");
        assert_eq!(answer.get_ref().ranked.len(), 1);
    }

    let faulted: u64 = snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .filter(|(key, ..)| {
            key.key().name() == "yadgar_rank_cache_lookups_total"
                && key
                    .key()
                    .labels()
                    .any(|l| l.key() == "result" && l.value() == "error")
        })
        .map(|(.., value)| match value {
            DebugValue::Counter(n) => n,
            other => panic!("not a counter: {other:?}"),
        })
        .sum();
    assert_eq!(
        faulted, 50,
        "each call read the cache once, and the read faulted"
    );

    let bytes = lines.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let warnings: Vec<String> = String::from_utf8_lossy(&bytes)
        .lines()
        .filter(|l| l.contains("WARN") && l.contains("rank"))
        .map(str::to_owned)
        .collect();
    assert_eq!(warnings.len(), 1, "{warnings:#?}");
    for secret in ["k3logsecret", Q, "yc1:rank:score:"] {
        assert!(
            !warnings[0].contains(secret),
            "{secret:?} leaked: {}",
            warnings[0]
        );
    }
}
