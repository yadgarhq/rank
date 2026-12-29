//! K3: the D17 compute cache, against a LIVE Valkey (as gateway's and
//! yadgar-cache's suites run), on both tiny models.
//!
//! **NOT A SKIP.** `YADGAR_TEST_VALKEY` (`host:port`, plaintext) is set by the
//! shared CI workflow; unset is a failure, because a cache test that cannot
//! reach a server has measured nothing (ADR-0650).
//!
//! **THE EXPECTATIONS ARE BUILT OUTSIDE THE CRATE.** A key is built here with
//! the library's `KeyBuilder` from the plan's parts (the checkpoint digest, the
//! query, the text), and a seeded entry is a payload encoded here from the
//! format `src/cache.rs` pins. A crate that keyed or encoded anything else
//! would miss every seeded entry, and the cases below would go red.
//!
//! **EVERY RUN WRITES FRESH TEXT.** Each document carries a nonce, so a rerun
//! against the same server never finds an earlier run's entry.

mod support;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use redis::AsyncCommands;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tonic::{Code, Request};

use support::tiny::{self, families, D1, Q};
use support::{BERT, MODERNBERT};
use yadgar_cache::{Cache, CacheSettings, Key, KeyBuilder, Kind, Namespace, ValkeyConfig};
use yadgar_rank::cache::ScoreCache;
use yadgar_rank::model::Family;
use yadgar_rank::pb::yadgar::rank::v1::rank_service_server::RankService;
use yadgar_rank::pb::yadgar::rank::v1::{RerankDocument, RerankRequest, RerankResponse};
use yadgar_rank::service::Rank;

/// The live test Valkey.
fn valkey() -> String {
    let Ok(addr) = std::env::var("YADGAR_TEST_VALKEY") else {
        panic!("YADGAR_TEST_VALKEY is not set: these tests need a plaintext Valkey (host:port)");
    };
    addr
}

/// `chart/values.yaml`'s `cache.ttlSeconds`: the TTL every entry must carry.
fn chart_ttl_seconds() -> u64 {
    let values = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("chart/values.yaml"),
    )
    .expect("chart/values.yaml");
    let mut in_cache = false;
    for line in values.lines() {
        if !line.starts_with(' ') && !line.starts_with('#') && !line.is_empty() {
            in_cache = line.trim_end() == "cache:";
            continue;
        }
        if let Some(value) = in_cache
            .then(|| line.strip_prefix("  ttlSeconds:"))
            .flatten()
        {
            return value
                .trim()
                .parse()
                .expect("cache.ttlSeconds is an integer");
        }
    }
    panic!("chart/values.yaml has no cache.ttlSeconds");
}

/// Text no earlier run wrote.
fn nonce() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    format!(
        "k3nonce{nanos}x{}x{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    )
}

/// The `RANK_CACHE_*` and hop variables of an enabled plaintext cache.
fn enabled_vars(addr: &str, timeout_ms: u64) -> HashMap<String, String> {
    [
        ("RANK_CACHE_ENABLED", "1".to_owned()),
        ("RANK_CACHE_TTL_SECONDS", chart_ttl_seconds().to_string()),
        ("RANK_CACHE_MAX_ENTRY_BYTES", "256".to_owned()),
        ("RANK_CACHE_TIMEOUT_MS", timeout_ms.to_string()),
        ("YADGAR_VALKEY_ADDR", addr.to_owned()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// An enabled cache to `addr`, not waited on.
fn cache_to(addr: &str, timeout_ms: u64) -> Arc<ScoreCache> {
    let vars = enabled_vars(addr, timeout_ms);
    Arc::new(ScoreCache::from_lookup(&|name| vars.get(name).cloned()).expect("cache settings"))
}

/// An enabled cache to the live Valkey, connected.
async fn live(timeout_ms: u64) -> Arc<ScoreCache> {
    let cache = cache_to(&valkey(), timeout_ms);
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the score cache connects to the test Valkey within 10 s");
    cache
}

/// A direct connection, for checks behind the library's back.
async fn raw() -> redis::aio::MultiplexedConnection {
    redis::Client::open(format!("redis://{}", valkey()))
        .expect("client")
        .get_multiplexed_async_connection()
        .await
        .expect("connect to the test Valkey")
}

/// The key the plan defines for a pair, built here from the library alone.
fn plan_key(digest: &str, query: &str, text: &str) -> Key {
    KeyBuilder::new(
        &Namespace::new("rank").expect("ns"),
        &Kind::new("score").expect("kind"),
    )
    .part(digest.as_bytes())
    .part(query.as_bytes())
    .part(text.as_bytes())
    .finish()
}

/// A payload in the format `src/cache.rs` pins: the f32 big-endian, then the
/// `truncated` byte.
fn payload(score: f32, truncated: bool) -> Vec<u8> {
    let mut bytes = score.to_be_bytes().to_vec();
    bytes.push(u8::from(truncated));
    bytes
}

/// Writes `payload` under `key` through the library, as another replica of
/// `rank` would, and waits for it to land.
async fn seed(key: &Key, payload: Vec<u8>) {
    let vars: HashMap<&str, String> = [
        ("SEED_CACHE_ENABLED", "1".to_owned()),
        ("SEED_CACHE_TTL_SECONDS", "300".to_owned()),
        ("SEED_CACHE_MAX_ENTRY_BYTES", "256".to_owned()),
        ("SEED_CACHE_TIMEOUT_MS", "1000".to_owned()),
        ("YADGAR_VALKEY_ADDR", valkey()),
        ("VALKEY_TLS_ENABLED", "0".to_owned()),
    ]
    .into_iter()
    .collect();
    let lookup = |name: &str| vars.get(name).cloned();
    let cache = Cache::new(
        Namespace::new("rank").expect("ns"),
        CacheSettings::from_lookup("SEED", &lookup).expect("settings"),
        ValkeyConfig::from_lookup(&lookup).expect("hop"),
    );
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the seeding cache connects");
    let outcome = cache.put(key.clone(), payload).await;
    assert_eq!(outcome.ok, 1, "the seed landed: {outcome:?}");
}

/// Waits until every key exists: `rank`'s writes are spawned, not awaited.
async fn landed(keys: &[Key]) {
    let mut conn = raw().await;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let mut all = true;
        for key in keys {
            let exists: bool = conn.exists(key.as_str()).await.expect("EXISTS");
            all &= exists;
        }
        if all {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "rank's writes did not land in 5 s"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn request(query: &str, documents: &[(String, String)]) -> RerankRequest {
    RerankRequest {
        scope: tiny::scope(),
        query: query.to_owned(),
        documents: documents
            .iter()
            .map(|(id, text)| RerankDocument {
                id: id.clone(),
                text: text.clone(),
            })
            .collect(),
    }
}

async fn call(rank: &Rank, req: RerankRequest) -> RerankResponse {
    rank.rerank(Request::new(req))
        .await
        .unwrap_or_else(|s| panic!("Rerank failed: {s:?}"))
        .into_inner()
}

/// Each id's score bits and truncation.
fn bits(answer: &RerankResponse) -> HashMap<String, (u64, bool)> {
    answer
        .ranked
        .iter()
        .map(|r| (r.id.clone(), (r.score.to_bits(), r.truncated)))
        .collect()
}

fn passes(rank: &Rank) -> u64 {
    rank.pool().stats().forward_passes
}

/// `n` documents, each carrying this run's nonce.
fn fresh_documents(n: usize) -> Vec<(String, String)> {
    let nonce = nonce();
    tiny::documents(n)
        .into_iter()
        .map(|(id, text)| (id, format!("{nonce} {text}")))
        .collect()
}

/// The criterion: a cache hit for `(checkpoint, query, text)` returns the
/// score, and no inference runs for that pair.
///
/// The seeded score is one no model gave (1234.5, truncated), written under the
/// plan's key: only a crate that READ that key can answer it.
#[tokio::test]
async fn a_cached_pair_returns_its_score_and_runs_no_inference() {
    for (var, family) in families() {
        let rank = tiny::cached(var, family, 2, 1, 8, live(1_000).await);
        let text = format!("{} {D1}", nonce());
        seed(
            &plan_key(&rank.info().digest, Q, &text),
            payload(1234.5, true),
        )
        .await;

        let before = passes(&rank);
        let answer = call(&rank, request(Q, &[("D1".to_owned(), text)])).await;

        assert_eq!(answer.ranked.len(), 1, "{family}");
        assert_eq!(answer.ranked[0].score, 1234.5, "{family}: the cached score");
        assert!(answer.ranked[0].truncated, "{family}: the cached flag");
        assert_eq!(passes(&rank), before, "{family}: no inference ran");
    }
}

/// The criterion: 10 documents with 4 cached, inference runs for exactly 6.
///
/// Sub-batches of ONE pair, so each forward pass is one pair and the pass count
/// is the pair count. The answer is bit-identical to a cache-less `rank`'s,
/// so a hit merged into the wrong document's place is red too.
#[tokio::test]
async fn ten_documents_with_four_cached_run_inference_for_exactly_six() {
    for (var, family) in families() {
        let documents = fresh_documents(10);
        let reference = call(&tiny::rank(var, family, 2, 1, 1), request(Q, &documents)).await;

        let rank = tiny::cached(var, family, 2, 1, 1, live(1_000).await);
        let cached = &documents[3..7];
        call(&rank, request(Q, cached)).await;
        let keys: Vec<Key> = cached
            .iter()
            .map(|(_, text)| plan_key(&rank.info().digest, Q, text))
            .collect();
        landed(&keys).await;

        let before = passes(&rank);
        let answer = call(&rank, request(Q, &documents)).await;
        assert_eq!(passes(&rank) - before, 6, "{family}: 6 pairs inferred");
        assert_eq!(bits(&answer), bits(&reference), "{family}: the same answer");
    }
}

/// The criterion: a new model digest reads no entry written under the old one.
///
/// The two tiny models have different checkpoint digests. An entry seeded under
/// BERT's is served to BERT (the control: the seed is readable) and not to
/// ModernBERT, which runs inference for the pair instead.
#[tokio::test]
async fn a_new_model_digest_reads_no_entry_written_under_the_old_one() {
    let cache = live(1_000).await;
    let bert = tiny::cached(BERT, Family::Bert, 2, 1, 8, Arc::clone(&cache));
    let modern = tiny::cached(MODERNBERT, Family::ModernBert, 2, 1, 8, cache);
    assert_ne!(bert.info().digest, modern.info().digest);

    let text = format!("{} {D1}", nonce());
    seed(
        &plan_key(&bert.info().digest, Q, &text),
        payload(1234.5, false),
    )
    .await;
    let docs = [("D1".to_owned(), text)];

    let served = call(&bert, request(Q, &docs)).await;
    assert_eq!(
        served.ranked[0].score, 1234.5,
        "the control: BERT reads its entry"
    );

    let before = passes(&modern);
    let answer = call(&modern, request(Q, &docs)).await;
    assert_ne!(
        answer.ranked[0].score, 1234.5,
        "an old digest's entry was served"
    );
    assert_eq!(
        passes(&modern) - before,
        1,
        "the new model computed the pair"
    );
}

/// The criterion: with Valkey unreachable, `Rerank` answers with computed
/// scores and does not fail. (The warning cadence is `tests/cache_logs.rs`,
/// which owns its binary's log capture.)
#[tokio::test]
async fn an_unreachable_valkey_computes_every_pair_and_never_fails() {
    let closed = closed_port();
    for (var, family) in families() {
        let documents = fresh_documents(5);
        let reference = call(&tiny::rank(var, family, 2, 1, 1), request(Q, &documents)).await;
        let rank = tiny::cached(var, family, 2, 1, 1, cache_to(&closed, 25));
        for _ in 0..3 {
            let before = passes(&rank);
            let answer = call(&rank, request(Q, &documents)).await;
            assert_eq!(bits(&answer), bits(&reference), "{family}: computed");
            assert_eq!(passes(&rank) - before, 5, "{family}: every pair inferred");
        }
    }
}

/// The criterion: an entry's key holds no query or document text in clear (a
/// SHA-256 only), and its TTL is the chart value.
#[tokio::test]
async fn an_entry_key_is_a_hash_only_and_its_ttl_is_the_chart_value() {
    let nonce = nonce();
    let query = format!("{nonce} query");
    let text = format!("{nonce} {D1}");
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 8, live(1_000).await);
    call(&rank, request(&query, &[("D1".to_owned(), text.clone())])).await;
    let key = plan_key(&rank.info().digest, &query, &text);
    landed(std::slice::from_ref(&key)).await;

    let name = key.as_str();
    let hash = name
        .strip_prefix("yc1:rank:score:")
        .unwrap_or_else(|| panic!("{name}: not in the rank/score keyspace"));
    assert!(
        hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "{name}: not a SHA-256 in hex"
    );

    let mut conn = raw().await;
    let mut cursor: u64 = 0;
    let mut clear = Vec::new();
    loop {
        let (next, found): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(format!("*{nonce}*"))
            .arg("COUNT")
            .arg(1000)
            .query_async(&mut conn)
            .await
            .expect("SCAN");
        clear.extend(found);
        if next == 0 {
            break;
        }
        cursor = next;
    }
    assert!(
        clear.is_empty(),
        "keys holding the text in clear: {clear:?}"
    );
    let value: Vec<u8> = conn.get(name).await.expect("GET");
    assert!(
        !value.windows(nonce.len()).any(|w| w == nonce.as_bytes()),
        "the stored value holds the text"
    );

    let ttl_ms: i64 = conn.pttl(name).await.expect("PTTL");
    let chart_ms = i64::try_from(chart_ttl_seconds() * 1000).expect("fits");
    assert!(
        ttl_ms > chart_ms - 10_000 && ttl_ms <= chart_ms,
        "PTTL {ttl_ms} ms, the chart's TTL is {chart_ms} ms"
    );
}

/// A disabled cache (the chart's default) dials nothing: the listener its
/// address names accepts no connection, and every pair is computed.
#[tokio::test]
async fn a_disabled_cache_dials_nothing_and_computes() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let mut vars = enabled_vars(&listener.local_addr().expect("addr").to_string(), 25);
    vars.insert("RANK_CACHE_ENABLED".to_owned(), "0".to_owned());
    let cache = ScoreCache::from_lookup(&|name| vars.get(name).cloned()).expect("disabled");
    assert!(!cache.enabled());

    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 1, Arc::new(cache));
    let documents = fresh_documents(3);
    let before = passes(&rank);
    call(&rank, request(Q, &documents)).await;
    call(&rank, request(Q, &documents)).await;
    assert_eq!(passes(&rank) - before, 6, "nothing was served from a cache");
    let accepted = tokio::time::timeout(Duration::from_millis(300), listener.accept()).await;
    assert!(accepted.is_err(), "a disabled cache dialled its address");
}

/// A port nothing listens on.
fn closed_port() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    drop(listener);
    addr
}

/// A relay in front of the test Valkey that can stop answering: from
/// [`Relay::stall`] on, it swallows every reply Valkey sends, as a half-open
/// peer does. It counts the `MGET`s the client sends.
struct Relay {
    addr: SocketAddr,
    stalled: Arc<AtomicBool>,
    mgets: Arc<AtomicUsize>,
    /// Armed: from the first `SET` the client sends on, every reply is
    /// swallowed. Reads before it (the `MGET`) are answered as usual.
    writes_armed: Arc<AtomicBool>,
    /// A `SET` was seen while armed.
    write_seen: Arc<AtomicBool>,
}

impl Relay {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let stalled = Arc::new(AtomicBool::new(false));
        let mgets = Arc::new(AtomicUsize::new(0));
        let writes_armed = Arc::new(AtomicBool::new(false));
        let write_seen = Arc::new(AtomicBool::new(false));
        let flags = Flags {
            stalled: Arc::clone(&stalled),
            mgets: Arc::clone(&mgets),
            writes_armed: Arc::clone(&writes_armed),
            write_seen: Arc::clone(&write_seen),
        };
        tokio::spawn(async move {
            while let Ok((client, _)) = listener.accept().await {
                let upstream = TcpStream::connect(valkey()).await.expect("upstream");
                tokio::spawn(relay(client, upstream, flags.clone()));
            }
        });
        Self {
            addr,
            stalled,
            mgets,
            writes_armed,
            write_seen,
        }
    }

    /// From the next `SET` on, swallow every reply: a write that never
    /// completes, behind a read that does.
    fn swallow_writes(&self) {
        self.writes_armed.store(true, Ordering::SeqCst);
    }

    fn write_seen(&self) -> bool {
        self.write_seen.load(Ordering::SeqCst)
    }

    fn stall(&self) {
        self.stalled.store(true, Ordering::SeqCst);
    }

    fn mgets(&self) -> usize {
        self.mgets.load(Ordering::SeqCst)
    }
}

#[derive(Clone)]
struct Flags {
    stalled: Arc<AtomicBool>,
    mgets: Arc<AtomicUsize>,
    writes_armed: Arc<AtomicBool>,
    write_seen: Arc<AtomicBool>,
}

async fn relay(client: TcpStream, upstream: TcpStream, flags: Flags) {
    let (mut client_read, mut client_write) = client.into_split();
    let (mut up_read, mut up_write) = upstream.into_split();
    let Flags {
        stalled,
        mgets,
        writes_armed,
        write_seen,
    } = flags;
    let swallowing = Arc::clone(&stalled);
    let up = async move {
        let mut buf = vec![0u8; 16 * 1024];
        while let Ok(n @ 1..) = client_read.read(&mut buf).await {
            let chunk = &buf[..n];
            let found = chunk.windows(4).filter(|w| w == b"MGET").count();
            mgets.fetch_add(found, Ordering::SeqCst);
            // `$3\r\nSET\r\n`: the command name, never a substring of a key.
            if writes_armed.load(Ordering::SeqCst) && chunk.windows(7).any(|w| w == b"\r\nSET\r\n")
            {
                write_seen.store(true, Ordering::SeqCst);
                // Before the SET goes on: its reply must not get through.
                swallowing.store(true, Ordering::SeqCst);
            }
            if up_write.write_all(chunk).await.is_err() {
                break;
            }
        }
    };
    let down = async move {
        let mut buf = vec![0u8; 16 * 1024];
        while let Ok(n @ 1..) = up_read.read(&mut buf).await {
            if stalled.load(Ordering::SeqCst) {
                continue;
            }
            if client_write.write_all(&buf[..n]).await.is_err() {
                break;
            }
        }
    };
    tokio::join!(up, down);
}

/// A call with NO deadline stays bounded when Valkey stops answering (#1392):
/// the read is cut at the cache timeout, the pairs are computed, and the call
/// answers. The cut read STOPPED: it sent one `MGET` and no other after the
/// answer, so nothing kept waiting on, or retrying, the stalled hop.
#[tokio::test]
async fn a_call_with_no_deadline_is_bounded_by_the_cache_timeout_when_valkey_stalls() {
    const TIMEOUT_MS: u64 = 300;
    let relay = Relay::start().await;
    let cache = cache_to(&relay.addr.to_string(), TIMEOUT_MS);
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the cache connects through the relay");
    let documents = fresh_documents(4);
    let reference = call(
        &tiny::rank(BERT, Family::Bert, 2, 1, 1),
        request(Q, &documents),
    )
    .await;
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 1, cache);

    relay.stall();
    let sent = relay.mgets();
    let started = Instant::now();
    let answer = tokio::time::timeout(Duration::from_secs(10), call(&rank, request(Q, &documents)))
        .await
        .expect("a call with no deadline answered within 10 s with Valkey stalled");
    let took = started.elapsed();

    assert_eq!(bits(&answer), bits(&reference), "the pairs were computed");
    assert!(
        took >= Duration::from_millis(TIMEOUT_MS / 2),
        "{took:?}: the call never waited on the stalled read, so it measured nothing"
    );
    assert!(
        took < Duration::from_millis(TIMEOUT_MS) + Duration::from_secs(3),
        "{took:?}: the read was not cut at the cache timeout"
    );
    assert_eq!(relay.mgets() - sent, 1, "one read was sent");
    tokio::time::sleep(Duration::from_millis(3 * TIMEOUT_MS)).await;
    assert_eq!(
        relay.mgets() - sent,
        1,
        "the cut read stopped: nothing retried it"
    );
}

/// A REQUEST WHOSE EVERY PAIR IS CACHED ASKS FOR NO PERMIT (F1). With the one
/// permit held, a call with no deadline whose pairs are all seeded answers OK
/// with the seeded scores; the same call with one pair missing still answers
/// DEADLINE_EXCEEDED at once, within 500 ms (#1392).
#[tokio::test]
async fn every_pair_cached_needs_no_permit_and_one_miss_is_refused_at_once() {
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 8, live(1_000).await);
    let documents = fresh_documents(3);
    let mut seeded = HashMap::new();
    for (i, (id, text)) in documents.iter().enumerate() {
        let score = 100.0 + i as f32;
        seed(
            &plan_key(&rank.info().digest, Q, text),
            payload(score, false),
        )
        .await;
        seeded.insert(id.clone(), f64::from(score));
    }
    let _held = rank.pool().acquire(None).await.expect("the one permit");

    let answer = tokio::time::timeout(Duration::from_secs(5), call(&rank, request(Q, &documents)))
        .await
        .expect("an all-cached call does not wait for the held permit");
    let served: HashMap<String, f64> = answer
        .ranked
        .iter()
        .map(|r| (r.id.clone(), r.score))
        .collect();
    assert_eq!(served, seeded, "every pair served from the cache");

    let mut with_miss = documents.clone();
    with_miss.push((
        "miss".to_owned(),
        format!("{} a pair nobody cached", nonce()),
    ));
    let started = Instant::now();
    let status = tokio::time::timeout(
        Duration::from_secs(5),
        rank.rerank(Request::new(request(Q, &with_miss))),
    )
    .await
    .expect("a call with a miss answers")
    .expect_err("no permit is free and the call has no deadline");
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "{:?}: refused at once (#1392)",
        started.elapsed()
    );
}

/// THE WRITE STAYS OFF THE ANSWER PATH (F2). The relay answers the read and
/// swallows every reply from the first `SET` on, so a write never completes
/// within the 1,000 ms timeout. The call answers well inside it, and the write
/// WAS sent (the case measured the path it claims to).
#[tokio::test]
async fn the_answer_does_not_wait_for_the_write() {
    let relay = Relay::start().await;
    let cache = cache_to(&relay.addr.to_string(), 1_000);
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the cache connects through the relay");
    let documents = fresh_documents(4);
    let reference = call(
        &tiny::rank(BERT, Family::Bert, 2, 1, 8),
        request(Q, &documents),
    )
    .await;
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 8, cache);

    relay.swallow_writes();
    let started = Instant::now();
    let answer = call(&rank, request(Q, &documents)).await;
    let took = started.elapsed();

    assert_eq!(bits(&answer), bits(&reference), "every pair was computed");
    assert!(
        took < Duration::from_millis(500),
        "{took:?}: the answer waited on a write that never completes"
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while !relay.write_seen() {
        assert!(Instant::now() < deadline, "rank never sent the write");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// THE CALLER'S DEADLINE BOUNDS THE READ (F3). With Valkey stalled, a 1,000 ms
/// cache timeout and a 200 ms `grpc-timeout`, the call answers in under 500 ms:
/// the read stopped at the deadline, not at the timeout.
#[tokio::test]
async fn the_callers_deadline_bounds_the_cache_read() {
    let relay = Relay::start().await;
    let cache = cache_to(&relay.addr.to_string(), 1_000);
    tokio::time::timeout(Duration::from_secs(10), cache.ready())
        .await
        .expect("the cache connects through the relay");
    let rank = tiny::cached(BERT, Family::Bert, 2, 1, 8, cache);
    let documents = fresh_documents(2);

    relay.stall();
    let mut req = Request::new(request(Q, &documents));
    req.metadata_mut()
        .insert("grpc-timeout", "200m".parse().expect("metadata"));
    let started = Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(10), rank.rerank(req))
        .await
        .expect("the call answers");
    let took = started.elapsed();

    assert!(
        took < Duration::from_millis(500),
        "{took:?}: the read ran past the 200 ms deadline"
    );
    if let Err(status) = result {
        assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    }
}

/// The criterion: the cache is the D19 library's, and no Valkey client code
/// lives in the crate itself. `yadgar-cache` is a direct normal dependency;
/// `redis` is not, and no source file under `src/` names it.
#[test]
fn the_cache_is_the_libraries_and_the_crate_holds_no_valkey_client() {
    let cargo = std::env::var("CARGO").expect("cargo test sets CARGO");
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let out = std::process::Command::new(cargo)
        .args(["tree", "--locked", "--edges", "normal", "--depth", "1"])
        .args(["--prefix", "depth", "--manifest-path"])
        .arg(&manifest)
        .output()
        .expect("cargo tree");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tree = String::from_utf8_lossy(&out.stdout);
    let direct: Vec<&str> = tree
        .lines()
        .filter_map(|l| l.strip_prefix('1'))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert!(direct.contains(&"yadgar-cache"), "{direct:?}");
    assert!(direct.contains(&"tonic"), "the listing is real: {direct:?}");
    assert!(!direct.contains(&"redis"), "redis is a direct dependency");

    let mut named = Vec::new();
    let mut dirs = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("src") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else if std::fs::read_to_string(&path)
                .expect("source")
                .contains("redis")
            {
                named.push(path);
            }
        }
    }
    assert!(named.is_empty(), "these name redis: {named:?}");
}
