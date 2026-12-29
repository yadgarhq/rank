//! The bounded inference pool (K2): permits under the caller's deadline, a
//! fixed number of inference threads, and tokio workers left free.
//!
//! **WHY OVER gRPC.** tonic itself enforces a client's `grpc-timeout`, and
//! answers `CANCELLED` ("Timeout expired") when it fires. The deadline case is
//! therefore served for real, so a handler that left the deadline to tonic
//! fails it on the status code.

mod support;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Code, Request};

use support::tiny::{self, borrowed, documents, request, D1};
use yadgar_rank::pb::yadgar::rank::v1::rank_service_client::RankServiceClient;
use yadgar_rank::pb::yadgar::rank::v1::rank_service_server::RankService;
use yadgar_rank::service::Rank;

/// Serve `rank` on loopback; the client for it.
async fn serve(rank: Rank) -> RankServiceClient<tonic::transport::Channel> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_routes(yadgar_rank::service::routes(rank))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    RankServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .unwrap()
}

/// The criterion: with one permit held for 3 s, a request with a 1 s
/// `grpc-timeout` answers `DEADLINE_EXCEEDED` within 1.5 s and runs no
/// inference.
#[tokio::test]
async fn a_request_that_cannot_get_a_permit_in_time_answers_deadline_exceeded() {
    for (var, family) in tiny::families() {
        let rank = tiny::rank(var, family, 1, 1, 8);
        let pool = rank.pool().clone();
        let mut client = serve(rank).await;

        let held = pool.acquire(None).await.expect("the only permit");
        let holder = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            drop(held);
        });

        let mut req = Request::new(request(&[("D1", D1)]));
        req.set_timeout(Duration::from_secs(1));
        let started = Instant::now();
        let status = client.rerank(req).await.expect_err("no permit in time");
        let took = started.elapsed();
        assert_eq!(
            status.code(),
            Code::DeadlineExceeded,
            "{family}: {status:?} (tonic's own timeout answers CANCELLED)"
        );
        assert!(
            took < Duration::from_millis(1500),
            "{family}: took {took:?}"
        );
        assert_eq!(pool.stats().forward_passes, 0, "{family}: no inference ran");
        holder.await.unwrap();

        // The permit is back: the same request now runs.
        let answer = client.rerank(request(&[("D1", D1)])).await;
        assert!(answer.is_ok(), "{family}: {answer:?}");
        assert!(pool.stats().forward_passes > 0, "{family}");
    }
}

/// THE PERMIT TRAVELS WITH THE WORK: a job whose caller dropped its handle
/// (a handler tonic cancelled, a closed connection) still holds the permit
/// until it ends, so no second inference starts beside it (DT-1 sized the pod
/// at one permit).
#[tokio::test]
async fn a_permit_is_held_until_its_job_ends_even_when_the_caller_is_gone() {
    let pool = yadgar_rank::pool::Pool::new(1, 1).unwrap();
    let permit = pool.acquire(None).await.unwrap();
    drop(pool.run(permit, |_| std::thread::sleep(Duration::from_millis(600))));
    let soon = tokio::time::Instant::now() + Duration::from_millis(150);
    assert!(
        pool.acquire(Some(soon)).await.is_err(),
        "the running job still holds the only permit"
    );
    let later = tokio::time::Instant::now() + Duration::from_secs(5);
    assert!(
        pool.acquire(Some(later)).await.is_ok(),
        "the permit comes back when the job ends"
    );
}

/// #1392: a caller that states NO deadline never waits for a permit. With
/// the only permit held, it is refused at once as if its deadline were now;
/// with a permit free it gets one. So no caller queues without a time limit.
///
/// MUTATION: let `None` wait on the semaphore again, and the refusal never
/// arrives inside the 2 s bound this test gives it.
#[tokio::test]
async fn a_caller_with_no_deadline_and_no_free_permit_is_refused_at_once() {
    let pool = yadgar_rank::pool::Pool::new(1, 1).unwrap();
    let held = pool.acquire(None).await.expect("a free permit is taken");
    let started = Instant::now();
    let second = tokio::time::timeout(Duration::from_secs(2), pool.acquire(None))
        .await
        .expect("a deadline-less caller does not wait");
    let took = started.elapsed();
    assert!(
        matches!(second, Err(yadgar_rank::pool::Refused::Expired)),
        "{second:?}"
    );
    assert!(took < Duration::from_millis(500), "waited {took:?}");
    drop(held);
    assert!(
        pool.acquire(None).await.is_ok(),
        "a free permit is taken again"
    );
}

/// #1392 OVER A REAL SERVER: a request with no `grpc-timeout`, while the one
/// permit is held, answers DEADLINE_EXCEEDED at once and runs no inference.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_with_no_grpc_timeout_and_no_free_permit_answers_at_once() {
    for (var, family) in tiny::families() {
        let rank = tiny::rank(var, family, 1, 1, 8);
        let pool = rank.pool().clone();
        let mut client = serve(rank).await;
        let held = pool.acquire(None).await.expect("the only permit");
        let started = Instant::now();
        let status = tokio::time::timeout(
            Duration::from_secs(2),
            client.rerank(request(&[("D1", D1)])),
        )
        .await
        .expect("a deadline-less request does not wait")
        .expect_err("no permit and no deadline");
        let took = started.elapsed();
        assert_eq!(
            status.code(),
            Code::DeadlineExceeded,
            "{family}: {status:?}"
        );
        assert!(
            took < Duration::from_millis(500),
            "{family}: waited {took:?}"
        );
        assert_eq!(pool.stats().forward_passes, 0, "{family}: no inference ran");
        drop(held);
        let answer = client.rerank(request(&[("D1", D1)])).await;
        assert!(
            answer.is_ok(),
            "{family}: a free permit runs it: {answer:?}"
        );
    }
}

/// The criterion: 8 concurrent requests and `RANK_INFERENCE_THREADS=2` — the
/// process never runs more than 2 inference threads at once.
///
/// Eight permits, so the eight requests do run at once and only the thread
/// bound can hold them to two. `passes_off_pool` counts forward passes that
/// ran anywhere but on the pool's own threads, where candle's parallel kernels
/// would use the host's whole CPU count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eight_concurrent_requests_never_run_more_than_two_inference_threads() {
    for (var, family) in tiny::families() {
        let rank = tiny::rank(var, family, 2, 8, 8);
        let docs = Arc::new(documents(40));
        let calls: Vec<_> = (0..8)
            .map(|_| {
                let rank = rank.clone();
                let docs = docs.clone();
                tokio::spawn(
                    async move { rank.rerank(Request::new(request(&borrowed(&docs)))).await },
                )
            })
            .collect();
        for call in calls {
            call.await.unwrap().expect("each request is answered");
        }
        let stats = rank.pool().stats();
        assert_eq!(stats.forward_passes, 8 * 5, "{family}");
        assert!(stats.max_threads_in_inference >= 1, "{family}: {stats:?}");
        assert!(stats.max_threads_in_inference <= 2, "{family}: {stats:?}");
        assert_eq!(stats.passes_off_pool, 0, "{family}: {stats:?}");
        assert!(
            stats.max_jobs_in_flight > 1,
            "{family}: the requests overlapped, so the bound was tested: {stats:?}"
        );
    }
}

/// The criterion: inference runs on the blocking pool, so the tokio workers
/// stay free — a call during a 3 s rerank answers within 100 ms.
///
/// ONE TOKIO WORKER (`current_thread`), serving and calling. A handler that
/// ran inference on it would hold that one thread for the whole rerank. ONE
/// REAL RERANK, long enough to outlast the 3 s window: 32 documents cut at
/// 512 tokens, on one inference thread. `done` is set when it is answered, and
/// each probe asserts it is still false, so every probe answered DURING the
/// rerank. The probe is a call that the handler answers itself: `rank` serves
/// no gRPC health service, so a `Rerank` refused for its missing scope is the
/// call that needs a tokio worker and no inference (decided under ADR-1804).
#[tokio::test(flavor = "current_thread")]
async fn a_call_during_a_three_second_rerank_answers_within_100_ms() {
    for (var, family) in tiny::families() {
        let rank = tiny::rank(var, family, 1, 1, 8);
        let client = serve(rank).await;
        let long: Vec<String> = (0..600).map(|i| format!("word{}", i % 97)).collect();
        let long = long.join(" ");
        let docs: Vec<(String, String)> = (0..32)
            .map(|i| (format!("d{i:02}"), long.clone()))
            .collect();
        let done = Arc::new(AtomicBool::new(false));
        let slow = {
            let mut client = client.clone();
            let req = request(&borrowed(&docs));
            let done = done.clone();
            tokio::spawn(async move {
                let answer = client.rerank(req).await;
                done.store(true, Ordering::SeqCst);
                answer
            })
        };
        let window = Instant::now() + Duration::from_secs(3);
        let mut probes = 0;
        while Instant::now() < window {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let mut probe = request(&[("D1", D1)]);
            probe.scope = None;
            let started = Instant::now();
            let status = client.clone().rerank(probe).await.unwrap_err();
            let took = started.elapsed();
            assert_eq!(status.code(), Code::InvalidArgument, "{family}");
            assert!(
                took < Duration::from_millis(100),
                "{family}: a probe took {took:?}"
            );
            assert!(
                !done.load(Ordering::SeqCst),
                "{family}: the rerank is still running when the probe answers"
            );
            probes += 1;
        }
        assert!(probes >= 10, "{family}: {probes} probes");
        slow.await.unwrap().expect("the rerank is answered");
    }
}
