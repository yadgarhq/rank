//! The bounded inference pool (K2): `RANK_INFERENCE_CONCURRENCY` permits and
//! `RANK_INFERENCE_THREADS` threads.
//!
//! **TWO BOUNDS, FOR TWO RESOURCES.**
//!
//! - A PERMIT bounds memory. Each request holds one for its whole inference,
//!   and DT-1 sized the pod at one permit (request 512 Mi, limit 1 Gi). A
//!   request waits for a permit under its deadline and gives up when the
//!   deadline passes first. A request with NO deadline (no `grpc-timeout`)
//!   waits for nothing: it takes a permit only if one is free this instant,
//!   and otherwise is refused at once, as if its deadline were now. So no
//!   caller ever queues without a time limit, and the waiters are only ever
//!   callers that stated one. This is the plan's "no unbounded queue"
//!   (yaadgaar #1392, decided under ADR-1804, as embed#19). It adds no chart
//!   knob and no constant. The planned caller, `recall`, sends a deadline on
//!   every call (R2), so it never meets the refusal.
//! - THE THREADS bound CPU. candle's CPU kernels run on the CURRENT rayon pool
//!   and size their split from the host's CPU count (or `RAYON_NUM_THREADS`),
//!   so a forward pass run anywhere else would spread over every core of the
//!   node. Every forward pass runs inside [`Pool::install`], on this pool's own
//!   threads, so the process never computes on more than that many at once.
//!
//! **THE PERMIT TRAVELS WITH THE WORK.** [`Pool::run`] moves the permit into
//! the blocking task, so it is released when the inference ENDS, not when the
//! handler that asked for it is dropped. A caller that gave up (its deadline,
//! a closed connection) therefore cannot free a permit while its inference is
//! still holding memory.
//!
//! **THE TOKIO WORKERS NEVER INFER.** The work runs on tokio's blocking pool,
//! which hands it to the rayon threads, so the async workers stay free to
//! accept and answer other calls while a rerank runs.
//!
//! **THE COUNTERS ARE ALWAYS COMPILED.** They are a handful of relaxed atomic
//! operations per forward pass, and they are what the tests read: a cargo
//! feature for them would add a feature-off build in which those tests did
//! not exist.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tokio::time::Instant;

/// Why the pool could not be built.
#[derive(Debug, thiserror::Error)]
#[error("the inference pool of {threads} threads could not be started: {reason}")]
pub struct PoolError {
    threads: usize,
    reason: String,
}

/// Why no permit was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// The deadline passed before a permit was free; or, with no deadline,
    /// none was free at once (#1392).
    Expired,
    /// The permits were closed. This pool never closes them.
    Closed,
}

/// The right to run one request's inference. Dropping it frees the slot.
#[derive(Debug)]
pub struct Permit {
    _held: OwnedSemaphorePermit,
}

/// A snapshot of the pool's counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Forward passes run since the pool was built.
    pub forward_passes: u64,
    /// The most pairs one forward pass has scored.
    pub max_pairs_per_pass: usize,
    /// Threads inside an inference job now.
    pub threads_in_inference: usize,
    /// The most threads ever inside an inference job at once.
    pub max_threads_in_inference: usize,
    /// Forward passes that ran on a thread that is not this pool's.
    pub passes_off_pool: u64,
    /// The most jobs ever handed to the pool and not yet finished.
    pub max_jobs_in_flight: usize,
}

#[derive(Debug, Default)]
struct Counters {
    forward_passes: AtomicU64,
    max_pairs_per_pass: AtomicUsize,
    threads_in_inference: AtomicUsize,
    max_threads_in_inference: AtomicUsize,
    passes_off_pool: AtomicU64,
    jobs_in_flight: AtomicUsize,
    max_jobs_in_flight: AtomicUsize,
}

thread_local! {
    /// How deep this thread is in inference jobs. A rayon worker that waits
    /// inside one job can pick up another's, so a thread is counted once, on
    /// its way from zero to one.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// What an inference job reports to the pool while it runs.
#[derive(Debug, Clone)]
pub struct Probe {
    counters: Arc<Counters>,
    pool_id: usize,
}

impl Probe {
    /// Record one forward pass of `pairs` pairs.
    pub fn forward_pass(&self, pairs: usize) {
        let c = &self.counters;
        c.forward_passes.fetch_add(1, Ordering::Relaxed);
        c.max_pairs_per_pass.fetch_max(pairs, Ordering::Relaxed);
        if rayon::current_thread_index().is_none() || POOL_ID.with(Cell::get) != self.pool_id {
            c.passes_off_pool.fetch_add(1, Ordering::Relaxed);
        }
    }
}

thread_local! {
    /// The id of the pool whose thread this is; 0 on any other thread.
    static POOL_ID: Cell<usize> = const { Cell::new(0) };
}

/// Ids for pools, so a thread can tell its own pool from another's.
static NEXT_POOL_ID: AtomicUsize = AtomicUsize::new(1);

/// The inference pool. Cloning it shares the permits, threads and counters.
#[derive(Clone)]
pub struct Pool {
    permits: Arc<Semaphore>,
    threads: Arc<rayon::ThreadPool>,
    counters: Arc<Counters>,
    pool_id: usize,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("threads", &self.threads.current_num_threads())
            .field("permits_free", &self.permits.available_permits())
            .finish()
    }
}

impl Pool {
    /// A pool of `threads` inference threads and `concurrency` permits. Both
    /// are at least 1; boot has refused anything else (K1).
    pub fn new(threads: usize, concurrency: usize) -> Result<Self, PoolError> {
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let threads_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("rank-infer-{i}"))
            .start_handler(move |_| POOL_ID.with(|id| id.set(pool_id)))
            .build()
            .map_err(|e| PoolError {
                threads,
                reason: e.to_string(),
            })?;
        Ok(Self {
            permits: Arc::new(Semaphore::new(concurrency)),
            threads: Arc::new(threads_pool),
            counters: Arc::default(),
            pool_id,
        })
    }

    /// Wait for a permit until `deadline`. With no deadline, take one only if
    /// one is free now, and otherwise refuse at once (#1392): no caller
    /// queues without a time limit.
    pub async fn acquire(&self, deadline: Option<Instant>) -> Result<Permit, Refused> {
        let permits = self.permits.clone();
        let held = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, permits.acquire_owned())
                .await
                .map_err(|_| Refused::Expired)?
                .map_err(|_| Refused::Closed)?,
            None => permits.try_acquire_owned().map_err(|e| match e {
                TryAcquireError::NoPermits => Refused::Expired,
                TryAcquireError::Closed => Refused::Closed,
            })?,
        };
        Ok(Permit { _held: held })
    }

    /// Run `job` on this pool's threads, from tokio's blocking pool, holding
    /// `permit` until it returns.
    pub fn run<T, F>(&self, permit: Permit, job: F) -> tokio::task::JoinHandle<T>
    where
        F: FnOnce(&Probe) -> T + Send + 'static,
        T: Send + 'static,
    {
        let pool = self.clone();
        tokio::task::spawn_blocking(move || {
            let result = pool.install(job);
            drop(permit);
            result
        })
    }

    /// Run `job` on this pool's threads and wait for it, on the calling
    /// thread. It takes no permit: [`Pool::run`] is the serving path, and this
    /// is for a caller that owns the whole pool (the parity example).
    pub fn install<T, F>(&self, job: F) -> T
    where
        F: FnOnce(&Probe) -> T + Send,
        T: Send,
    {
        let probe = Probe {
            counters: self.counters.clone(),
            pool_id: self.pool_id,
        };
        let c = &self.counters;
        let in_flight = c.jobs_in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        c.max_jobs_in_flight.fetch_max(in_flight, Ordering::Relaxed);
        let result = self.threads.install(|| {
            let _inside = Inside::enter(c);
            job(&probe)
        });
        c.jobs_in_flight.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// The counters now.
    pub fn stats(&self) -> Stats {
        let c = &self.counters;
        Stats {
            forward_passes: c.forward_passes.load(Ordering::Relaxed),
            max_pairs_per_pass: c.max_pairs_per_pass.load(Ordering::Relaxed),
            threads_in_inference: c.threads_in_inference.load(Ordering::Relaxed),
            max_threads_in_inference: c.max_threads_in_inference.load(Ordering::Relaxed),
            passes_off_pool: c.passes_off_pool.load(Ordering::Relaxed),
            max_jobs_in_flight: c.max_jobs_in_flight.load(Ordering::Relaxed),
        }
    }
}

/// A thread inside an inference job, counted once however deep it is.
struct Inside<'a>(&'a Counters);

impl<'a> Inside<'a> {
    fn enter(c: &'a Counters) -> Self {
        if DEPTH.with(|d| d.replace(d.get() + 1)) == 0 {
            let now = c.threads_in_inference.fetch_add(1, Ordering::Relaxed) + 1;
            c.max_threads_in_inference.fetch_max(now, Ordering::Relaxed);
        }
        Self(c)
    }
}

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        if DEPTH.with(|d| d.replace(d.get() - 1)) == 1 {
            self.0.threads_in_inference.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The `grpc-timeout` a caller stated, if any: at most eight ASCII digits and
/// one unit (`H`, `M`, `S`, `m`, `u`, `n`), as the gRPC HTTP/2 protocol spells
/// it. An unreadable value is no deadline, as tonic's own server reads it.
/// The same reading as embed's (embed#18), so the two services agree.
pub fn grpc_timeout(metadata: &tonic::metadata::MetadataMap) -> Option<std::time::Duration> {
    parse_timeout(metadata.get("grpc-timeout")?.to_str().ok()?)
}

fn parse_timeout(value: &str) -> Option<std::time::Duration> {
    use std::time::Duration;
    if !value.is_ascii() {
        return None;
    }
    let (digits, unit) = value.split_at(value.len().checked_sub(1)?);
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    Some(match unit {
        "H" => Duration::from_secs(n * 3600),
        "M" => Duration::from_secs(n * 60),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::parse_timeout;
    use std::time::Duration;

    #[test]
    fn every_unit_is_read() {
        for (value, expected) in [
            ("2H", Duration::from_secs(7200)),
            ("3M", Duration::from_secs(180)),
            ("1S", Duration::from_secs(1)),
            ("1000m", Duration::from_secs(1)),
            ("5u", Duration::from_micros(5)),
            ("7n", Duration::from_nanos(7)),
        ] {
            assert_eq!(parse_timeout(value), Some(expected), "{value}");
        }
    }

    #[test]
    fn an_unreadable_value_is_no_deadline() {
        for value in ["", "S", "1", "1x", "123456789S", "-1S", "1.5S", "é"] {
            assert_eq!(parse_timeout(value), None, "{value:?}");
        }
    }
}
