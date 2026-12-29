//! Parity of a model's scores with a reference file (K2, ADR-1659).
//!
//! ```text
//! RANK_PARITY_MODEL_DIR=<dir> RANK_PARITY_MODEL_FAMILY=<bert|modernbert> \
//!   cargo run --release --example parity -- \
//!   --reference <file> --tolerance <T> [--threads N] [--batch-size N] [--time RUNS]
//! ```
//!
//! The reference file holds one row per line, `query<TAB>passage<TAB>score`,
//! with `#` lines skipped. Each row's passage is scored against its query
//! through the crate's own loader and inference. A row whose score differs
//! from the reference by more than `T` is named (`row N`, counted from 1 over
//! the rows), and any such row exits 1. A usage error exits 2.
//!
//! **WHO RUNS IT, AND ON WHAT.** CI runs it on the tiny random-weight models
//! (`tests/parity_example.rs`), which proves the comparator only. The manual
//! check runs it before each model change and each release, with
//! `RANK_PARITY_MODEL_DIR` holding the pulled artifact of the model the chart
//! names, against R0's 5 engine scores and R0's tolerance (plan K2; who runs
//! it is O-R7).
//!
//! `--time RUNS` then times R0's rerank load: one query and 50 passages of
//! 1,024 bytes, RUNS times, at the given threads and sub-batch. It prints the
//! p50 and p99, and the peak memory (VmHWM, reset after the model load) for
//! the pod's memory limit (DT-1).

use std::process::ExitCode;
use std::time::Instant;

use yadgar_rank::infer;
use yadgar_rank::model::{self, Family, ModelFiles, Settings};
use yadgar_rank::pool::Pool;

/// The command line.
struct Args {
    reference: String,
    tolerance: f64,
    threads: usize,
    batch_size: usize,
    time: usize,
}

fn args() -> Result<Args, String> {
    let mut reference = None;
    let mut tolerance = None;
    let mut threads = 2;
    let mut batch_size = 8;
    let mut time = 0;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{v}: {e}"));
        match flag.as_str() {
            "--reference" => reference = Some(value()?),
            "--tolerance" => {
                let v = value()?;
                tolerance = Some(v.parse::<f64>().map_err(|e| format!("{v}: {e}"))?);
            }
            "--threads" => threads = number(value()?)?,
            "--batch-size" => batch_size = number(value()?)?,
            "--time" => time = number(value()?)?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        reference: reference.ok_or("--reference <file> is required")?,
        tolerance: tolerance
            .filter(|t| t.is_finite() && *t >= 0.0)
            .ok_or("--tolerance <T> is required: a finite, non-negative number")?,
        threads,
        batch_size,
        time,
    })
}

fn env(name: &str) -> Result<String, String> {
    std::env::var(name)
        .map_err(|_| format!("{name} is not set; see the header of examples/parity.rs"))
}

/// The model in `RANK_PARITY_MODEL_DIR`, under the digest of its own files:
/// parity compares scores, and boot is what checks a digest against the chart.
fn load(args: &Args) -> Result<model::Model, String> {
    let dir = env("RANK_PARITY_MODEL_DIR")?;
    let family = env("RANK_PARITY_MODEL_FAMILY")?;
    let parsed = match family.as_str() {
        "bert" => Family::Bert,
        "modernbert" => Family::ModernBert,
        other => {
            return Err(format!(
                "RANK_PARITY_MODEL_FAMILY={other}: bert or modernbert"
            ))
        }
    };
    let digest = ModelFiles::read(dir.as_ref(), parsed)
        .map_err(|e| e.to_string())?
        .digest();
    let vars = [
        ("RANK_MODEL_DIR", dir),
        ("RANK_MODEL_ID", "parity".to_string()),
        ("RANK_MODEL_FAMILY", family),
        ("RANK_MODEL_REVISION", "parity".to_string()),
        ("RANK_MODEL_SHA256", digest),
        ("RANK_INFERENCE_THREADS", args.threads.to_string()),
        ("RANK_INFERENCE_CONCURRENCY", "1".to_string()),
        ("RANK_INFERENCE_BATCH_SIZE", args.batch_size.to_string()),
    ];
    let settings =
        Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
            .map_err(|e| e.to_string())?;
    model::load(&settings).map_err(|e| e.to_string())
}

/// The reference rows: (query, passage, score).
fn rows(path: &str) -> Result<Vec<(String, String, f64)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rows = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [query, passage, score] = fields[..] else {
            return Err(format!("{path} line {}: want query, passage, score", n + 1));
        };
        let score = score
            .trim()
            .parse::<f64>()
            .map_err(|e| format!("{path} line {}: {e}", n + 1))?;
        rows.push((query.to_string(), passage.to_string(), score));
    }
    if rows.is_empty() {
        return Err(format!("{path} holds no rows"));
    }
    Ok(rows)
}

fn run(args: &Args) -> Result<bool, String> {
    let model = load(args)?;
    let pool = Pool::new(args.threads, 1).map_err(|e| e.to_string())?;
    let mut all_match = true;
    for (i, (query, passage, want)) in rows(&args.reference)?.iter().enumerate() {
        let scored = pool
            .install(|probe| infer::score(&model, query, &[passage], args.batch_size, None, probe))
            .map_err(|e| e.to_string())?;
        let got = f64::from(scored[0].score);
        let gap = (got - want).abs();
        if gap > args.tolerance {
            all_match = false;
            println!(
                "row {}: score {got:.9}, reference {want:.9}, differs by {gap:.3e} > {}",
                i + 1,
                args.tolerance
            );
        } else {
            println!("row {}: score {got:.9}, reference {want:.9}: within", i + 1);
        }
    }
    if args.time > 0 {
        time(&model, &pool, args)?;
    }
    Ok(all_match)
}

/// R0's rerank load, timed: p50, p99 and the peak memory after the load.
fn time(model: &model::Model, pool: &Pool, args: &Args) -> Result<(), String> {
    let passage = "lorem ipsum dolor sit amet ".repeat(40)[..1024].to_string();
    let passages: Vec<&str> = (0..50).map(|_| passage.as_str()).collect();
    // Reset the peak past the load, so VmHWM is the inference's (Linux).
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let mut took = Vec::with_capacity(args.time);
    for _ in 0..args.time {
        let started = Instant::now();
        pool.install(|probe| {
            infer::score(
                model,
                "how does the borrow checker work",
                &passages,
                args.batch_size,
                None,
                probe,
            )
        })
        .map_err(|e| e.to_string())?;
        took.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    took.sort_by(f64::total_cmp);
    let at = |q: f64| took[((took.len() as f64 * q).ceil() as usize).clamp(1, took.len()) - 1];
    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .map(str::to_string)
        })
        .unwrap_or_else(|| "VmHWM: unknown".to_string());
    println!(
        "time: {} runs, 50 passages of 1024 bytes, threads {}, sub-batch {}: p50 {:.0} ms, p99 {:.0} ms, {hwm}",
        args.time,
        args.threads,
        args.batch_size,
        at(0.50),
        at(0.99)
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = match args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("parity: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("parity: {e}");
            ExitCode::from(2)
        }
    }
}
