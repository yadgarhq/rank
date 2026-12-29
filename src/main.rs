//! Wiring, and one decision worth naming: **the model is loaded BEFORE the
//! listener opens, and any failure refuses the boot.**
//!
//! `rank` calls no other module (D4, F8), so it has no lazy dependency to
//! dial. Its one dependency is the model, and the model is LOCAL: the pod pulls
//! the artifact by digest onto a read-only volume before this process starts
//! (ADR-1820). A missing directory, a digest mismatch or a model that does not
//! load is identical after a restart — a permanent deployment mistake — so
//! D69's rule applies and the process refuses to start rather than listen
//! with nothing to serve. A pod that is Ready is a pod whose model is loaded
//! and checked.
//!
//! **The TRANSPORT fails boot too.** A serving certificate that is missing,
//! undecodable or mismatched is a deployment mistake rather than an outage, and
//! listening in cleartext instead is the silent downgrade that rule exists to
//! remove, so there is no path here that does it.

use yadgar_rank::cache::ScoreCache;
use yadgar_rank::model::{self, Settings};
use yadgar_rank::rotate;
use yadgar_rank::serve;

/// Boot steps that would not fit here: see the module's own note on why a
/// binary-only module rather than more of this file.
mod boot;

/// One configuration knob, read from its ONE source, with no compiled-in
/// default behind it (ADR-0569).
///
/// This replaced `env_or(key, default)`, and the deletion is the point rather
/// than the rename: while the helper took a `default` argument, every knob in
/// this binary had somewhere for a fallback to live, and a fallback is invisible
/// at the point of use, survives an upgrade unnoticed, and makes the effective
/// setting depend on which layer a reader happens to inspect.
///
/// AN EMPTY VALUE REFUSES TOO, and with its own message. A set-but-empty
/// variable and an absent one collapsing into a single branch is a defect this
/// estate found three separate times in one week: Helm renders an unset value as
/// `""`, so the empty case is what a nulled chart value actually produces, and it
/// is the one an operator is most likely to hit. This repository has no
/// exception to the rule: every knob `rank` reads is required, and none of them
/// treats an empty value as a declared state.
fn env_required(key: &str) -> Result<String, String> {
    match std::env::var(key) {
        Ok(value) if !value.is_empty() => Ok(value),
        Ok(_) => Err(format!(
            "{key} is set but EMPTY. It has no compiled-in default (ADR-0569), so there is \
             nothing to fall back to. The chart renders it; a values override that nulls it \
             produces exactly this."
        )),
        Err(_) => Err(format!(
            "{key} is NOT SET. It has no compiled-in default (ADR-0569): this process reads \
             it from the environment alone and refuses to start rather than invent a value. \
             The chart renders it."
        )),
    }
}

/// A boot refusal, flattened through the estate's one error-chain walker
/// (ledger 733, ledger 740, ADR-0591) instead of a second copy.
///
/// The lifted `ServeTlsError::Unusable` keeps tonic's error as its `#[source]`
/// rather than flattening it into its own sentence, so a bare `to_string()` on
/// `serve::builder` would print only "the serving identity … is unusable" and
/// drop the reason. Every refusal renders through the same walk.
///
/// **NOT A SECOND FLATTENER.** The body is a call to
/// `yadgar_telemetry::diagnose::chain` and nothing else. It exists as a named
/// function only because `main` is a binary target: every `map_err` closure
/// inside it is unreachable from a test, so routing this one call through a
/// seam is what gives the property somewhere to be asserted. Reverting this
/// body to `error.to_string()` turns `a_refusal_carries_the_layer_below_its_head`
/// red.
fn refusal(error: &dyn std::error::Error) -> String {
    yadgar_telemetry::diagnose::chain(error)
}

/// The process entry point: run the service, and print a refusal as its SENTENCE.
///
/// **NOT `main() -> Result`** (ledger 1258). Rust prints a `main` that returns
/// `Err` with DEBUG, so even a refusal already converted to its sentence
/// arrived quoted and escaped — `Error: "LISTEN_TLS_ENABLED is set but …"` —
/// and a typed error that skipped the conversion arrived as its variant name.
/// ADR-0569 asks a refusal to name the knob and where it is set; an operator
/// reading a crash loop must get that as plain text. `tests/boot_message.rs`
/// runs the binary and holds it. Shape and wording follow `iam-db`'s `main`.
///
/// The exit status is unchanged: an `Err` from `main` exits 1, and so does
/// `ExitCode::FAILURE`. A drain — after SIGTERM or after a rotation — still
/// returns `Ok(())` and exits 0, which `tests/exit_chain.rs` holds (ledger 748).
#[tokio::main]
async fn main() -> std::process::ExitCode {
    match run().await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    boot::install_logging();

    // The listener's transport first: a misconfigured certificate is refused
    // before the model, which is the larger read, is touched.
    let tls = serve::from_env().map_err(|e| refusal(&e))?;
    let limits = serve::limits_from_env().map_err(|e| refusal(&e))?;
    let server = serve::builder(tls.as_ref(), &limits).map_err(|e| refusal(&e))?;

    // THE MODEL (K1). The settings are read whole before any file is, so a bad
    // family or pool size is refused without reading the model.
    let settings = Settings::from_env().map_err(|e| e.to_string())?;
    let model = model::load(&settings).map_err(|e| refusal(&e))?;
    let info = model.info().clone();
    tracing::info!(
        model_id = %info.id,
        family = %info.family,
        revision = %info.revision,
        digest = %info.digest,
        inference_threads = settings.threads,
        inference_concurrency = settings.concurrency,
        inference_batch_size = settings.batch_size,
        "rank model loaded"
    );

    // THE SCORE CACHE (K3): its four settings, and the Valkey hop when it is
    // enabled. A configuration mistake refuses the boot naming the variable;
    // an unreachable Valkey never does (the library dials in the background).
    let cache = ScoreCache::from_env().map_err(|e| refusal(&e))?;
    tracing::info!(enabled = cache.enabled(), "rank score cache");

    let config = rotate::Configuration::mounted();
    let watch_inputs = rotate::watch_set(tls.as_ref(), &cache, &config);
    let schedule = config.schedule().map_err(|e| e.to_string())?;

    boot::serve_until_drained(server, tls, model, cache, &settings, watch_inputs, schedule).await
}

#[cfg(test)]
mod tests {
    use super::{env_required, refusal};

    // Each test owns a UNIQUE key. `std::env` is process-global and `cargo test`
    // runs these on threads of one process, so tests sharing a variable name
    // would pass or fail depending on scheduling.

    /// The case a naive test omits, and the only one that proves the value is
    /// USED. A test that merely asserts "boot succeeds" passes just as happily
    /// with a compiled-in default still in place behind the read.
    #[test]
    fn a_set_value_is_returned_verbatim() {
        std::env::set_var("YADGAR_TEST_REQUIRED_PRESENT", "0.0.0.0:8080");
        assert_eq!(
            env_required("YADGAR_TEST_REQUIRED_PRESENT").as_deref(),
            Ok("0.0.0.0:8080")
        );
    }

    #[test]
    fn an_absent_knob_refuses_and_names_itself() {
        std::env::remove_var("YADGAR_TEST_REQUIRED_ABSENT");
        let err = env_required("YADGAR_TEST_REQUIRED_ABSENT").unwrap_err();
        assert!(
            err.contains("YADGAR_TEST_REQUIRED_ABSENT"),
            "the refusal must name the knob, got: {err}"
        );
        assert!(err.contains("NOT SET"), "got: {err}");
    }

    /// **THE CASE THAT DISCRIMINATES.** Helm renders an unset value as `""`, so
    /// a nulled chart value arrives here as set-but-empty rather than as absent.
    /// An implementation that collapses the two into one branch is the defect
    /// this estate found three separate times in one week, so the messages are
    /// asserted to DIFFER rather than merely to exist.
    #[test]
    fn an_empty_knob_refuses_with_its_own_message() {
        std::env::set_var("YADGAR_TEST_REQUIRED_EMPTY", "");
        std::env::remove_var("YADGAR_TEST_REQUIRED_EMPTY_ABSENT");
        let empty = env_required("YADGAR_TEST_REQUIRED_EMPTY").unwrap_err();
        let absent = env_required("YADGAR_TEST_REQUIRED_EMPTY_ABSENT").unwrap_err();
        assert!(empty.contains("set but EMPTY"), "got: {empty}");
        assert!(
            empty.replace("YADGAR_TEST_REQUIRED_EMPTY", "K")
                != absent.replace("YADGAR_TEST_REQUIRED_EMPTY_ABSENT", "K"),
            "empty and absent must not share one message"
        );
    }

    /// THE ONE THING LEDGER 733/740 IS ABOUT. `tonic::transport::Error`'s
    /// whole `Display` is the two words `transport error`, so a refusal that
    /// printed only the head would name no file, no key and no reason. What
    /// went wrong sits one layer BELOW it and is reachable only by walking
    /// `source()`. `rank` no longer dials anything, so the real error that
    /// used to drive this case is gone with the upstream.
    ///
    /// **BOTH RENDERINGS ARE ASSERTED, and the negative one is the point.** A
    /// test that only checked `refusal` contains the reason would pass against
    /// a `to_string()` that happened to carry it; asserting that `to_string()`
    /// does NOT is what shows the layer is genuinely lost, which is the
    /// finding rather than a matched absence.
    ///
    /// MUTATION: replace `refusal`'s body with `error.to_string()` and this
    /// fails.
    ///
    /// The error is a stand-in with exactly that shape: a head whose own
    /// sentence says nothing and the reason one `source()` hop below it.
    #[derive(Debug)]
    struct Head(Reason);
    #[derive(Debug)]
    struct Reason;
    impl std::fmt::Display for Head {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("transport error")
        }
    }
    impl std::fmt::Display for Reason {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("invalid peer certificate")
        }
    }
    impl std::error::Error for Head {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.0)
        }
    }
    impl std::error::Error for Reason {}

    #[test]
    fn a_refusal_carries_the_layer_below_its_head() {
        let error = Head(Reason);
        assert!(
            refusal(&error).contains("invalid peer certificate"),
            "the refusal must carry the layer below the head; got: {:?}",
            refusal(&error)
        );
        assert!(
            !error.to_string().contains("invalid peer certificate"),
            "if the head already carried the reason there would be nothing to walk for"
        );
    }
}
