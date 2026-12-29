//! WHICH FILES THIS DEPLOYMENT WATCHES — the half of the rotation watcher that
//! is this service's own.
//!
//! The watcher's behaviour is `yadgar-lifecycle`'s and is tested there, against
//! the atomic `..data` swap kubelet really performs: that a change ends the
//! watch, that an identical-bytes swap does not, that an unreadable mount is
//! survived, that the leaf rather than the issuer is what the gauge reports.
//! None of that is repeated here. What is here is the claim only this repository
//! can make: **a `rank` configured this way reads exactly these files, so
//! exactly these files are watched.**
//!
//! **THE MUTANT THIS FILE EXISTS TO KILL.** The watch set used to be two builder
//! calls in `main.rs`, forty lines apart, and no test in this repository spawns
//! the binary — so deleting either compiled, passed the whole suite, and shipped
//! a process that would never notice that file rotating. The old
//! `tests/tls_rotation.rs` could not catch it: it rebuilt the same assembly by
//! hand, so `main.rs` and the test could disagree while both stayed green. Every
//! case below goes through [`yadgar_rank::rotate::watch_set`] — the SAME
//! function `main.rs` calls — so a member deleted from that list turns this red.
//!
//! CERTIFICATES ARE MINTED PER RUN, for the reason `tests/serve_tls.rs` gives: a
//! fixture key in the repository is a secret in the repository, and it expires on
//! a date nobody is watching.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, OnceLock};

use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};
use rcgen::{
    date_time_ymd, BasicConstraints, CertificateParams, CertifiedIssuer, DnType,
    ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose,
};

use yadgar_rank::cache::ScoreCache;
use yadgar_rank::rotate::{
    self, Configuration, Presented, CERTIFICATE_NOT_AFTER, WATCHED_FILES_UNREADABLE,
};
use yadgar_rank::serve::{self, ServerTls};

/// The leaf's expiry, and the issuing authority's — DELIBERATELY DIFFERENT and
/// deliberately a decade apart. cert-manager writes the leaf first and the chain
/// after it, so an implementation that parsed the LAST certificate in the file
/// would report an expiry ten years out.
const LEAF_NOT_AFTER: i64 = 1_813_017_600; // 2027-06-15T00:00:00Z

/// One generation of the mount: the file names the chart writes, and their
/// contents.
type Generation = Vec<(String, String)>;

/// A serving certificate and its key, and the CA bundle that issued it — a
/// whole mount's worth of files. `rank` calls no other module, so it presents
/// no client identity and holds no upstream bundle.
///
/// `tls.pem` holds the leaf FOLLOWED BY the authority that issued it, which is
/// the shape cert-manager writes.
fn generation(san: &str) -> Generation {
    let ca_key = KeyPair::generate().unwrap();
    let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    ca_params.not_after = date_time_ymd(2037, 6, 15);
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "yadgar-rank assembly test authority");
    let ca = CertifiedIssuer::self_signed(ca_params, ca_key).unwrap();

    let key = KeyPair::generate().unwrap();
    let mut params = CertificateParams::new(vec![san.to_string()]).unwrap();
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    params.not_after = date_time_ymd(2027, 6, 15);
    params.distinguished_name.push(DnType::CommonName, san);
    let leaf = params.signed_by(&key, &ca).unwrap();

    vec![
        ("tls.pem".to_string(), format!("{}{}", leaf.pem(), ca.pem())),
        ("tls-key.pem".to_string(), key.serialize_pem()),
        ("ca.pem".to_string(), ca.pem()),
    ]
}

/// A directory shaped the way kubelet shapes a mounted Secret.
///
/// ```text
///   <root>/..1234-5678/tls.pem
///   <root>/..data      -> ..1234-5678
///   <root>/tls.pem     -> ..data/tls.pem
/// ```
///
/// The service is handed `<root>/tls.pem` and never learns any of the rest,
/// which is exactly what the chart does: a DIRECTORY mount, never `subPath`,
/// because a `subPath` mount is a one-time copy kubelet never refreshes. The
/// shape is kept here even though nothing below rotates the mount, so that what
/// the configuration names is a symlink through `..data` — the path shape the
/// deployed process actually holds.
struct Mount {
    root: PathBuf,
}

impl Mount {
    fn new(files: &Generation) -> Self {
        let root = std::env::temp_dir().join(format!("yadgar-rank-assembly-{}", unique()));
        std::fs::create_dir(&root).unwrap();
        let generation = root.join(format!("..{}", unique()));
        std::fs::create_dir(&generation).unwrap();
        for (name, contents) in files {
            std::fs::write(generation.join(name), contents).unwrap();
        }
        std::os::unix::fs::symlink(generation.file_name().unwrap(), root.join("..data")).unwrap();
        for (name, _) in files {
            std::os::unix::fs::symlink(Path::new("..data").join(name), root.join(name)).unwrap();
        }
        Self { root }
    }

    /// The path the SERVICE is given — a symlink through `..data`.
    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
}

impl Drop for Mount {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// One reading of the clock per PROCESS, so two runs that the OS gave the same
/// recycled pid do not name the same files. It varies per run and never
/// within one, which is what leaves [`unique`] with exactly one varying part
/// (same mechanism as `tests/serve_tls.rs::run_id`, ledger 707/710).
fn run_id() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    })
}

/// A name no other case in this run can collide with, unique within this
/// process by CONSTRUCTION.
///
/// **THE CLOCK IS NOT A UNIQUENESS SOURCE ACROSS THREADS** — tests in this
/// binary share a pid and run on threads, so two concurrent nanosecond
/// readings can land on the same value and collide (ledger 531, ledger 707,
/// ledger 710). The counter is the ONLY part that varies within a run.
fn unique() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        run_id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

/// THE CONCURRENT PROPERTY (ledger 710, same mechanism as ledger 707's
/// `tests/serve_tls.rs::concurrent_names_are_all_distinct`): a clock read is
/// not a nonce across threads. Tests in this binary share a pid and run on
/// threads, so two concurrent calls to `unique()` can read the same
/// nanosecond and collide — and `Mount`/its config counterpart then share a
/// directory, one `Drop` deletes it, and the other fails with `NotFound`.
#[test]
fn concurrent_names_are_all_distinct() {
    const THREADS: usize = 16;
    const PER_THREAD: usize = 2000;

    let start = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                start.wait();
                (0..PER_THREAD).map(|_| unique()).collect::<Vec<_>>()
            })
        })
        .collect();

    let all: Vec<String> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    let distinct: HashSet<&String> = all.iter().collect();
    assert_eq!(
        distinct.len(),
        THREADS * PER_THREAD,
        "{} of {} names collided across {THREADS} threads",
        THREADS * PER_THREAD - distinct.len(),
        THREADS * PER_THREAD
    );
}

/// The mounted document `yadgarhq/config` renders into the `shared` ConfigMap
/// (step 2a) — under its OWN root, never [`Mount`]'s, because the two
/// ConfigMaps land in separate directories in the real deployment and nothing
/// here should suggest otherwise.
fn configuration(body: &str) -> Configuration {
    let root = std::env::temp_dir().join(format!("yadgar-rank-assembly-config-{}", unique()));
    std::fs::create_dir_all(root.join("shared")).unwrap();
    std::fs::write(root.join("shared").join("shared.yaml"), body).unwrap();
    Configuration::under(root)
}

/// The listener's transport as a DEPLOYMENT states it — through the same
/// variables the chart renders, with client auth `off`.
///
/// **Built from the configuration rather than from paths spelled out here.** A
/// helper naming five paths would prove only that the watcher watches what it is
/// handed; going through `from_lookup` proves that a deployment's CONFIGURATION
/// puts them there, which is the half that can silently be wrong.
fn listener_tls(mount: &Mount) -> ServerTls {
    listener_with(mount, "off", None)
}

/// The same with client auth `mode` and, when given, the client CA bundle at
/// `client_ca` inside the mount.
fn listener_with(mount: &Mount, mode: &str, client_ca: Option<&str>) -> ServerTls {
    let mut vars = vec![
        ("LISTEN_TLS_ENABLED".to_string(), "1".to_string()),
        (
            "LISTEN_TLS_CERT_FILE".to_string(),
            mount.path("tls.pem").display().to_string(),
        ),
        (
            "LISTEN_TLS_KEY_FILE".to_string(),
            mount.path("tls-key.pem").display().to_string(),
        ),
        ("LISTEN_TLS_CLIENT_AUTH".to_string(), mode.to_string()),
    ];
    if let Some(name) = client_ca {
        vars.push((
            "LISTEN_TLS_CLIENT_CA_FILE".to_string(),
            mount.path(name).display().to_string(),
        ));
    }
    serve::from_lookup(move |k| vars.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
        .expect("a complete configuration")
        .expect("the flag is set")
}

/// THE CLIENT CA JOINS THE WATCH SET WHEN A VERIFYING MODE READS IT (B-U5,
/// ADR-0523): a rotated authority must restart this pod exactly as a rotated
/// leaf does, or callers holding leaves from the new authority are refused
/// until something else restarts it. Under `off` the CA is neither read nor
/// watched — a Secret staged ahead of the flip changes nothing.
#[test]
fn a_verifying_listener_watches_its_client_ca_and_off_does_not() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");

    for mode in ["optional", "required"] {
        let listener = listener_with(&mount, mode, Some("ca.pem"));
        assert_eq!(
            rotate::watch_set(Some(&listener), &ScoreCache::disabled(), &config).watched(),
            vec![
                mount.path("tls.pem").as_path(),
                mount.path("tls-key.pem").as_path(),
                mount.path("ca.pem").as_path(),
                config.path(),
            ],
            "a verifying listener reads its leaf, its key and the client CA bundle"
        );
    }

    let off = listener_with(&mount, "off", Some("ca.pem"));
    assert_eq!(
        rotate::watch_set(Some(&off), &ScoreCache::disabled(), &config).watched(),
        vec![
            mount.path("tls.pem").as_path(),
            mount.path("tls-key.pem").as_path(),
            config.path(),
        ],
        "an `off` listener does not read the client CA, so it does not watch it"
    );
}

/// EVERY FILE THE CONFIGURATION NAMED IS IN THE WATCH SET, IN ORDER, AND NOTHING
/// ELSE.
///
/// This is the assertion the whole lift was for. Delete `&listener` or
/// `config` from the list in `rotate::watch_set` and this case goes red;
/// before the lift the equivalent edit in `main.rs` was a mutant nothing killed.
///
/// **THE MOUNTED CONFIGURATION DOCUMENT IS LAST**, which is what `watch_set`'s
/// fold produces now that step 2a joins it to the set unconditionally.
#[test]
fn the_watch_set_holds_every_file_this_deployment_configured() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");

    assert_eq!(
        rotate::watch_set(
            Some(&listener_tls(&mount)),
            &ScoreCache::disabled(),
            &config
        )
        .watched(),
        vec![
            mount.path("tls.pem").as_path(),
            mount.path("tls-key.pem").as_path(),
            config.path(),
        ],
        "a fully configured `rank` watches three files: the listener's leaf and its key, \
         and the mounted configuration document every service now watches (step 2a). The \
         model files are read at boot and not watched: they arrive by digest on an \
         immutable volume (`src/model/files.rs`, ADR-0523-UNWATCHED)"
    );
}

/// THE SCORE CACHE'S HOP FILES JOIN THE WATCH SET (K3; the cache plan, CP3).
/// `yadgar-cache` reads the Valkey CA, the client leaf, its key and the
/// password once, at boot, inside the library, where `boot-reads-watched`
/// cannot see the reads. So this case is what holds them to the set: every
/// path `ValkeyConfig::watched_files()` names is watched, between the
/// listener's material and the mounted document, and the client leaf is
/// reported as the certificate `rank` presents. A disabled cache adds nothing.
#[tokio::test]
async fn an_enabled_cache_watches_every_file_its_hop_read() {
    let mut files = generation("rank");
    files.push(("password".to_string(), "s3cret\n".to_string()));
    let mount = Mount::new(&files);
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");
    let vars: Vec<(String, String)> = [
        ("RANK_CACHE_ENABLED", "1".to_string()),
        ("RANK_CACHE_TTL_SECONDS", "3600".to_string()),
        ("RANK_CACHE_MAX_ENTRY_BYTES", "256".to_string()),
        ("RANK_CACHE_TIMEOUT_MS", "25".to_string()),
        // Nothing listens there; the warm-up's dials fail and nothing waits.
        ("YADGAR_VALKEY_ADDR", "127.0.0.1:1".to_string()),
        ("VALKEY_TLS_ENABLED", "1".to_string()),
        (
            "VALKEY_TLS_CA_FILE",
            mount.path("ca.pem").display().to_string(),
        ),
        (
            "VALKEY_TLS_CLIENT_CERT_FILE",
            mount.path("tls.pem").display().to_string(),
        ),
        (
            "VALKEY_TLS_CLIENT_KEY_FILE",
            mount.path("tls-key.pem").display().to_string(),
        ),
        (
            "YADGAR_VALKEY_PASSWORD_FILE",
            mount.path("password").display().to_string(),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let cache = ScoreCache::from_lookup(&|name| {
        vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
    })
    .expect("an enabled cache over TLS");

    let hop: Vec<PathBuf> = cache
        .watched_files()
        .into_iter()
        .map(Path::to_path_buf)
        .collect();
    assert_eq!(
        hop,
        vec![
            mount.path("ca.pem"),
            mount.path("tls.pem"),
            mount.path("tls-key.pem"),
            mount.path("password"),
        ],
        "the library names the four files its hop read"
    );
    let inputs = rotate::watch_set(None, &cache, &config);
    let mut expected: Vec<&Path> = hop.iter().map(PathBuf::as_path).collect();
    expected.push(config.path());
    assert_eq!(inputs.watched(), expected, "each of them is watched");
    assert_eq!(
        inputs.not_after(Presented::Client),
        Some(LEAF_NOT_AFTER),
        "the client leaf is reported as the certificate rank presents to Valkey"
    );

    assert_eq!(
        rotate::watch_set(None, &ScoreCache::disabled(), &config).watched(),
        vec![config.path()],
        "a disabled cache has no hop and adds nothing"
    );
}

/// THE CERTIFICATE IS FIRST, because it is the one the gauge and the
/// fingerprints speak for — and this service presents no client leaf.
#[test]
fn each_certificate_is_reported_as_the_one_it_is() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");
    let inputs = rotate::watch_set(
        Some(&listener_tls(&mount)),
        &ScoreCache::disabled(),
        &config,
    );

    assert_eq!(
        inputs.watched().first(),
        Some(&mount.path("tls.pem").as_path())
    );
    assert_eq!(inputs.not_after(Presented::Serving), Some(LEAF_NOT_AFTER));
    assert_eq!(inputs.not_after(Presented::Client), None);
}

/// EACH HALF CONTRIBUTES ON ITS OWN, AND THE MOUNTED DOCUMENT IS THE ONE MEMBER
/// NEITHER HALF CAN DROP.
///
/// It also pins the cleartext default: with neither TLS setting configured this
/// process watches only the mounted configuration document (step 2a) — never
/// nothing, now that every service mounts `shared.yaml` unconditionally — and
/// `rotate::watch` idles until an operator edits that file. `iam` differs too —
/// its enrolment CA (D73) is watched even on a cleartext install, and its chart
/// ships a default for it.
#[test]
fn each_configured_half_contributes_on_its_own() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");

    assert_eq!(
        rotate::watch_set(None, &ScoreCache::disabled(), &config).watched(),
        vec![config.path()],
        "with neither TLS setting configured, the mounted configuration document is the \
         only thing watched — it is unconditional, unlike the TLS material either side of it"
    );

    assert_eq!(
        rotate::watch_set(
            Some(&listener_tls(&mount)),
            &ScoreCache::disabled(),
            &config
        )
        .watched(),
        vec![
            mount.path("tls.pem").as_path(),
            mount.path("tls-key.pem").as_path(),
            config.path(),
        ],
        "a listener reads its certificate and the key belonging to it, plus the mounted \
         document"
    );
}

/// THE GAUGE THIS PROCESS PUBLISHES SAYS `service = "rank"`.
///
/// The metric NAME belongs to the crate and is asserted there. What belongs here
/// is the label a dashboard selects this service on: `SERVICE` is a constant in
/// `rotate`, and a value that drifted would blank a panel with nothing failing.
///
/// A plain `#[test]`: `with_local_recorder` is thread-local and
/// `export_not_after` is synchronous, so there is no runtime to involve.
#[test]
fn the_gauge_names_this_service_and_each_certificate_it_holds() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");
    let recorder = DebuggingRecorder::new();
    let snapshotter: Snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        rotate::watch_set(
            Some(&listener_tls(&mount)),
            &ScoreCache::disabled(),
            &config,
        )
        .export_not_after()
    });

    let emitted = snapshotter.snapshot().into_vec();
    // A metrics-util built against another `metrics` major links a SECOND
    // facade: everything compiles, nothing is captured, and the assertions below
    // would pass vacuously against an empty snapshot.
    assert_eq!(
        emitted.len(),
        1,
        "one gauge per certificate this process loaded, and nothing else — check \
         for a duplicate `metrics` crate"
    );

    let mut seen: Vec<(Vec<(String, String)>, f64)> = emitted
        .iter()
        .map(|(composite, _unit, _description, value)| {
            let key = composite.key();
            assert_eq!(key.name(), CERTIFICATE_NOT_AFTER);
            let labels = key
                .labels()
                .map(|l| (l.key().to_string(), l.value().to_string()))
                .collect();
            let seconds = match value {
                DebugValue::Gauge(seconds) => seconds.into_inner(),
                other => panic!("expected a gauge, got {other:?}"),
            };
            (labels, seconds)
        })
        .collect();
    seen.sort_by(|a, b| a.0.cmp(&b.0));

    assert_eq!(
        seen,
        vec![(
            vec![
                ("service".to_string(), "rank".to_string()),
                ("kind".to_string(), "serving".to_string()),
            ],
            LEAF_NOT_AFTER as f64
        )],
        "the gauge carries the expiry of the serving leaf"
    );
}

/// THE UNREADABLE-FILES GAUGE REACHES THE FACADE THIS BINARY EXPORTS FROM, AND
/// A ZERO IS ONE OF ITS VALUES.
///
/// `yadgar-lifecycle` v0.1.2 added `yadgar_rotation_watched_files_unreadable`
/// and the crate tests what it counts. What only this repository can say is that
/// the series a dashboard would select — this service's name, on this service's
/// own watch set — is the one that arrives, and that it arrives when NOTHING is
/// wrong. A gauge appearing only on the bad day cannot be told apart from an
/// exporter that is not running.
///
/// **THE FILE REMOVED HERE IS THE SERVING KEY.** It carries no expiry of its
/// own, so the case above cannot speak for it at all.
///
/// **NOTHING IS REGISTERED FOR IT AT THE SERVICE END, and this is the check that
/// says so rather than an assumption.** `yadgar_telemetry::metrics::install_prometheus`
/// installs `PrometheusBuilder::new()` with no allow-list and no idle timeout,
/// and `metrics-exporter-prometheus`'s `render` walks the gauge snapshot and
/// consults `descriptions` only for the `# HELP` line — so an undescribed gauge
/// renders, and no `describe_gauge!` call is needed here.
///
/// A plain `#[test]`, for the reason the case above gives.
#[test]
fn the_unreadable_gauge_carries_this_service_and_is_published_at_zero_too() {
    let mount = Mount::new(&generation("rank"));
    let config = configuration("tlsRotation:\n  pollSeconds: 17\n  splayMaxSeconds: 941\n");
    let inputs = rotate::watch_set(
        Some(&listener_tls(&mount)),
        &ScoreCache::disabled(),
        &config,
    );

    let recorder = DebuggingRecorder::new();
    let snapshotter: Snapshotter = recorder.snapshotter();
    let gone = mount.path("tls-key.pem");

    let (nothing_wrong, at_zero, one_gone, at_one) =
        metrics::with_local_recorder(&recorder, || {
            let nothing_wrong = inputs.export_unreadable();
            let at_zero = snapshotter.snapshot().into_vec();
            std::fs::remove_file(&gone).expect("the mount is this test's own");
            let one_gone = inputs.export_unreadable();
            let at_one = snapshotter.snapshot().into_vec();
            (nothing_wrong, at_zero, one_gone, at_one)
        });

    assert!(
        nothing_wrong.is_empty(),
        "every file the watch set names is readable: {nothing_wrong:?}"
    );
    assert_eq!(
        one_gone,
        vec![gone.display().to_string()],
        "the serving key was removed, so it is the one unreadable file and the two \
         beside it are not"
    );

    for (emitted, expected) in [(at_zero, 0.0_f64), (at_one, 1.0_f64)] {
        // A metrics-util built against another `metrics` major links a SECOND
        // facade: everything compiles, nothing is captured, and the assertions
        // below would pass vacuously against an empty snapshot.
        assert_eq!(
            emitted.len(),
            1,
            "one series for the whole watch set, labelled by service and by nothing \
             per-path — check for a duplicate `metrics` crate"
        );
        let (composite, _unit, _description, value) = &emitted[0];
        let key = composite.key();
        assert_eq!(key.name(), WATCHED_FILES_UNREADABLE);
        let labels: Vec<(String, String)> = key
            .labels()
            .map(|l| (l.key().to_string(), l.value().to_string()))
            .collect();
        assert_eq!(
            labels,
            vec![("service".to_string(), "rank".to_string())],
            "a path label would make this metric's cardinality a property of a \
             deployment's configuration"
        );
        match value {
            DebugValue::Gauge(count) => assert_eq!(count.into_inner(), expected),
            other => panic!("expected a gauge, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// THE CHART'S mountPath MUST AGREE WITH WHAT THE BINARY READS.
//
// Before v0.2.0, `Schedule::from_lookup` answered an unmatched key with a
// DEFAULT rather than an error, so a variable nobody read was silent in both
// directions — and this file used to derive the chart's env-var spelling from
// the TEMPLATE and feed it straight to that reader, a real coupling test. Both
// `from_lookup` and `from_env` are deleted from `yadgar-lifecycle` now, and
// this binary reads `rotate::Configuration::mounted()` instead (`main.rs`), so
// that particular coupling has nothing left to assert.
//
// STEP 2B (MIGRATION_NOTES.md, ADR-0569/ADR-0570) deleted the chart's two
// TLS_ROTATION_* environment variables, and with them the guard test that kept
// the chart rendering both for the OLD binary while this release's digest was
// still in flight to `yadgarhq/argocd`. That guard's job ended the moment the
// digest landed; it is not a coupling this binary needs to keep passing.
//
// WHAT STILL HAS TO HOLD: the chart's `mountPath` must keep agreeing with the
// path the binary reads, which `yadgarhq/config`'s README calls out by name
// ("The mount path and that constant must agree. They disagree LOUDLY") —
// asserted below by deriving the expected path from `Configuration::mounted()`
// itself, so a rename in `yadgar-lifecycle` turns this red rather than
// agreeing with a copy of itself.
// ---------------------------------------------------------------------------

/// The template this service is deployed from, read at COMPILE TIME so this can
/// never pass against a chart that is not in the tree.
const DEPLOYMENT: &str = include_str!("../chart/templates/deployment.yaml");

/// THE CHART'S `mountPath` AND THE PATH THIS BINARY ACTUALLY READS MUST AGREE.
///
/// `yadgarhq/config`'s README states the safety property by name: "The mount
/// path and that constant must agree. They disagree LOUDLY — a mismatch
/// produces a refusal naming the path this process looked in." Naming the
/// expected path a second time here would agree with itself for ever, so it is
/// derived from `Configuration::mounted()` — the exact call `main.rs` makes —
/// and a rename inside `yadgar-lifecycle` turns this red instead.
#[test]
fn the_chart_mounts_the_shared_configmap_where_this_binary_looks_for_it() {
    let mounted = Configuration::mounted();
    let shared_dir = mounted
        .path()
        .parent()
        .expect("the mounted document has a parent directory")
        .display()
        .to_string();

    assert!(
        DEPLOYMENT
            .lines()
            .any(|line| line.trim() == format!("mountPath: {shared_dir}")),
        "yadgar_lifecycle::rotate::Configuration::mounted() reads {}, but no volumeMount in \
         this chart's deployment.yaml names {shared_dir} as its mountPath — a pod would exit \
         at boot naming a path this chart never mounts",
        mounted.path().display()
    );
}

// ---------------------------------------------------------------------------
// THE DEPENDENCY GRAPH LINKS NO C OR C++ INFERENCE OR TOKENIZER RUNTIME (D4,
// D63, F6, ADR-1654), AND NO STORE.
//
// `cargo tree` runs against the musl target the image builds for, as well as
// the host: a dependency gated on a target would be invisible to a host-only
// graph. `--locked`, so the graph is the one `Cargo.lock` pins and not one
// cargo resolved for this run.
// ---------------------------------------------------------------------------

/// `cargo tree` with `args`, for every target, exit status and stdout.
fn cargo_tree(args: &[&str]) -> (bool, String) {
    let cargo = std::env::var("CARGO").expect("cargo test sets CARGO");
    let out = std::process::Command::new(cargo)
        .args(["tree", "--locked", "--target", "all", "--manifest-path"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
        .args(args)
        .output()
        .expect("cargo tree could not be started");
    (
        out.status.success(),
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    )
}

#[test]
fn the_crate_links_no_store_and_no_native_inference_or_tokenizer_runtime() {
    // Every edge kind cargo tree shows by default: normal, build and dev.
    let (ok, tree) = cargo_tree(&["--prefix", "none"]);
    assert!(ok, "cargo tree failed: {tree}");
    let crates: HashSet<&str> = tree
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert!(
        crates.contains("candle-core") && crates.contains("tokenizers"),
        "a graph without the inference crates would pass every check below: {crates:?}"
    );
    for forbidden in [
        "sqlx",
        "yadgar-store",
        "ort",
        "ort-sys",
        "onig_sys",
        "onig",
        "torch-sys",
        "tch",
    ] {
        assert!(
            !crates.contains(forbidden),
            "{forbidden} is in the dependency graph"
        );
    }
}

#[test]
fn esaxx_has_no_cpp_feature() {
    let (ok, tree) = cargo_tree(&["--edges", "features", "--invert", "esaxx-rs"]);
    assert!(ok, "cargo tree failed: {tree}");
    assert!(
        tree.contains("esaxx-rs"),
        "the inverted tree names its root; an empty answer proves nothing: {tree}"
    );
    assert!(
        !tree.contains("esaxx-rs feature \"cpp\""),
        "the C++ suffix-array build is on: {tree}"
    );
}
