# rank

The **rank** module: one cross-encoder reranking model, loaded at boot, served
over `yadgar.rank.v1.RankService` (ADR-1653). `recall` calls it to rerank the
union of its provider candidates. Stages K1 and K2 of
[`plans/the-recall-module.md`](https://github.com/yadgarhq/docs/blob/main/plans/the-recall-module.md)
ship boot, TLS, the model load and its digest check (K1), and `Rerank` (K2):
cross-encoder scores for up to 200 documents, in sub-batches of
`RANK_INFERENCE_BATCH_SIZE` pairs, on `RANK_INFERENCE_THREADS` threads under
`RANK_INFERENCE_CONCURRENCY` permits. A request that finds no permit before its
`grpc-timeout` answers `DEADLINE_EXCEEDED`. `examples/parity.rs` compares a
model's scores with a reference file; real-model parity is a manual run
(ADR-1659).

Decisions in [`yadgarhq/docs`](https://github.com/yadgarhq/docs): ADR-1654
(candle, pure Rust), ADR-1658 (the digest check at boot), ADR-1659 (tiny test
models), ADR-1820 (the model is a chart value; weights pulled by digest),
ADR-1656 (the model the parent chart names), D63 (musl, distroless), D70 (how
the protos get here).

## The model is a chart value, never a code constant

The chart value `model` names the model: `id`, `family`, `revision`, `digest`
and `artifact` (ADR-1820). No source file names a model;
`tests/no_model_constant.rs` holds `src/` to that.

- **The image holds no weights.** The model is a separate OCI artifact. The pod
  mounts it read-only at `model.dir` as a Kubernetes `image` volume, pulled by
  the content digest `model.artifact` pins, before the container starts. A model
  swap is a values change and a sync, with no image rebuild.
  `tests/containerfile.rs` refuses any `Containerfile` step that fetches or
  copies a model file.
- **Boot checks the files.** The binary reads every file the loader uses
  (`config.json`, `model.safetensors` and `tokenizer.json`; for `modernbert`
  also `1_Pooling/config.json` and the `config.json` and `model.safetensors` of
  `2_Dense`, `3_LayerNorm` and `4_Dense`), and recomputes the manifest digest:
  one line
  `<sha256>  <path>` per file, sorted by path, joined with `\n`, then SHA-256 of
  that text. A digest that differs from `model.digest` (`RANK_MODEL_SHA256`)
  refuses the boot, naming the directory and both digests.
- **Two families, one adapter each, each with its cross-encoder head.** `bert`
  loads candle's `BertModel`, then the pooler and a one-output `classifier`.
  `modernbert` loads candle's `ModernBert` through a config adapter
  (`rope_parameters` to the rope thetas candle reads) and a tensor-name adapter
  (the `model.` prefix), then the sentence-transformers head: `1_Pooling`,
  `2_Dense`, `3_LayerNorm` and a one-output `4_Dense`. Boot refuses any other
  family before it reads a file, refuses a model whose `config.json`
  `model_type` is not the family named, and refuses a head that cannot give
  one score per pair.
- **No native runtime.** The crate links no `ort`, `onig`, `torch-sys` or `tch`,
  and `esaxx-rs` has no `cpp` feature (D63, ADR-1654). `tests/assembly.rs` reads
  the dependency graph with `cargo tree` to hold that.

## It holds no store and calls no other module

There is no `sqlx` and no `yadgar-store` in this crate's dependency tree, and no
upstream: what `rank` serves is computed from the model alone (D4). The model
is local when the process starts, so every failure to load it refuses the boot:
a pod that is Ready has its model loaded and checked.

## SIGTERM, not SIGINT

Kubernetes ends a pod by sending **SIGTERM**, then waits out
`terminationGracePeriodSeconds` before SIGKILL. It never sends SIGINT. So
`yadgar_lifecycle::shutdown` listens for both, and it installs the handlers when
it is CALLED rather than when the future is first polled — a signal arriving in that
window would otherwise take SIGTERM's default disposition and kill the process
mid-request.

D23 sets the blast radius. Each caller holds ONE long-lived HTTP/2 connection, so
what a skipped drain loses is not a slice of traffic but everything that
connection was carrying.

**The drain is bounded now, because something other than a signal can start
one.** `rotate` ends the serve itself, and nothing outside the process bounds a
drain the process began: `terminationGracePeriodSeconds` never runs for a
self-exit, and tokio keeps its signal handler installed after the rotation arm
wins the `select!`, so a later SIGTERM is swallowed and only SIGKILL is left.
`yadgar_lifecycle::DRAIN_BUDGET` is 25s against the default 30s grace period; on
expiry the process logs an error and ends anyway. Its clock starts when shutdown
is REQUESTED, and the crate's `tests/drain.rs` is the regression that keeps a
budget measuring the server's whole life from coming back.

## A renewed certificate arrives by restart, not by reload

The serving certificate is read ONCE, when the listener is built, and `tonic`
cannot swap a running server's TLS configuration. So `rotate` hashes the files
boot read — the serving certificate, its key, the client CA under a verifying
mode, and `yadgarhq/config`'s mounted `shared.yaml` — and when one changes it
logs which, waits out this pod's splay, drains, and exits 0 (ADR-0523). The
watcher is `yadgar-lifecycle`'s; `rotate::watch_set` is the one expression
naming this service's material, and `tests/assembly.rs` calls the same function
`main.rs` does.

The model files are NOT watched. They arrive by digest on a read-only volume and
cannot change under a running pod; a new model is a new rollout.

## Installing

Install rank from the published OCI chart: `helm install rank oci://ghcr.io/yadgarhq/charts/rank --version <version>`. The release pins that chart to the image digest. The chart has no default for the model, the pool size or the resource requests: the parent chart names them.

A checkout of `chart/` renders `image.tag: latest`, a moving tag. Use a checkout for development only.

## Local development

```bash
make proto     # refresh the vendored protos from PROTO_VERSION (D70)
cargo test     # needs the two tiny test cross-encoders, below
```

`protoc` must be on `PATH` — types are generated, never hand-written (D16).

The model tests read two tiny random-weight cross-encoders, one per family,
from `RANK_TEST_MODEL_DIR_BERT` and `RANK_TEST_MODEL_DIR_MODERNBERT` (ADR-1659,
ADR-1820). They fail, never skip, when either is unset. CI builds both from
`.github/test-models/manifest`; locally, run `.github/test-models/generate.py`
for the weights and fetch the pinned tokenizer files the manifest lists, then
check each file against its digest.

## Configuration

| variable                                                 | required? — and what the chart renders                               |                                                                                                                                                                                                                                                                                                   |
| -------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `RANK_MODEL_DIR`                                         | required, no default — from `model.dir`                              | where the model artifact is mounted, read-only                                                                                                                                                                                                                                                    |
| `RANK_MODEL_ID`                                          | required, no default — from `model.id`                               | the model's name, as a response reports it                                                                                                                                                                                                                                                        |
| `RANK_MODEL_FAMILY`                                      | required, no default — from `model.family`                           | exactly `bert` or `modernbert`; anything else refuses to boot before a file is read                                                                                                                                                                                                               |
| `RANK_MODEL_REVISION`                                    | required, no default — from `model.revision`                         | the checkpoint revision the artifact was built from                                                                                                                                                                                                                                               |
| `RANK_MODEL_SHA256`                                      | required, no default — from `model.digest`                           | the manifest digest, 64 lowercase hex; a mismatch refuses to boot (ADR-1658)                                                                                                                                                                                                                      |
| `RANK_INFERENCE_THREADS`                                 | required, no default — from `inferenceThreads`                       | threads for inference; 1..=1024, as the chart bounds it                                                                                                                                                                                                                                           |
| `RANK_INFERENCE_CONCURRENCY`                             | required, no default — from `inferenceConcurrency`                   | requests inferring at once; 1..=1024, as the chart bounds it                                                                                                                                                                                                                                      |
| `RANK_INFERENCE_BATCH_SIZE`                              | required — from `inferenceBatchSize` (chart value 8)                 | pairs per forward pass, 1..=200 (DT-1)                                                                                                                                                                                                                                                            |
| `LISTEN`                                                 | required — `0.0.0.0:50052`, matching the chart's `containerPort`     | the gRPC address this service binds                                                                                                                                                                                                                                                               |
| `METRICS_LISTEN`                                         | required — `0.0.0.0:9090`                                            | the Prometheus endpoint (D67)                                                                                                                                                                                                                                                                     |
| `LISTEN_MAX_CONCURRENT_STREAMS`                          | required, no default — from `server.limits.maxConcurrentStreams`     | HTTP/2 streams per connection (ADR-1006); 1..=10000                                                                                                                                                                                                                                               |
| `LISTEN_KEEPALIVE_INTERVAL_SECS`                         | required, no default — from `server.limits.keepaliveIntervalSeconds` | idle-connection PING interval, seconds (ADR-1006); 1..=3600                                                                                                                                                                                                                                       |
| `LISTEN_KEEPALIVE_TIMEOUT_SECS`                          | required, no default — from `server.limits.keepaliveTimeoutSeconds`  | PING timeout, seconds (ADR-1006); 1..=600 and below the interval                                                                                                                                                                                                                                  |
| `LISTEN_MAX_HEADER_LIST_BYTES`                           | required, no default — from `server.limits.maxHeaderListBytes`       | largest HTTP/2 header list, bytes (ADR-1006); 1024..=1048576                                                                                                                                                                                                                                      |
| `LISTEN_MAX_CONNECTION_AGE_SECS`                         | required, no default — from `server.limits.maxConnectionAgeSeconds`  | how long a connection lives before the server sends GOAWAY, in seconds (ADR-1006); 1..=86400. Read by `yadgar-lifecycle` from v0.4.0 on; older releases ignore it                                                                                                                                 |
| `RUST_LOG`                                               | the binary falls back to `info` (an argued ADR-0569 exception)       | a DEFAULT, not `from_default_env`'s silence                                                                                                                                                                                                                                                       |
| `LISTEN_TLS_ENABLED`                                     | required, no default (ADR-0845) — from `tls.enabled`                 | exactly `1` (TLS) or `0` (cleartext); absent or anything else refuses to boot                                                                                                                                                                                                                     |
| `LISTEN_TLS_CERT_FILE`                                   | unset                                                                | PEM certificate this service PRESENTS                                                                                                                                                                                                                                                             |
| `LISTEN_TLS_KEY_FILE`                                    | unset                                                                | its private key                                                                                                                                                                                                                                                                                   |
| `LISTEN_TLS_CLIENT_AUTH`                                 | required, no default (ADR-0854) — from `tls.clientAuth`              | exactly `off`, `optional` or `required`: whether a CALLER's certificate is verified. Absent or anything else refuses to boot; `optional`/`required` with `LISTEN_TLS_ENABLED=0` refuses too                                                                                                       |
| `LISTEN_TLS_CLIENT_CA_FILE`                              | required by `optional`/`required` — from `tls.clientCaSecret`        | PEM bundle a caller's certificate is VERIFIED against; read at boot and watched (ADR-0523). Ignored, with a warning, under `off`                                                                                                                                                                  |
| `TLS_ROTATION_POLL_SECS` / `TLS_ROTATION_SPLAY_MAX_SECS` | deleted (step 2b)                                                    | no longer an environment variable. This binary reads the rotation schedule from `yadgarhq/config`'s `shared.yaml` (`tlsRotation.pollSeconds` / `splayMaxSeconds`), mounted at `/etc/yadgar/config/shared/shared.yaml`. No compiled-in default: an absent or empty knob refuses to boot (ADR-0569) |

Every enable flag is exactly the string `1` — a permissive parse is how a
setting meant to be off ends up on. A flag that is on with a file that is
missing, unreadable or unusable **refuses the boot naming the file**. It never
falls back to cleartext.

`RUST_LOG` is listed because the default is this binary's own, not the library's:
`EnvFilter::from_default_env()` with `RUST_LOG` unset enables NOTHING, and a
service nobody can observe is one D67 cannot measure either.
