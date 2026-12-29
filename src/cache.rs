//! The D17 compute cache (K3, ADR-1661): one score per (model, query,
//! document) pair, in the shared Valkey, through the D19 library.
//!
//! **THE LIBRARY OWNS EVERYTHING VALKEY.** `yadgar-cache` holds the hop (TLS,
//! the client leaf, the password), the key construction, the TTL on every
//! write, the per-call bound, the fault rule and the warning cadence. This
//! file names only what is `rank`'s: the namespace, the key parts and the
//! payload. No Valkey client code lives in this crate (K3).
//!
//! **THE KEY IS CONTENT-ADDRESSED.** Its parts are the model's checkpoint
//! SHA-256 (the manifest digest `RANK_MODEL_SHA256` names), the query and the
//! document text, hashed by the library to `yc1:rank:score:<64 hex>`. A new
//! model is a new digest, so it never reads an entry an old model wrote
//! (ADR-1661: "a model change never serves a stale entry"), and no query or
//! document text reaches Valkey in clear.
//!
//! **A FAULT COMPUTES.** Every lookup that is not a hit, a fault included, is
//! a miss to the caller, and a write that fails is dropped (ADR-1661: "A cache
//! failure degrades to computing the result. It never fails the request.").
//!
//! **THE PAYLOAD IS THE SCORE'S BITS.** Four bytes of the `f32` the model
//! gave, big-endian, then one byte for `truncated`. A hit is bit-identical to
//! the score it replaces, so the same request gives the same answer whether
//! it was served from the cache or computed.

use std::path::Path;
use std::time::Instant;

use yadgar_cache::{
    Bound, Cache, CacheSettings, ConfigError, Key, KeyBuilder, Kind, Lookup, Namespace,
    ValkeyConfig, WriteTicket,
};

use crate::infer::Scored;

/// The namespace of every key and metric (`yadgar_rank_cache_*`).
pub const NAMESPACE: &str = "rank";
/// The kind of every key: one score.
pub const KIND: &str = "score";
/// The prefix of the four `RANK_CACHE_*` variables.
pub const PREFIX: &str = "RANK";

/// The payload's length: the `f32` and the `truncated` byte.
const PAYLOAD_LEN: usize = 5;

fn names() -> (Namespace, Kind) {
    // Both are literals the library's charset admits; the unit tests below
    // build them, so a bad literal fails a test before it could fail a boot.
    let ns = Namespace::new(NAMESPACE).unwrap_or_else(|e| panic!("{NAMESPACE}: {e}"));
    let kind = Kind::new(KIND).unwrap_or_else(|e| panic!("{KIND}: {e}"));
    (ns, kind)
}

/// `rank`'s score cache.
#[derive(Debug)]
pub struct ScoreCache {
    cache: Cache,
    ns: Namespace,
    kind: Kind,
    /// The hop as configured; `None` when the cache is disabled, which has
    /// no hop and read no file.
    valkey: Option<ValkeyConfig>,
}

impl ScoreCache {
    /// From the process environment: `RANK_CACHE_*`, and the Valkey hop's
    /// variables when the cache is enabled. Needs a Tokio runtime.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(&|name| std::env::var(name).ok())
    }

    /// [`ScoreCache::from_env`] over any lookup. All four `RANK_CACHE_*`
    /// variables are required, the cache disabled or not (ADR-0569). A
    /// disabled cache reads no Valkey variable and never dials. A
    /// configuration mistake refuses the boot, naming the variable.
    pub fn from_lookup(lookup: &impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let settings = CacheSettings::from_lookup(PREFIX, lookup)?;
        if !settings.enabled() {
            return Ok(Self::disabled());
        }
        let valkey = ValkeyConfig::from_lookup(lookup)?;
        let (ns, kind) = names();
        Ok(Self {
            cache: Cache::new(ns.clone(), settings, valkey.clone()),
            ns,
            kind,
            valkey: Some(valkey),
        })
    }

    /// A cache that serves nothing and stores nothing: every pair computes.
    pub fn disabled() -> Self {
        let (ns, kind) = names();
        Self {
            cache: Cache::disabled(ns.clone()),
            ns,
            kind,
            valkey: None,
        }
    }

    /// Whether the cache is enabled.
    pub fn enabled(&self) -> bool {
        self.valkey.is_some()
    }

    /// The key of one pair: the checkpoint digest, the query, the text.
    pub fn key(&self, digest: &str, query: &str, text: &str) -> Key {
        KeyBuilder::new(&self.ns, &self.kind)
            .part(digest.as_bytes())
            .part(query.as_bytes())
            .part(text.as_bytes())
            .finish()
    }

    /// One read for all `keys`, bounded by the configured timeout and, when
    /// the caller sent one, by `deadline`. `None` is anything but a hit: a
    /// miss, a fault, a disabled cache, or a stored value that is not a
    /// payload this file wrote.
    pub async fn lookup(&self, keys: &[Key], deadline: Option<Instant>) -> Vec<Option<Scored>> {
        let bound = deadline.map_or(Bound::Timeout, Bound::Until);
        self.cache
            .get_many(keys, bound)
            .await
            .into_iter()
            .map(|lookup| match lookup {
                Lookup::Hit(bytes) => decode(&bytes),
                _ => None,
            })
            .collect()
    }

    /// Stores computed scores, on a spawned task. The caller does not wait:
    /// dropping the ticket leaves the write running, and a failed write is
    /// counted and dropped by the library.
    pub fn store(&self, entries: Vec<(Key, Scored)>) -> WriteTicket {
        self.cache.put_many(
            entries
                .into_iter()
                .map(|(key, scored)| (key, encode(scored)))
                .collect(),
        )
    }

    /// Resolves while the cache holds a connection. For tests and logs; gate
    /// nothing on it. Never resolves for a disabled cache.
    pub async fn ready(&self) {
        self.cache.ready().await;
    }

    /// Every file the library read at boot for the hop: the CA, the client
    /// certificate, the client key, the password. Empty when disabled.
    pub fn watched_files(&self) -> Vec<&Path> {
        self.valkey
            .as_ref()
            .map(ValkeyConfig::watched_files)
            .unwrap_or_default()
    }

    /// The client leaf `rank` presents to Valkey, when the hop is over TLS
    /// with one. `rotate::watch_set` reports it as the certificate presented.
    pub fn client_certificate(&self) -> Option<&Path> {
        self.valkey
            .as_ref()
            .and_then(ValkeyConfig::tls)
            .and_then(|tls| tls.client_certificate())
    }
}

/// The payload of one score.
pub fn encode(scored: Scored) -> Vec<u8> {
    let mut bytes = scored.score.to_be_bytes().to_vec();
    bytes.push(u8::from(scored.truncated));
    bytes
}

/// A payload back to a score; `None` for anything [`encode`] cannot have
/// written, which the caller then computes and overwrites.
pub fn decode(bytes: &[u8]) -> Option<Scored> {
    let bytes: &[u8; PAYLOAD_LEN] = bytes.try_into().ok()?;
    let truncated = match bytes[4] {
        0 => false,
        1 => true,
        _ => return None,
    };
    Some(Scored {
        score: f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    const DISABLED: [(&str, &str); 4] = [
        ("RANK_CACHE_ENABLED", "0"),
        ("RANK_CACHE_TTL_SECONDS", "3600"),
        ("RANK_CACHE_MAX_ENTRY_BYTES", "256"),
        ("RANK_CACHE_TIMEOUT_MS", "25"),
    ];

    #[test]
    fn a_payload_round_trips_bit_for_bit() {
        for scored in [
            Scored {
                score: -3.25,
                truncated: false,
            },
            Scored {
                score: f32::from_bits(0x3f80_0001),
                truncated: true,
            },
        ] {
            let back = decode(&encode(scored)).expect("decodes");
            assert_eq!(back.score.to_bits(), scored.score.to_bits());
            assert_eq!(back.truncated, scored.truncated);
        }
    }

    /// The format is pinned: `tests/cache.rs` seeds entries with it from
    /// outside the crate, so a change here is a change there.
    #[test]
    fn the_payload_is_the_big_endian_score_then_the_truncated_byte() {
        let bytes = encode(Scored {
            score: 1.0,
            truncated: true,
        });
        assert_eq!(bytes, [0x3f, 0x80, 0x00, 0x00, 0x01]);
    }

    #[test]
    fn a_value_this_file_did_not_write_is_not_a_hit() {
        assert!(decode(&[]).is_none());
        assert!(decode(&[0x3f, 0x80, 0x00, 0x00]).is_none());
        assert!(decode(&[0x3f, 0x80, 0x00, 0x00, 0x02]).is_none());
        assert!(decode(&[0x3f, 0x80, 0x00, 0x00, 0x00, 0x00]).is_none());
    }

    #[test]
    fn each_part_of_the_pair_changes_the_key() {
        let cache = ScoreCache::disabled();
        let base = cache.key("aa", "q", "t");
        assert_eq!(base, cache.key("aa", "q", "t"));
        assert_ne!(base, cache.key("bb", "q", "t"), "the digest is a part");
        assert_ne!(base, cache.key("aa", "Q", "t"), "the query is a part");
        assert_ne!(base, cache.key("aa", "q", "T"), "the text is a part");
        // Length-prefixed parts: moving a byte across a boundary is another key.
        assert_ne!(cache.key("aa", "qt", ""), cache.key("aa", "q", "t"));
        assert!(base.as_str().starts_with("yc1:rank:score:"), "{base}");
    }

    #[tokio::test]
    async fn a_disabled_cache_needs_all_four_variables_and_no_hop() {
        let cache = ScoreCache::from_lookup(&vars(&DISABLED)).expect("disabled parses");
        assert!(!cache.enabled());
        assert!(cache.watched_files().is_empty());
        assert!(cache.client_certificate().is_none());
        for missing in DISABLED.map(|(k, _)| k) {
            let rest: Vec<(&str, &str)> = DISABLED
                .into_iter()
                .filter(|(k, _)| *k != missing)
                .collect();
            let err = ScoreCache::from_lookup(&vars(&rest)).expect_err(missing);
            assert_eq!(err.variable(), missing);
        }
    }

    #[tokio::test]
    async fn an_enabled_cache_refuses_a_missing_hop_by_name() {
        let mut enabled = DISABLED;
        enabled[0] = ("RANK_CACHE_ENABLED", "1");
        let err = ScoreCache::from_lookup(&vars(&enabled)).expect_err("no hop configured");
        assert_eq!(err.variable(), "YADGAR_VALKEY_ADDR");
    }
}
