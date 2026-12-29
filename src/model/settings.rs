//! The eight `RANK_*` variables that name the model and size the pool.
//!
//! **NO COMPILED-IN DEFAULT for any of them (ADR-0569).** The chart renders
//! each from a schema-declared value, and an absent or empty one refuses the
//! boot, naming the variable and the chart value an operator edits. Nothing
//! here touches the filesystem, so a bad family or pool size is refused before
//! any model file is read.

use std::fmt;
use std::path::PathBuf;

/// Where the pod mounts the model (`model.dir`).
pub const MODEL_DIR: &str = "RANK_MODEL_DIR";
/// The model's name, as the response reports it (`model.id`).
pub const MODEL_ID: &str = "RANK_MODEL_ID";
/// Which family adapter loads it (`model.family`, ADR-1820).
pub const MODEL_FAMILY: &str = "RANK_MODEL_FAMILY";
/// The checkpoint revision the artifact was built from (`model.revision`).
pub const MODEL_REVISION: &str = "RANK_MODEL_REVISION";
/// The manifest digest the model must have (`model.digest`, ADR-1658).
pub const MODEL_SHA256: &str = "RANK_MODEL_SHA256";
/// Threads for inference (`inferenceThreads`).
pub const INFERENCE_THREADS: &str = "RANK_INFERENCE_THREADS";
/// Requests inferring at once (`inferenceConcurrency`).
pub const INFERENCE_CONCURRENCY: &str = "RANK_INFERENCE_CONCURRENCY";
/// Pairs per forward pass (`inferenceBatchSize`, DT-1).
pub const INFERENCE_BATCH_SIZE: &str = "RANK_INFERENCE_BATCH_SIZE";

/// The most inference threads, and the most inference permits: the bound
/// `chart/values.schema.json` and `templates/render-checks.yaml` give
/// `inferenceThreads` and `inferenceConcurrency`, so the binary and the chart
/// refuse the same values.
pub const MAX_POOL_SIZE: usize = 1024;

/// The largest sub-batch: the request limit, 200 documents (DT-1).
pub const MAX_BATCH_SIZE: usize = 200;

/// Each variable and the chart value that renders it, in the order boot reads
/// them. `Settings::from_lookup` reads them by index, in this order.
pub const VARIABLES: [(&str, &str); 8] = [
    (MODEL_DIR, "model.dir"),
    (MODEL_ID, "model.id"),
    (MODEL_FAMILY, "model.family"),
    (MODEL_REVISION, "model.revision"),
    (MODEL_SHA256, "model.digest"),
    (INFERENCE_THREADS, "inferenceThreads"),
    (INFERENCE_CONCURRENCY, "inferenceConcurrency"),
    (INFERENCE_BATCH_SIZE, "inferenceBatchSize"),
];

/// The model families this build can load (ADR-1820). Adding one is a code
/// change; choosing a model within one is a values change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `BertModel` with the pooler and the classifier head (F6).
    Bert,
    /// `ModernBert`, with the config and tensor-name adapters and the
    /// four-module head (F6).
    ModernBert,
}

impl Family {
    /// The spelling the chart value and `config.json`'s `model_type` use.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::ModernBert => "modernbert",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "bert" => Some(Self::Bert),
            "modernbert" => Some(Self::ModernBert),
            _ => None,
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What boot was told about the model and the pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub dir: PathBuf,
    pub id: String,
    pub family: Family,
    pub revision: String,
    /// Lowercase hex, 64 digits.
    pub sha256: String,
    pub threads: usize,
    pub concurrency: usize,
    pub batch_size: usize,
}

/// Why the settings were refused. Every sentence starts with the variable, and
/// names the chart value that renders it.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error(
        "{var} is NOT SET. It has no compiled-in default (ADR-0569): this process reads it \
         from the environment alone and refuses to start rather than invent a value. The \
         chart renders it from `{chart}`."
    )]
    Unset {
        var: &'static str,
        chart: &'static str,
    },
    #[error(
        "{var} is set but EMPTY. It has no compiled-in default (ADR-0569), so there is \
         nothing to fall back to. The chart renders it from `{chart}`; a values override \
         that nulls it produces exactly this."
    )]
    Empty {
        var: &'static str,
        chart: &'static str,
    },
    #[error(
        "{MODEL_FAMILY} is \"{value}\", which is not a supported model family. This build \
         loads `bert` and `modernbert` (ADR-1820); adding a family is a code change. Set \
         `model.family`."
    )]
    Family { value: String },
    #[error(
        "{MODEL_SHA256} is \"{value}\", which is not a SHA-256: 64 lowercase hex digits. It \
         is the model's manifest digest, rendered from `model.digest`."
    )]
    Digest { value: String },
    #[error("{var} is \"{value}\", which is not {wanted}. Set `{chart}`.")]
    Number {
        var: &'static str,
        chart: &'static str,
        value: String,
        wanted: String,
    },
}

impl Settings {
    /// The settings in the process environment.
    pub fn from_env() -> Result<Self, SettingsError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// The settings `lookup` answers, refusing the first one that is absent,
    /// empty or out of range.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, SettingsError> {
        let get = |index: usize| -> Result<String, SettingsError> {
            let (var, chart) = VARIABLES[index];
            match lookup(var) {
                None => Err(SettingsError::Unset { var, chart }),
                Some(value) if value.is_empty() => Err(SettingsError::Empty { var, chart }),
                Some(value) => Ok(value),
            }
        };
        let dir = PathBuf::from(get(0)?);
        let id = get(1)?;
        let family_value = get(2)?;
        let family = Family::parse(&family_value).ok_or(SettingsError::Family {
            value: family_value,
        })?;
        let revision = get(3)?;
        let sha256 = get(4)?;
        if sha256.len() != 64
            || !sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(SettingsError::Digest { value: sha256 });
        }
        let threads = number(VARIABLES[5], &get(5)?, MAX_POOL_SIZE)?;
        let concurrency = number(VARIABLES[6], &get(6)?, MAX_POOL_SIZE)?;
        let batch_size = number(VARIABLES[7], &get(7)?, MAX_BATCH_SIZE)?;
        Ok(Self {
            dir,
            id,
            family,
            revision,
            sha256,
            threads,
            concurrency,
            batch_size,
        })
    }
}

/// A whole number from 1 to `max`, for the variable and chart value given.
fn number(
    (var, chart): (&'static str, &'static str),
    value: &str,
    max: usize,
) -> Result<usize, SettingsError> {
    match value.parse::<usize>() {
        Ok(n) if (1..=max).contains(&n) => Ok(n),
        _ => Err(SettingsError::Number {
            var,
            chart,
            value: value.to_string(),
            wanted: format!("a whole number from 1 to {max}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Vec<(&'static str, String)> {
        vec![
            (MODEL_DIR, "/models/rank".to_string()),
            (MODEL_ID, "org/name".to_string()),
            (MODEL_FAMILY, "modernbert".to_string()),
            (MODEL_REVISION, "abc".to_string()),
            (MODEL_SHA256, "a".repeat(64)),
            (INFERENCE_THREADS, "2".to_string()),
            (INFERENCE_CONCURRENCY, "1".to_string()),
            (INFERENCE_BATCH_SIZE, "8".to_string()),
        ]
    }

    fn parse(vars: &[(&'static str, String)]) -> Result<Settings, SettingsError> {
        Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
    }

    #[test]
    fn a_complete_environment_is_read_verbatim() {
        let settings = parse(&full()).unwrap();
        assert_eq!(settings.family, Family::ModernBert);
        assert_eq!(settings.dir, PathBuf::from("/models/rank"));
        assert_eq!(
            (settings.threads, settings.concurrency, settings.batch_size),
            (2, 1, 8)
        );
    }

    #[test]
    fn each_refusal_names_the_chart_value() {
        for (var, chart) in VARIABLES {
            let vars: Vec<_> = full().into_iter().filter(|(k, _)| *k != var).collect();
            let error = parse(&vars).unwrap_err().to_string();
            assert!(error.starts_with(&format!("{var} is NOT SET")), "{error}");
            assert!(error.contains(&format!("`{chart}`")), "{error}");
        }
    }

    #[test]
    fn a_digest_that_is_not_64_lowercase_hex_is_refused() {
        for bad in ["A".repeat(64), "a".repeat(63), "g".repeat(64)] {
            let mut vars = full();
            vars.retain(|(k, _)| *k != MODEL_SHA256);
            vars.push((MODEL_SHA256, bad.clone()));
            let error = parse(&vars).unwrap_err().to_string();
            assert!(error.contains(&bad), "{error}");
        }
    }
}
