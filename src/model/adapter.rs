//! One adapter per model family (ADR-1820): each turns the model's files into
//! a candle cross-encoder, an encoder plus the head that turns a (query,
//! document) pair into one score. Adding a family is a code change here;
//! choosing a model within one is a values change.
//!
//! **NEITHER FAMILY LOADS THROUGH A STOCK CANDLE CLASSIFICATION TYPE** (F6), so
//! both heads are written here:
//!
//! - `bert`: candle's `BertModel` (which finds a `bert.` or `model_type`
//!   prefix on its own), then the pooler (`pooler.dense`, tanh over the first
//!   token) and the classifier (`classifier`, one output), the layout of a
//!   `BertForSequenceClassification` checkpoint. candle's `bert` module has no
//!   sequence-classification type.
//! - `modernbert`: candle's `ModernBert` behind two adapters, then the
//!   four-module head of a sentence-transformers cross-encoder. The CONFIG
//!   adapter maps a published checkpoint's `rope_parameters` onto the
//!   `global_rope_theta` and `local_rope_theta` candle requires (with no serde
//!   default). It leaves the classifier keys alone: candle's
//!   `classifier_config` is a `#[serde(flatten)] Option`, so a published
//!   integer `label2id` (candle wants strings) parses as `None` rather than
//!   failing, and candle's own `head.*`/`classifier.*` are never loaded here.
//!   The score comes from the sentence-transformers head below, loaded from its
//!   own files, and its absence refuses the boot. The TENSOR-NAME adapter strips the `model.` prefix candle asks
//!   for when the checkpoint's tensors carry none. The head is `1_Pooling`
//!   (CLS or mean, as its config states), `2_Dense`, `3_LayerNorm` and
//!   `4_Dense` (one output), each from its own directory.
//!
//! K1 loads the head and checks its shape; K2 runs it ([`Scorer::forward`]). A head that could not
//! give one score per pair refuses the boot here, naming the file that says
//! so, rather than failing the first request.
//!
//! The weights load as f32 on the CPU, from the bytes `files` read: the crate
//! forbids `unsafe`, so the memory-mapped loader is not used.

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{LayerNorm, Linear, VarBuilder};
use candle_transformers::models::{bert, modernbert};
use serde_json::Value;

use super::files::ModelFiles;
use super::{Family, LoadError};

/// How token vectors become one pair vector, as `1_Pooling/config.json`
/// states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Mean,
    Cls,
}

impl Pooling {
    /// One vector per row of `hidden` (`[batch, tokens, width]`), with `mask`
    /// (`[batch, tokens]`, 1 for a token and 0 for padding): the first
    /// token's, or the average of the unmasked tokens' (sentence-transformers
    /// clamps the token count at 1e-9, so an all-pad row gives zeros).
    pub fn apply(self, hidden: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Cls => hidden.narrow(1, 0, 1)?.squeeze(1),
            Self::Mean => {
                let mask = mask.to_dtype(hidden.dtype())?.unsqueeze(D::Minus1)?;
                let sum = hidden.broadcast_mul(&mask)?.sum(1)?;
                let count = mask.sum(1)?.clamp(1e-9, f64::MAX)?;
                sum.broadcast_div(&count)
            }
        }
    }
}

/// The activation a sentence-transformers `Dense` module applies after its
/// linear map. These are the two this build runs; any other refuses the boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    Identity,
}

/// One sentence-transformers `Dense` module: a linear map and its activation.
#[derive(Debug, Clone)]
pub struct Dense {
    pub linear: Linear,
    pub activation: Activation,
}

impl Dense {
    /// The linear map, then the activation. GELU is torch's exact (erf) form,
    /// `torch.nn.GELU`'s default, not the tanh approximation.
    pub fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let xs = self.linear.forward(xs)?;
        match self.activation {
            Activation::Gelu => xs.gelu_erf(),
            Activation::Identity => Ok(xs),
        }
    }
}

/// The BERT head: the pooler over the first token, then the classifier.
#[derive(Debug, Clone)]
pub struct BertHead {
    pub pooler: Linear,
    pub classifier: Linear,
}

/// The ModernBERT head: the four modules after the base (F6).
#[derive(Debug, Clone)]
pub struct ModernBertHead {
    pub pooling: Pooling,
    pub dense: Dense,
    pub norm: LayerNorm,
    pub score: Dense,
}

impl BertHead {
    /// One score per row of `hidden`: tanh of the pooler over the first
    /// token, then the classifier, as `BertForSequenceClassification` runs.
    pub fn forward(&self, hidden: &Tensor) -> candle_core::Result<Tensor> {
        let first = hidden.narrow(1, 0, 1)?.squeeze(1)?;
        let pooled = self.pooler.forward(&first)?.tanh()?;
        self.classifier.forward(&pooled)?.squeeze(D::Minus1)
    }
}

impl ModernBertHead {
    /// One score per row of `hidden`, with `mask` marking the padding.
    pub fn forward(&self, hidden: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
        self.score_pooled(&self.pooling.apply(hidden, mask)?)
    }

    /// One score per pooled vector (`[batch, width]`): `2_Dense`,
    /// `3_LayerNorm` (eps 1e-5) and `4_Dense`.
    pub fn score_pooled(&self, pooled: &Tensor) -> candle_core::Result<Tensor> {
        let xs = self.dense.forward(pooled)?;
        let xs = self.norm.forward(&xs)?;
        self.score.forward(&xs)?.squeeze(D::Minus1)
    }
}

/// A loaded cross-encoder, by family: the encoder and its head.
pub enum Scorer {
    Bert {
        encoder: bert::BertModel,
        head: BertHead,
    },
    ModernBert {
        encoder: modernbert::ModernBert,
        head: ModernBertHead,
    },
}

impl Scorer {
    /// The family whose adapter built this scorer.
    pub fn family(&self) -> Family {
        match self {
            Self::Bert { .. } => Family::Bert,
            Self::ModernBert { .. } => Family::ModernBert,
        }
    }
}

impl Scorer {
    /// One raw score per pair: `ids`, `type_ids` and `mask` are
    /// `[batch, tokens]` u32, padded, with `mask` 1 on a token. ModernBERT
    /// has no segment embedding, so it ignores `type_ids`.
    pub fn forward(
        &self,
        ids: &Tensor,
        type_ids: &Tensor,
        mask: &Tensor,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::Bert { encoder, head } => {
                head.forward(&encoder.forward(ids, type_ids, Some(mask))?)
            }
            Self::ModernBert { encoder, head } => head.forward(&encoder.forward(ids, mask)?, mask),
        }
    }
}

impl std::fmt::Debug for Scorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bert { .. } => f.write_str("Scorer::Bert"),
            Self::ModernBert { .. } => f.write_str("Scorer::ModernBert"),
        }
    }
}

/// The name ModernBERT's first tensor has when it carries candle's prefix.
const MODERNBERT_PREFIXED: &str = "model.embeddings.tok_embeddings.weight";

/// `torch.nn.LayerNorm`'s default epsilon, which sentence-transformers'
/// `LayerNorm` module uses: its config states only the dimension.
const HEAD_LAYER_NORM_EPS: f64 = 1e-5;

/// Build `family`'s scorer from the model's files and its parsed
/// `config.json`. The base weights are taken out of `files`.
pub fn load(family: Family, files: &mut ModelFiles, config: Value) -> Result<Scorer, LoadError> {
    let hidden = config
        .get("hidden_size")
        .and_then(Value::as_u64)
        .and_then(|h| usize::try_from(h).ok())
        .ok_or_else(|| invalid(files, "config.json", "it states no hidden_size".to_string()))?;
    let weights_path = files.path("model.safetensors");
    let vb = VarBuilder::from_buffered_safetensors(
        files.take("model.safetensors"),
        DType::F32,
        &Device::Cpu,
    )
    .map_err(|e| LoadError::Invalid {
        path: weights_path.clone(),
        reason: format!("not a safetensors file: {e}"),
    })?;
    let refuse = |reason: String| LoadError::Invalid {
        path: weights_path.clone(),
        reason,
    };
    match family {
        Family::Bert => {
            let config: bert::Config = serde_json::from_value(config)
                .map_err(|e| invalid(files, "config.json", format!("not a BERT config: {e}")))?;
            let encoder = bert::BertModel::load(vb.clone(), &config)
                .map_err(|e| refuse(format!("the BERT encoder did not load: {e}")))?;
            let pooler = if vb.contains_tensor("bert.pooler.dense.weight") {
                "bert.pooler.dense"
            } else {
                "pooler.dense"
            };
            let pooler = candle_nn::linear(hidden, hidden, vb.pp(pooler))
                .map_err(|e| refuse(format!("the BERT pooler did not load: {e}")))?;
            let classifier = candle_nn::linear(hidden, 1, vb.pp("classifier")).map_err(|e| {
                refuse(format!(
                    "the classifier head did not load as one score per pair: {e}"
                ))
            })?;
            Ok(Scorer::Bert {
                encoder,
                head: BertHead { pooler, classifier },
            })
        }
        Family::ModernBert => {
            let adapted = modernbert_config(config)
                .map_err(|reason| invalid(files, "config.json", reason))?;
            let config: modernbert::Config = serde_json::from_value(adapted).map_err(|e| {
                invalid(
                    files,
                    "config.json",
                    format!("not a ModernBERT config: {e}"),
                )
            })?;
            let vb = if vb.contains_tensor(MODERNBERT_PREFIXED) {
                vb
            } else {
                vb.rename_f(|name| name.strip_prefix("model.").unwrap_or(name).to_string())
            };
            let encoder = modernbert::ModernBert::load(vb, &config)
                .map_err(|e| refuse(format!("the ModernBERT encoder did not load: {e}")))?;
            let head = modernbert_head(files, hidden)?;
            Ok(Scorer::ModernBert { encoder, head })
        }
    }
}

/// The ModernBERT head, module by module, each checked against the one before
/// it: the pooled width is `hidden`, and the last module gives one score.
fn modernbert_head(files: &ModelFiles, hidden: usize) -> Result<ModernBertHead, LoadError> {
    let pooling = pooling(files, hidden)?;
    let first = dense(files, "2_Dense", hidden, None)?;
    let width = first.linear.weight().dim(0).unwrap_or(0);

    const NORM: &str = "3_LayerNorm/config.json";
    let module = json(files, NORM)?;
    let dimension = module.get("dimension").and_then(Value::as_u64);
    if dimension != Some(width as u64) {
        return Err(invalid(
            files,
            NORM,
            format!("its dimension {dimension:?} is not 2_Dense's out_features {width}"),
        ));
    }
    const NORM_WEIGHTS: &str = "3_LayerNorm/model.safetensors";
    let vb = weights(files, NORM_WEIGHTS)?;
    let norm = candle_nn::layer_norm(width, HEAD_LAYER_NORM_EPS, vb.pp("norm")).map_err(|e| {
        invalid(
            files,
            NORM_WEIGHTS,
            format!("the layer norm did not load: {e}"),
        )
    })?;

    let score = dense(files, "4_Dense", width, Some(1))?;
    Ok(ModernBertHead {
        pooling,
        dense: first,
        norm,
        score,
    })
}

/// The pooling `1_Pooling/config.json` names: exactly one of CLS or mean, over
/// a width equal to the encoder's `hidden_size`.
fn pooling(files: &ModelFiles, hidden: usize) -> Result<Pooling, LoadError> {
    const POOLING: &str = "1_Pooling/config.json";
    let module = json(files, POOLING)?;
    let flag = |key: &str| module.get(key).and_then(Value::as_bool) == Some(true);
    let modes = [
        "pooling_mode_mean_tokens",
        "pooling_mode_cls_token",
        "pooling_mode_max_tokens",
        "pooling_mode_mean_sqrt_len_tokens",
    ];
    let on: Vec<&str> = modes.into_iter().filter(|m| flag(m)).collect();
    let pooling = match on.as_slice() {
        ["pooling_mode_mean_tokens"] => Pooling::Mean,
        ["pooling_mode_cls_token"] => Pooling::Cls,
        other => {
            return Err(invalid(
                files,
                POOLING,
                format!(
                    "it turns on {other:?}; this build pools by exactly one of \
                     pooling_mode_mean_tokens or pooling_mode_cls_token"
                ),
            ))
        }
    };
    let width = module
        .get("word_embedding_dimension")
        .and_then(Value::as_u64);
    if width != Some(hidden as u64) {
        return Err(invalid(
            files,
            POOLING,
            format!(
                "its word_embedding_dimension {width:?} is not config.json's hidden_size {hidden}"
            ),
        ));
    }
    Ok(pooling)
}

/// One `Dense` module from `<module>/config.json` and
/// `<module>/model.safetensors`, whose input width must be `input` and, when
/// `output` is given, whose output width must be that.
fn dense(
    files: &ModelFiles,
    module: &str,
    input: usize,
    output: Option<usize>,
) -> Result<Dense, LoadError> {
    let config_name = format!("{module}/config.json");
    let config = json(files, &config_name)?;
    let refuse = |reason: String| invalid(files, &config_name, reason);
    let width = |key: &str| {
        config
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| refuse(format!("it states no whole-number {key}")))
    };
    let in_features = width("in_features")?;
    let out_features = width("out_features")?;
    if in_features != input {
        return Err(refuse(format!(
            "its in_features {in_features} is not the {input} the module before it gives"
        )));
    }
    if let Some(wanted) = output {
        if out_features != wanted {
            return Err(refuse(format!(
                "its out_features is {out_features}; the score layer must give {wanted} \
                 score per pair"
            )));
        }
    }
    let bias = config
        .get("bias")
        .and_then(Value::as_bool)
        .ok_or_else(|| refuse("it states no boolean bias".to_string()))?;
    let activation = match config.get("activation_function").and_then(Value::as_str) {
        Some("torch.nn.modules.activation.GELU") => Activation::Gelu,
        Some("torch.nn.modules.linear.Identity") => Activation::Identity,
        other => {
            return Err(refuse(format!(
                "its activation_function is {other:?}; this build runs \
                 torch.nn.modules.activation.GELU and torch.nn.modules.linear.Identity"
            )))
        }
    };
    let weights_name = format!("{module}/model.safetensors");
    let vb = weights(files, &weights_name)?;
    let linear =
        candle_nn::linear_b(in_features, out_features, bias, vb.pp("linear")).map_err(|e| {
            invalid(
                files,
                &weights_name,
                format!("the linear map did not load: {e}"),
            )
        })?;
    Ok(Dense { linear, activation })
}

/// A weights file of the manifest as a `VarBuilder`.
fn weights(files: &ModelFiles, name: &str) -> Result<VarBuilder<'static>, LoadError> {
    VarBuilder::from_buffered_safetensors(files.get(name).to_vec(), DType::F32, &Device::Cpu)
        .map_err(|e| invalid(files, name, format!("not a safetensors file: {e}")))
}

/// A manifest file parsed as JSON.
pub(super) fn json(files: &ModelFiles, name: &str) -> Result<Value, LoadError> {
    serde_json::from_slice(files.get(name))
        .map_err(|e| invalid(files, name, format!("not JSON: {e}")))
}

/// The refusal of manifest file `name`, for `reason`.
fn invalid(files: &ModelFiles, name: &str, reason: String) -> LoadError {
    LoadError::Invalid {
        path: files.path(name),
        reason,
    }
}

/// The config adapter: a published ModernBERT `config.json` in the shape
/// candle's `Config` reads.
fn modernbert_config(mut config: Value) -> Result<Value, String> {
    let object = config.as_object_mut().ok_or("it is not a JSON object")?;
    for (candle_key, attention) in [
        ("global_rope_theta", "full_attention"),
        ("local_rope_theta", "sliding_attention"),
    ] {
        if object.contains_key(candle_key) {
            continue;
        }
        let theta = object
            .get("rope_parameters")
            .and_then(|p| p.get(attention))
            .and_then(|a| a.get("rope_theta"))
            .cloned()
            .ok_or(format!(
                "it states neither {candle_key} nor rope_parameters.{attention}.rope_theta"
            ))?;
        object.insert(candle_key.to_string(), theta);
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_adapter_maps_rope_parameters_and_leaves_the_rest() {
        let adapted = modernbert_config(serde_json::json!({
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            "label2id": {"LABEL_0": 0},
            "id2label": {"0": "LABEL_0"},
            "classifier_pooling": "mean",
        }))
        .unwrap();
        assert_eq!(adapted["global_rope_theta"], 160000.0);
        assert_eq!(adapted["local_rope_theta"], 10000.0);
        assert_eq!(adapted["label2id"], serde_json::json!({"LABEL_0": 0}));
        assert_eq!(adapted["classifier_pooling"], "mean");
    }

    #[test]
    fn a_stated_theta_is_kept() {
        let adapted = modernbert_config(serde_json::json!({
            "global_rope_theta": 1.0,
            "local_rope_theta": 2.0,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
        }))
        .unwrap();
        assert_eq!(adapted["global_rope_theta"], 1.0);
        assert_eq!(adapted["local_rope_theta"], 2.0);
    }

    #[test]
    fn a_config_with_no_theta_is_refused_naming_it() {
        let error = modernbert_config(serde_json::json!({"global_rope_theta": 1.0})).unwrap_err();
        assert!(error.contains("local_rope_theta"), "{error}");
    }
}
