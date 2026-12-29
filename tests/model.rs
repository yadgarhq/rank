//! The model this service loads at boot: both family adapters with their
//! cross-encoder heads, the manifest digest and every refusal (K1; ADR-1820,
//! ADR-1658's digest half).
//!
//! **TWO TINY RANDOM-WEIGHT CROSS-ENCODERS, ONE PER FAMILY** (ADR-1659, P13),
//! read from `RANK_TEST_MODEL_DIR_BERT` and `RANK_TEST_MODEL_DIR_MODERNBERT`.
//! Each case fails, never skips, when its directory is unset (`support`).
//!
//! THE DIGEST EACH CASE EXPECTS IS COMPUTED BY `support::manifest_digest`, from
//! the plan's definition, and never by the crate: a crate that hashed the wrong
//! files, or the right files in the wrong shape, disagrees with it.

mod support;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{Device, Tensor};
use support::{
    manifest_digest, manifest_files, test_model_dir, BERT, BERT_FILES, MODERNBERT, MODERNBERT_FILES,
};
use yadgar_rank::model::{self, Activation, Family, Pooling, Scorer, Settings};

/// The settings a deployment renders, for the model in `dir`.
fn settings(dir: &Path, family: Family, sha256: &str) -> Settings {
    let vars = [
        ("RANK_MODEL_DIR", dir.display().to_string()),
        ("RANK_MODEL_ID", "test/tiny".to_string()),
        ("RANK_MODEL_FAMILY", family.to_string()),
        ("RANK_MODEL_REVISION", "abc123".to_string()),
        ("RANK_MODEL_SHA256", sha256.to_string()),
        ("RANK_INFERENCE_THREADS", "2".to_string()),
        ("RANK_INFERENCE_CONCURRENCY", "1".to_string()),
        ("RANK_INFERENCE_BATCH_SIZE", "8".to_string()),
    ];
    Settings::from_lookup(|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
        .expect("a complete configuration")
}

/// Each tiny model, its family, and the files its loader reads.
fn models() -> [(&'static str, Family, &'static [&'static str]); 2] {
    [
        (BERT, Family::Bert, &BERT_FILES),
        (MODERNBERT, Family::ModernBert, &MODERNBERT_FILES),
    ]
}

/// A scratch copy of a model directory, deleted on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn copy_of(source: &Path, files: &[&str]) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "yadgar-rank-model-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        for file in files {
            let to = root.join(file);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(source.join(file), &to).unwrap();
        }
        Self(root)
    }

    fn path(&self, file: &str) -> PathBuf {
        self.0.join(file)
    }

    /// Rewrite the JSON file `file` with `edit`.
    fn edit_json(
        &self,
        file: &str,
        edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
    ) {
        let path = self.path(file);
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        edit(value.as_object_mut().unwrap());
        std::fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    }

    /// Rewrite the safetensors file `file` with `edit` over its tensors.
    fn edit_tensors(&self, file: &str, edit: impl FnOnce(&mut HashMap<String, Tensor>)) {
        let path = self.path(file);
        let bytes = std::fs::read(&path).unwrap();
        let mut tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)
            .expect("the tiny weights parse");
        edit(&mut tensors);
        candle_core::safetensors::save(&tensors, &path).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One hex digit changed: the smallest difference a digest can have.
fn one_digit_off(digest: &str) -> String {
    let mut chars: Vec<char> = digest.chars().collect();
    chars[0] = if chars[0] == '0' { '1' } else { '0' };
    chars.into_iter().collect()
}

/// Load the model in `dir` as `family`, under the digest of the files that
/// family's loader reads.
fn load_as(dir: &Path, family: Family) -> Result<model::Model, model::LoadError> {
    let digest = manifest_digest(dir, manifest_files(family.as_str()));
    model::load(&settings(dir, family, &digest))
}

#[test]
fn each_tiny_model_loads_through_its_own_family_adapter() {
    for (var, family, files) in models() {
        let dir = test_model_dir(var);
        let digest = manifest_digest(&dir, files);
        let loaded = model::load(&settings(&dir, family, &digest))
            .unwrap_or_else(|e| panic!("{var} must load as {family}: {e}"));
        let info = loaded.info();
        assert_eq!(info.family, family);
        assert_eq!(loaded.scorer().family(), family, "the family's own adapter");
        assert_eq!(
            info.digest, digest,
            "the boot digest is the manifest digest"
        );
        assert_eq!(info.id, "test/tiny");
        assert_eq!(info.revision, "abc123");
    }
}

/// THE CRATE HASHES EXACTLY THE FILES THE PLAN LISTS FOR EACH FAMILY.
#[test]
fn the_crate_manifest_is_the_plans_file_list_per_family() {
    assert_eq!(model::manifest_files(Family::Bert), &BERT_FILES[..]);
    assert_eq!(
        model::manifest_files(Family::ModernBert),
        &MODERNBERT_FILES[..]
    );
}

#[test]
fn the_modernbert_model_under_the_bert_family_is_refused_naming_both() {
    let dir = test_model_dir(MODERNBERT);
    // Under the digest of the files the BERT loader reads, so the refusal is
    // the family check's and not the digest's.
    let error = load_as(&dir, Family::Bert)
        .expect_err("a ModernBERT model must not load through the BERT adapter")
        .to_string();
    assert!(
        error.contains("RANK_MODEL_FAMILY=bert"),
        "names the family: {error}"
    );
    assert!(
        error.contains(&dir.display().to_string()),
        "names the model directory: {error}"
    );
    assert!(
        error.contains("modernbert"),
        "names what the directory holds: {error}"
    );
}

#[test]
fn a_digest_one_hex_digit_off_is_refused_naming_the_directory_and_both_digests() {
    for (var, family, files) in models() {
        let dir = test_model_dir(var);
        let actual = manifest_digest(&dir, files);
        let stated = one_digit_off(&actual);
        let error = model::load(&settings(&dir, family, &stated))
            .expect_err("a wrong digest must refuse the boot")
            .to_string();
        assert!(error.contains(&dir.display().to_string()), "{error}");
        assert!(error.contains(&stated), "names the stated digest: {error}");
        assert!(
            error.contains(&actual),
            "names the computed digest: {error}"
        );
    }
}

/// The plan's criterion: one byte changed in `4_Dense/model.safetensors`
/// refuses the boot, naming the manifest mismatch.
#[test]
fn one_byte_changed_in_the_score_layer_is_refused_naming_the_mismatch() {
    let source = test_model_dir(MODERNBERT);
    let digest = manifest_digest(&source, &MODERNBERT_FILES);
    let scratch = Scratch::copy_of(&source, &MODERNBERT_FILES);
    let path = scratch.path("4_Dense/model.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    std::fs::write(&path, bytes).unwrap();
    let error = model::load(&settings(&scratch.0, Family::ModernBert, &digest))
        .expect_err("a changed score layer must refuse the boot")
        .to_string();
    assert!(error.contains("manifest digest"), "{error}");
    assert!(error.contains(&digest), "{error}");
}

/// EVERY FILE THE LOADER READS IS IN THE DIGEST: one byte changed in any of
/// them, under the digest of the unchanged directory, refuses the boot.
#[test]
fn one_byte_changed_in_any_manifest_file_is_refused() {
    for (var, family, files) in models() {
        let source = test_model_dir(var);
        let digest = manifest_digest(&source, files);
        for file in files {
            let scratch = Scratch::copy_of(&source, files);
            let path = scratch.path(file);
            let mut bytes = std::fs::read(&path).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 0x01;
            std::fs::write(&path, bytes).unwrap();
            let error = model::load(&settings(&scratch.0, family, &digest))
                .err()
                .unwrap_or_else(|| panic!("{family}: a changed {file} must refuse the boot"))
                .to_string();
            assert!(error.contains(&digest), "{family} {file}: {error}");
        }
    }
}

#[test]
fn a_missing_model_directory_is_refused_naming_the_path() {
    let dir = std::env::temp_dir().join("yadgar-rank-no-such-model-directory");
    let error = model::load(&settings(&dir, Family::Bert, &"0".repeat(64)))
        .expect_err("a missing directory must refuse the boot")
        .to_string();
    assert!(error.contains(&dir.display().to_string()), "{error}");
}

#[test]
fn a_missing_manifest_file_is_refused_naming_it() {
    for (var, family, files, missing) in [
        (BERT, Family::Bert, &BERT_FILES[..], "tokenizer.json"),
        (
            MODERNBERT,
            Family::ModernBert,
            &MODERNBERT_FILES[..],
            "4_Dense/model.safetensors",
        ),
    ] {
        let scratch = Scratch::copy_of(&test_model_dir(var), files);
        std::fs::remove_file(scratch.path(missing)).unwrap();
        let error = model::load(&settings(&scratch.0, family, &"0".repeat(64)))
            .expect_err("a missing manifest file must refuse the boot")
            .to_string();
        assert!(
            error.contains(&scratch.path(missing).display().to_string()),
            "{family}: {error}"
        );
    }
}

/// THE MODERNBERT ADAPTER LOADS BOTH TENSOR LAYOUTS (F6). The tiny model is in
/// the published layout (no `model.` prefix, `rope_parameters`, an integer
/// `label2id`), which `each_tiny_model_loads_through_its_own_family_adapter`
/// loads. This case rewrites it into candle's own layout, with the prefix and
/// the two thetas stated, and loads that too.
#[test]
fn the_modernbert_adapter_also_loads_candles_own_layout() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_tensors("model.safetensors", |tensors| {
        let named: Vec<String> = tensors.keys().cloned().collect();
        for name in named {
            assert!(
                !name.starts_with("model."),
                "the tiny model is in the published layout"
            );
            let tensor = tensors.remove(&name).unwrap();
            tensors.insert(format!("model.{name}"), tensor);
        }
    });
    scratch.edit_json("config.json", |config| {
        let rope = config
            .remove("rope_parameters")
            .expect("the published layout");
        config.insert(
            "global_rope_theta".into(),
            rope["full_attention"]["rope_theta"].clone(),
        );
        config.insert(
            "local_rope_theta".into(),
            rope["sliding_attention"]["rope_theta"].clone(),
        );
    });
    load_as(&scratch.0, Family::ModernBert)
        .unwrap_or_else(|e| panic!("candle's own layout must load: {e}"));
}

/// THE HEAD IS CHECKED AT BOOT, NOT AT THE FIRST REQUEST: a head that cannot
/// produce one score per pair refuses the boot, naming the file that says so.
#[test]
fn a_modernbert_score_layer_with_two_outputs_is_refused_naming_it() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_json("4_Dense/config.json", |c| {
        c.insert("out_features".into(), 2.into());
    });
    let error = load_as(&scratch.0, Family::ModernBert)
        .expect_err("a two-output score layer must refuse the boot")
        .to_string();
    assert!(error.contains("4_Dense/config.json"), "{error}");
}

#[test]
fn a_modernbert_head_with_an_unknown_activation_is_refused_naming_it() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_json("2_Dense/config.json", |c| {
        c.insert(
            "activation_function".into(),
            "torch.nn.modules.activation.Tanh".into(),
        );
    });
    let error = load_as(&scratch.0, Family::ModernBert)
        .expect_err("an activation this build does not run must refuse the boot")
        .to_string();
    assert!(error.contains("2_Dense/config.json"), "{error}");
    assert!(error.contains("Tanh"), "{error}");
}

#[test]
fn a_modernbert_pooling_module_with_two_modes_is_refused_naming_it() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_json("1_Pooling/config.json", |c| {
        c.insert("pooling_mode_mean_tokens".into(), true.into());
    });
    let error = load_as(&scratch.0, Family::ModernBert)
        .expect_err("two pooling modes must refuse the boot")
        .to_string();
    assert!(error.contains("1_Pooling/config.json"), "{error}");
}

#[test]
fn a_modernbert_head_missing_its_layer_norm_bias_is_refused_naming_the_file() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_tensors("3_LayerNorm/model.safetensors", |t| {
        t.remove("norm.bias").expect("the tiny head has a bias");
    });
    let error = load_as(&scratch.0, Family::ModernBert)
        .expect_err("a layer norm with no bias must refuse the boot")
        .to_string();
    assert!(error.contains("3_LayerNorm/model.safetensors"), "{error}");
}

#[test]
fn a_bert_model_with_no_classifier_is_refused_naming_the_weights() {
    let scratch = Scratch::copy_of(&test_model_dir(BERT), &BERT_FILES);
    scratch.edit_tensors("model.safetensors", |t| {
        t.remove("classifier.weight")
            .expect("the tiny model has a classifier");
        t.remove("classifier.bias")
            .expect("the tiny model has a classifier");
    });
    let error = load_as(&scratch.0, Family::Bert)
        .expect_err("a BERT model with no classifier head must refuse the boot")
        .to_string();
    assert!(error.contains("model.safetensors"), "{error}");
    assert!(error.contains("classifier"), "{error}");
}

#[test]
fn a_bert_classifier_with_two_labels_is_refused() {
    let scratch = Scratch::copy_of(&test_model_dir(BERT), &BERT_FILES);
    scratch.edit_tensors("model.safetensors", |t| {
        let w = t.remove("classifier.weight").unwrap();
        let b = t.remove("classifier.bias").unwrap();
        t.insert(
            "classifier.weight".into(),
            Tensor::cat(&[&w, &w], 0).unwrap(),
        );
        t.insert("classifier.bias".into(), Tensor::cat(&[&b, &b], 0).unwrap());
    });
    let error = load_as(&scratch.0, Family::Bert)
        .expect_err("a two-label classifier gives no single score and must refuse the boot")
        .to_string();
    assert!(error.contains("classifier"), "{error}");
}

/// The ModernBERT head of the model in `dir`, loaded.
fn modernbert_head(dir: &Path) -> model::ModernBertHead {
    match load_as(dir, Family::ModernBert)
        .unwrap_or_else(|e| panic!("must load: {e}"))
        .scorer()
    {
        Scorer::ModernBert { head, .. } => head.clone(),
        other => panic!("the modernbert adapter built {other:?}"),
    }
}

/// THE HEAD IS THE ONE THE FILES DESCRIBE, MODULE BY MODULE. The tiny model
/// carries the real reranker's head (generate.py, F6): CLS pooling, a GELU
/// `2_Dense` with no bias, a layer norm, and a one-output `4_Dense` with a bias
/// and no activation. Each weight is the file's, not an initialiser's.
#[test]
fn the_modernbert_head_is_the_one_its_files_describe() {
    let dir = test_model_dir(MODERNBERT);
    let head = modernbert_head(&dir);
    assert_eq!(head.pooling, Pooling::Cls, "1_Pooling states CLS");
    assert_eq!(head.dense.activation, Activation::Gelu);
    assert!(head.dense.linear.bias().is_none(), "2_Dense has no bias");
    assert_eq!(head.dense.linear.weight().dims(), &[32, 32]);
    assert_eq!(head.score.activation, Activation::Identity);
    assert_eq!(head.score.linear.weight().dims(), &[1, 32]);
    assert!(head.score.linear.bias().is_some(), "4_Dense has a bias");

    let file = candle_core::safetensors::load(dir.join("4_Dense/model.safetensors"), &Device::Cpu)
        .unwrap();
    let stored: Vec<f32> = file["linear.weight"]
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let loaded: Vec<f32> = head
        .score
        .linear
        .weight()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(loaded, stored, "the score layer holds 4_Dense's weights");
}

/// A POOLING MODE IS READ, NOT ASSUMED: the same model with `1_Pooling` set to
/// mean loads with mean pooling.
#[test]
fn the_pooling_mode_follows_the_pooling_module() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_json("1_Pooling/config.json", |c| {
        c.insert("pooling_mode_cls_token".into(), false.into());
        c.insert("pooling_mode_mean_tokens".into(), true.into());
    });
    assert_eq!(modernbert_head(&scratch.0).pooling, Pooling::Mean);
}

/// AN ACTIVATION IS READ, NOT ASSUMED: `4_Dense` set to GELU loads as GELU.
#[test]
fn the_activation_follows_the_dense_module() {
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
    scratch.edit_json("4_Dense/config.json", |c| {
        c.insert(
            "activation_function".into(),
            "torch.nn.modules.activation.GELU".into(),
        );
    });
    assert_eq!(
        modernbert_head(&scratch.0).score.activation,
        Activation::Gelu
    );
}

/// THE BERT HEAD IS THE CHECKPOINT'S POOLER AND CLASSIFIER, with the
/// classifier's own weights and one output.
#[test]
fn the_bert_head_is_the_checkpoints_pooler_and_classifier() {
    let dir = test_model_dir(BERT);
    let loaded = load_as(&dir, Family::Bert).unwrap_or_else(|e| panic!("must load: {e}"));
    let Scorer::Bert { head, .. } = loaded.scorer() else {
        panic!("the bert adapter built {:?}", loaded.scorer());
    };
    let file = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap();
    for (name, linear) in [
        ("classifier.weight", &head.classifier),
        ("bert.pooler.dense.weight", &head.pooler),
    ] {
        let stored: Vec<f32> = file[name].flatten_all().unwrap().to_vec1().unwrap();
        let loaded: Vec<f32> = linear.weight().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(loaded, stored, "{name}");
    }
    assert_eq!(head.classifier.weight().dims(), &[1, 32]);
}

/// A MODERNBERT MODEL WITH NO HEAD IS REFUSED: the base alone gives no score.
#[test]
fn a_modernbert_model_with_no_head_modules_is_refused() {
    let base = ["config.json", "model.safetensors", "tokenizer.json"];
    let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &base);
    let error = model::load(&settings(&scratch.0, Family::ModernBert, &"0".repeat(64)))
        .expect_err("a base with no head must refuse the boot")
        .to_string();
    assert!(error.contains("1_Pooling/config.json"), "{error}");
}

/// AN EMPTY MODEL DIRECTORY REFUSES THE BOOT, naming the first manifest file
/// it lacks by path (K2; O-R10, #1369 variant A2: an image volume over a
/// non-image artifact mounts EMPTY, with no error, so this is the refusal a
/// silent empty mount gets).
#[test]
fn an_empty_model_directory_is_refused_naming_the_first_missing_file() {
    for (var, family, files) in models() {
        let scratch = Scratch::copy_of(&test_model_dir(var), &[]);
        std::fs::create_dir_all(&scratch.0).unwrap();
        let error = model::load(&settings(&scratch.0, family, &"0".repeat(64)))
            .expect_err("an empty directory must refuse the boot")
            .to_string();
        let first = scratch.path(files[0]).display().to_string();
        assert!(error.contains(&first), "{family}: names {first}: {error}");
    }
}

/// #1386 item 1: each of the three ModernBERT head shape checks refuses a
/// tampered config, naming the file and the key. Each copy is loaded under its
/// own recomputed digest, so the refusal is the shape check's.
#[test]
fn a_modernbert_head_whose_widths_disagree_is_refused_naming_the_key() {
    for (file, key, value) in [
        ("2_Dense/config.json", "in_features", 31),
        ("3_LayerNorm/config.json", "dimension", 31),
        ("1_Pooling/config.json", "word_embedding_dimension", 31),
    ] {
        let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
        scratch.edit_json(file, |c| {
            c.insert(key.into(), value.into());
        });
        let error = load_as(&scratch.0, Family::ModernBert)
            .expect_err("a head whose widths disagree must refuse the boot")
            .to_string();
        assert!(error.contains(file), "{file}: {error}");
        assert!(error.contains(key), "{file} names {key}: {error}");
    }
}

/// #1386 item 2: the digest is checked before the family, so a deployment
/// that names the wrong family gets the DIGEST refusal. It says that a wrong
/// family changes the manifest too, and names the family it was given.
#[test]
fn a_digest_refusal_hints_at_the_family() {
    let dir = test_model_dir(MODERNBERT);
    // What a wrong-family deployment states: the real model's digest, which is
    // over the ModernBERT file list, not the BERT one.
    let stated = manifest_digest(&dir, &MODERNBERT_FILES);
    let error = model::load(&settings(&dir, Family::Bert, &stated))
        .expect_err("the BERT file list has another digest")
        .to_string();
    assert!(error.contains("RANK_MODEL_FAMILY=bert"), "{error}");
    assert!(error.contains("family"), "{error}");
}

/// The sequence limit is read from the model, and a config that states none
/// refuses the boot naming the key.
#[test]
fn a_config_with_no_position_limit_is_refused_naming_it() {
    for (var, family, files) in models() {
        let scratch = Scratch::copy_of(&test_model_dir(var), files);
        scratch.edit_json("config.json", |c| {
            c.remove("max_position_embeddings");
        });
        let error = load_as(&scratch.0, family)
            .expect_err("no position limit must refuse the boot")
            .to_string();
        assert!(
            error.contains("max_position_embeddings"),
            "{family}: {error}"
        );
    }
}

/// The pad id is read from the model, and a config that states none
/// refuses the boot naming the key.
#[test]
fn a_config_with_no_pad_token_id_is_refused_naming_it() {
    for (var, family, files) in models() {
        let scratch = Scratch::copy_of(&test_model_dir(var), files);
        scratch.edit_json("config.json", |c| {
            c.remove("pad_token_id");
        });
        let error = load_as(&scratch.0, family)
            .expect_err("no pad id must refuse the boot")
            .to_string();
        assert!(error.contains("pad_token_id"), "{family}: {error}");
    }
}

/// The sequence limit is the model's own when it is under 512, and 512 over
/// it (the engine's `max_length`, F4; DT-1 sized the pod at it).
#[test]
fn the_sequence_limit_is_the_models_capped_at_512() {
    for (var, family, _) in models() {
        let model = load_as(&test_model_dir(var), family).unwrap();
        assert_eq!(
            model.max_tokens(),
            512,
            "{family}: the tiny config states 512"
        );
    }
    // ModernBERT only: its positions are rotary, so the config's limit is not
    // also the shape of a weight (BERT's position table is 512 rows).
    for (stated, limit) in [(128, 128), (7999, 512)] {
        let scratch = Scratch::copy_of(&test_model_dir(MODERNBERT), &MODERNBERT_FILES);
        scratch.edit_json("config.json", |c| {
            c.insert("max_position_embeddings".into(), stated.into());
        });
        let model = load_as(&scratch.0, Family::ModernBert).unwrap();
        assert_eq!(model.max_tokens(), limit, "{stated}");
    }
}
