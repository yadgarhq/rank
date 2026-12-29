//! THE IMAGE HOLDS NO WEIGHTS (ADR-1820, which supersedes ADR-1658's baked
//! half). The model is a separate OCI artifact the pod pulls by digest into a
//! read-only volume at `RANK_MODEL_DIR` before `rank` starts, so a model swap
//! is a values change with no image rebuild.
//!
//! So the `Containerfile` must neither fetch nor copy a model file, and must
//! put nothing where the chart mounts the model. This parses the file as
//! instructions (continuation lines joined, comments dropped) rather than
//! grepping text, so a comment that NAMES a model file is not a finding, and an
//! instruction split across lines is still read whole.

/// The file under test, read at compile time so this cannot pass against a
/// file that is not in the tree.
const CONTAINERFILE: &str = include_str!("../Containerfile");

/// The chart's values, where the model's mount path is stated.
const VALUES: &str = include_str!("../chart/values.yaml");

/// Each instruction, continuation lines joined, comments and blanks dropped.
fn instructions() -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for line in CONTAINERFILE.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        match trimmed.strip_suffix('\\') {
            Some(head) => {
                current.push_str(head);
                current.push(' ');
            }
            None => {
                current.push_str(trimmed);
                out.push(std::mem::take(&mut current));
            }
        }
    }
    assert!(current.is_empty(), "a trailing continuation: {current}");
    out
}

/// `model.dir` in `chart/values.yaml`: where the pod mounts the model.
fn model_dir() -> String {
    let mut in_model = false;
    for line in VALUES.lines() {
        if line.starts_with("model:") {
            in_model = true;
        } else if in_model && !line.starts_with(' ') && !line.trim().is_empty() {
            in_model = false;
        } else if in_model {
            if let Some(dir) = line.trim().strip_prefix("dir:") {
                return dir.trim().trim_matches('"').to_string();
            }
        }
    }
    panic!("chart/values.yaml states no model.dir");
}

#[test]
fn the_containerfile_has_instructions_to_judge() {
    let all = instructions();
    assert!(
        all.iter().any(|i| i.starts_with("FROM ")) && all.len() >= 5,
        "a parse that found nothing would pass every case below: {all:?}"
    );
}

#[test]
fn no_step_fetches_or_copies_a_model_file() {
    const MODEL_FILES: [&str; 6] = [
        ".safetensors",
        "tokenizer.json",
        "config.json",
        "1_Pooling",
        "huggingface",
        ".onnx",
    ];
    for instruction in instructions() {
        let lower = instruction.to_lowercase();
        for name in MODEL_FILES {
            assert!(
                !lower.contains(name),
                "the image holds no weights (ADR-1820), but this step names {name}: \
                 {instruction}"
            );
        }
    }
}

#[test]
fn no_step_downloads_anything() {
    for instruction in instructions() {
        let lower = instruction.to_lowercase();
        let add_url = lower.starts_with("add ") && lower.contains("://");
        let fetch = ["curl ", "wget ", "git clone", "oras ", "skopeo "]
            .iter()
            .any(|tool| lower.contains(tool));
        assert!(
            !add_url && !fetch,
            "nothing is fetched into the image: {instruction}"
        );
    }
}

#[test]
fn nothing_is_put_where_the_chart_mounts_the_model() {
    let dir = model_dir();
    assert!(dir.starts_with('/'), "model.dir is absolute: {dir}");
    for instruction in instructions() {
        assert!(
            !instruction.contains(&dir),
            "the image must hold nothing at RANK_MODEL_DIR ({dir}): {instruction}"
        );
    }
}

#[test]
fn the_image_is_the_musl_binary_on_the_runtime_base() {
    let all = instructions();
    let last_from = all
        .iter()
        .rfind(|i| i.starts_with("FROM "))
        .expect("a FROM");
    assert!(
        last_from.starts_with("FROM ghcr.io/yadgarhq/runtime:"),
        "the shipped stage is the distroless runtime (D63): {last_from}"
    );
    assert!(
        all.iter()
            .any(|i| i.starts_with("RUN cargo build") && i.contains("x86_64-unknown-linux-musl")),
        "the binary builds for musl (D63): {all:?}"
    );
}
