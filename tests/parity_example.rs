//! `examples/parity.rs` compares a model's scores with a reference file
//! (K2). This runs the BUILT example on each tiny model, so it proves the
//! comparator only: real-model parity is the manual job (ADR-1659).
//!
//! The reference rows are scored here through the crate, then written to a
//! file. A file the model matches exits 0; the same file with one score moved
//! past the tolerance exits non-zero and names that row.
//!
//! **THE EXAMPLE IS THE ONE `cargo test` BUILT.** cargo builds every example
//! before it runs the test targets, into `<profile>/examples/`. A nested `cargo build` here would wait on the build
//! lock the outer `cargo test` holds.

mod support;

use std::path::PathBuf;
use std::process::Command;

use support::test_model_dir;
use support::tiny::{self, D1, D2, Q};
use yadgar_rank::infer;

/// The built example, `<profile>/examples/parity`: the nearest directory
/// above this test binary that holds it. The test binary sits in
/// `<profile>/deps` under the classic layout and deeper under cargo's build
/// directory, so the walk finds the profile either way (as embed's).
fn example() -> PathBuf {
    let me = std::env::current_exe().expect("the test binary has a path");
    me.ancestors()
        .map(|dir| dir.join("examples").join("parity"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "no examples/parity above {}: `cargo test` builds the examples, so the \
                 example failed to build or the target directory moved",
                me.display()
            )
        })
}

/// The five (query, passage) rows of the reference file.
fn rows() -> [(&'static str, &'static str); 5] {
    [
        (Q, D1),
        (Q, D2),
        ("what is the global interpreter lock", D2),
        ("what is the global interpreter lock", D1),
        (
            "ownership and lifetimes",
            "A reference must not outlive its owner.",
        ),
    ]
}

const TOLERANCE: f64 = 1e-4;

/// Run the example on the tiny model `var` names against `reference`.
fn run(var: &str, family: &str, reference: &std::path::Path) -> std::process::Output {
    Command::new(example())
        .env("RANK_PARITY_MODEL_DIR", test_model_dir(var))
        .env("RANK_PARITY_MODEL_FAMILY", family)
        .args(["--reference"])
        .arg(reference)
        .args(["--tolerance", &TOLERANCE.to_string()])
        .args(["--threads", "2", "--batch-size", "8"])
        .output()
        .expect("the example runs")
}

#[test]
fn the_example_passes_a_matching_file_and_names_the_row_that_moved() {
    for (var, family) in tiny::families() {
        let model = tiny::load(var, family);
        let pool = yadgar_rank::pool::Pool::new(2, 1).unwrap();
        let scores: Vec<f64> = rows()
            .iter()
            .map(|(q, p)| {
                let scored = pool
                    .install(|probe| infer::score(&model, q, &[*p], 8, None, probe))
                    .unwrap();
                f64::from(scored[0].score)
            })
            .collect();
        let dir = std::env::temp_dir().join(format!(
            "yadgar-rank-parity-{}-{family}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, moved: Option<usize>| {
            let mut text = String::from("# query\tpassage\tscore\n");
            for (i, ((q, p), s)) in rows().iter().zip(&scores).enumerate() {
                let s = if moved == Some(i) {
                    s + 10.0 * TOLERANCE
                } else {
                    *s
                };
                text.push_str(&format!("{q}\t{p}\t{s:.9}\n"));
            }
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            path
        };

        let good = run(var, family.as_str(), &write("good.tsv", None));
        let out = String::from_utf8_lossy(&good.stdout).to_string()
            + &String::from_utf8_lossy(&good.stderr);
        assert!(
            good.status.success(),
            "{family}: a matching file exits 0: {out}"
        );

        let bad = run(var, family.as_str(), &write("bad.tsv", Some(2)));
        let out = String::from_utf8_lossy(&bad.stdout).to_string()
            + &String::from_utf8_lossy(&bad.stderr);
        assert!(
            !bad.status.success(),
            "{family}: a moved score exits non-zero: {out}"
        );
        // Every row is printed; the flagged ones say `differs`. Exactly one is
        // flagged, and it is the third row of the file.
        let flagged: Vec<&str> = out.lines().filter(|l| l.contains("differs")).collect();
        assert_eq!(flagged.len(), 1, "{family}: one row is flagged: {out}");
        assert!(
            flagged[0].starts_with("row 3:"),
            "{family}: the moved row is named: {out}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A file that names no tolerance is refused, not compared exactly.
#[test]
fn the_example_refuses_a_run_with_no_tolerance() {
    let status = Command::new(example())
        .env("RANK_PARITY_MODEL_DIR", test_model_dir(support::BERT))
        .env("RANK_PARITY_MODEL_FAMILY", "bert")
        .args(["--reference", "/nonexistent"])
        .output()
        .unwrap();
    assert!(!status.status.success());
    assert!(
        String::from_utf8_lossy(&status.stderr).contains("--tolerance"),
        "{status:?}"
    );
}
