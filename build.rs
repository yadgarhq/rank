//! Generates `yadgar/rank/v1` (R1) and the `yadgar/common/v1` Scope it
//! carries from the vendored `proto/` (D70). The same shape as yadgarhq/task's
//! build script: the server half only, because rank calls no other module.

use std::path::Path;

/// Where protoc finds the well-known types, for a protoc that does not bundle
/// them. `PROTOC_INCLUDE` wins; the Debian package path is the fallback the
/// shared build image carries.
fn well_known_include() -> Option<String> {
    if let Ok(dir) = std::env::var("PROTOC_INCLUDE") {
        return Some(dir);
    }
    Path::new("/usr/include/google/protobuf/timestamp.proto")
        .exists()
        .then(|| "/usr/include".to_string())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=proto");
    println!("cargo:rerun-if-env-changed=PROTOC_INCLUDE");

    let mut includes = vec!["proto".to_string()];
    includes.extend(well_known_include());
    let includes: Vec<&str> = includes.iter().map(String::as_str).collect();

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(
            &[
                "proto/yadgar/common/v1/common.proto",
                "proto/yadgar/rank/v1/rank.proto",
            ],
            &includes[..],
        )?;
    Ok(())
}
