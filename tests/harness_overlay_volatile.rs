//! THE TEST HARNESS'S /etc OVERLAY IS `volatile` (yaadgaar 1385).
//!
//! Each boot case runs under `unshare -rm` with an overlay over `/etc`. When
//! the last process in that mount namespace exits, the kernel unmounts the
//! overlay, and unmounting a NON-volatile overlay syncs its whole upper
//! filesystem. On a CI runner that is the root disk with the cargo build's
//! dirty pages, so a refused boot can take more than the 20 s wait to exit.
//! `volatile` skips that sync; the upper directory is thrown away anyway.

/// The harness, read at compile time so this cannot pass against a file that
/// is not in the tree.
const HARNESS: &str = include_str!("support/mod.rs");

#[test]
fn the_etc_overlay_is_mounted_volatile() {
    let mount = HARNESS
        .lines()
        .find(|l| l.contains("mount -t overlay"))
        .expect("the harness script mounts an overlay");
    let options = mount
        .split("-o \"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("the overlay mount line has a quoted -o option string");
    assert!(
        options.split(',').any(|o| o == "volatile"),
        "overlay options lack `volatile`: {options}"
    );
}
