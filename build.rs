//! Build script for the differential-test oracle.
//!
//! When the `oracle` or `oracle-simd` feature is on, this compiles the vendored
//! upstream meshoptimizer C++ and links it into the test binary so the Rust
//! port can be checked against it. With no oracle feature, this does nothing and
//! the crate is pure Rust.

use std::path::Path;

/// Compiles the vendored C++ oracle and emits its link directives when an
/// oracle feature is enabled; a no-op that keeps the crate pure Rust otherwise.
fn main() {
    println!("cargo:rerun-if-changed=oracle");

    let scalar_oracle = std::env::var_os("CARGO_FEATURE_ORACLE").is_some();
    let simd_oracle = std::env::var_os("CARGO_FEATURE_ORACLE_SIMD").is_some();
    // one build compiles a single oracle object, scalar or vectorized, so the
    // two are contradictory together. rejecting it here stops the scalar branch
    // below from silently winning and diffing a vectorized run against the
    // wrong reference.
    if scalar_oracle && simd_oracle {
        panic!("features `oracle` (scalar C++ reference) and `oracle-simd` (vectorized) are mutually exclusive; enable exactly one");
    }
    if !scalar_oracle && !simd_oracle {
        return;
    }

    let vendor = Path::new("oracle/vendor");
    let mut build = cc::Build::new();
    build.cpp(true).include(vendor);

    for entry in std::fs::read_dir(vendor).expect("oracle/vendor must exist") {
        let path = entry.expect("readable dir entry").path();
        // skip editor droppings and macOS AppleDouble files, which are not C++
        let hidden = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'));
        if !hidden && path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            build.file(path);
        }
    }
    // exposes the header-inline quantize helpers under C linkage for the tests
    build.file("oracle/shim.cpp");

    // some distros harden libstdc++ with default-on subscript assertions, which
    // abort on the upstream &vector[0]-of-empty idiom; the oracle must keep the
    // upstream's release-container semantics
    build.define("_GLIBCXX_NO_ASSERTIONS", None);

    // Strict IEEE evaluation, so the oracle is a deterministic ground truth.
    // Both oracles need this: it stops the compiler contracting a multiply and an
    // add into an FMA behind our back, which it does by default wherever FMA is
    // in the baseline (aarch64, not x86-64). The vector paths are unaffected
    // either way, since they name their fused operations as intrinsics.
    build.flag_if_supported("-ffp-contract=off");

    if scalar_oracle {
        build.define("MESHOPTIMIZER_NO_SIMD", None);
    }

    build.compile("meshopt_oracle");
}
