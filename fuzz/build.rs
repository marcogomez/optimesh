/// Compiles the library crate's vendored C++ so the fuzz targets can compare
/// against it: every fuzz input runs through both implementations. Disabling
/// SIMD and floating-point contraction makes the C code round its arithmetic
/// the same way the scalar Rust does, so both reach the same output on a given
/// input. NDEBUG gives the reference release semantics (fuzz inputs are valid
/// by construction, but the comparison targets shipped behavior).
fn main() {
    println!("cargo:rerun-if-changed=../oracle/vendor");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++11")
        .flag("-ffp-contract=off")
        .define("MESHOPTIMIZER_NO_SIMD", None)
        .define("NDEBUG", None)
        .define("_GLIBCXX_NO_ASSERTIONS", None)
        .warnings(false);

    for entry in std::fs::read_dir("../oracle/vendor").expect("library vendor dir") {
        let path = entry.expect("readable dir entry").path();
        let hidden = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'));
        if !hidden && path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            build.file(path);
        }
    }
    build.compile("meshopt_fuzz_oracle");
}
