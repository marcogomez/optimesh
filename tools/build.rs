// Compiles the vendored C sources as a reference oracle when the `oracle`
// feature is enabled. The oracle is linked only into the test binary; the
// shipped tools are pure Rust.

fn main() {
    println!("cargo:rerun-if-changed=oracle");

    if std::env::var("CARGO_FEATURE_ORACLE").is_err() {
        return;
    }

    // sdefl is pure integer code, so no floating-point flags are needed.
    cc::Build::new()
        .include("oracle/vendor/extern")
        .file("oracle/sdefl_oracle.c")
        .warnings(false)
        .compile("sdefl_oracle");

    // The tuner shim needs the scalar meshoptimizer (from the library crate's
    // vendor tree) and the fast_obj implementation (objloader.cpp). NDEBUG
    // gives release semantics: the tuner's zero-vertex-size fetch
    // canonicalization trips debug asserts otherwise.
    let mut tuner = cc::Build::new();
    tuner
        .cpp(true)
        .std("c++11")
        .flag("-ffp-contract=off")
        .define("MESHOPTIMIZER_NO_SIMD", None)
        .define("NDEBUG", None)
        .define("_GLIBCXX_NO_ASSERTIONS", None)
        .file("oracle/tuner_oracle.cpp")
        .file("oracle/vendor/tools/objloader.cpp")
        .warnings(false);
    for entry in std::fs::read_dir("../oracle/vendor").expect("library vendor dir") {
        let path = entry.expect("readable dir entry").path();
        let hidden = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'));
        if !hidden && path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            tuner.file(path);
        }
    }
    tuner.compile("tuner_oracle");
}
