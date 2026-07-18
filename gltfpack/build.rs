// Compiles the vendored upstream gltfpack C++ as a reference oracle when the
// `oracle` feature is enabled. The oracle is linked only into the test binary;
// the shipped crate is pure Rust.

/// A C++ oracle library build with the flags every oracle needs:
/// -ffp-contract=off disables fused multiply-add contraction, so the C code
/// rounds each multiply and add separately the way the Rust code does and the
/// differential tests see identical floating-point results, and
/// _GLIBCXX_NO_ASSERTIONS keeps release-container semantics on distros that
/// harden libstdc++ with default-on assertions (which abort on the upstream
/// &vector[0]-of-empty idiom).
fn cpp_oracle() -> cc::Build {
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++11")
        .flag("-ffp-contract=off")
        .define("_GLIBCXX_NO_ASSERTIONS", None)
        .include("oracle/vendor/gltf")
        .warnings(false);
    build
}

/// A C oracle library build (cgltf and fast_obj are C, not C++).
fn c_oracle() -> cc::Build {
    let mut build = cc::Build::new();
    build
        .flag("-ffp-contract=off")
        .include("oracle/vendor/extern")
        .warnings(false);
    build
}

/// With the `oracle` feature enabled, compiles each vendored translation unit
/// into its own static library. The split follows the C++ source's own link
/// groups so each oracle resolves the symbols its neighbours expose (the
/// per-library comments below note which library provides which symbols).
fn main() {
    println!("cargo:rerun-if-changed=oracle");

    if std::env::var("CARGO_FEATURE_ORACLE").is_err() {
        return;
    }

    cpp_oracle()
        .file("oracle/shim.cpp")
        .file("oracle/vendor/gltf/json.cpp")
        .file("oracle/vendor/gltf/fileio.cpp")
        .compile("gltfpack_oracle");

    c_oracle()
        .file("oracle/cgltf_oracle.c")
        .compile("cgltf_oracle");

    // gltfpack's stream writers link the scalar meshoptimizer; compile it with
    // SIMD off so it matches the pure-Rust scalar port.
    cpp_oracle()
        .define("MESHOPTIMIZER_NO_SIMD", None)
        .include("oracle/vendor/src")
        .file("oracle/stream_oracle.cpp")
        .file("oracle/vendor/gltf/stream.cpp")
        .file("oracle/vendor/src/quantization.cpp")
        .file("oracle/vendor/src/vertexcodec.cpp")
        .file("oracle/vendor/src/indexcodec.cpp")
        .file("oracle/vendor/src/vertexfilter.cpp")
        .compile("stream_oracle");

    // gltfpack's geometry processing links a wider slice of the scalar
    // meshoptimizer; mesh.cpp is pulled in via the shim to reach its statics.
    cpp_oracle()
        .define("MESHOPTIMIZER_NO_SIMD", None)
        .include("oracle/vendor/src")
        .file("oracle/mesh_oracle.cpp")
        .file("oracle/vendor/src/indexgenerator.cpp")
        .file("oracle/vendor/src/tangentspace.cpp")
        .file("oracle/vendor/src/simplifier.cpp")
        .file("oracle/vendor/src/vcacheoptimizer.cpp")
        .file("oracle/vendor/src/vfetchoptimizer.cpp")
        .file("oracle/vendor/src/spatialorder.cpp")
        .compile("mesh_oracle");

    // node.cpp is self-contained (only its own helpers + libm).
    cpp_oracle()
        .file("oracle/node_oracle.cpp")
        .file("oracle/vendor/gltf/node.cpp")
        .compile("node_oracle");

    // material.cpp comparison helpers; the shim parses glTF via cgltf (linked
    // from cgltf_oracle) and reuses areExtrasEqual from mesh_oracle.
    cpp_oracle()
        .file("oracle/material_oracle.cpp")
        .compile("material_oracle");

    // animation.cpp resampling; cgltf_node_transform_world links from cgltf_oracle.
    cpp_oracle()
        .file("oracle/animation_oracle.cpp")
        .compile("animation_oracle");

    // write.cpp JSON serializers; append() links from gltfpack_oracle (json.cpp),
    // readImage from material_oracle.
    cpp_oracle()
        .file("oracle/write_oracle.cpp")
        .compile("write_oracle");

    // image.cpp is self-contained byte parsing; getExtension/readFile/getFullPath
    // link from gltfpack_oracle, cgltf_* from cgltf_oracle.
    cpp_oracle()
        .file("oracle/image_oracle.cpp")
        .compile("image_oracle");

    // fast_obj number parsers (parse_float/parse_int) for the OBJ input port.
    c_oracle()
        .file("oracle/fastobj_oracle.c")
        .compile("fastobj_oracle");

    // End-to-end process() oracle: #includes parsegltf.cpp for the scene parsers
    // and carries a verbatim copy of the static process(). All writers/processors
    // it calls link from the other oracle libs; meshopt decode symbols (for the
    // compiled-but-unused decompressMeshopt) come from stream_oracle.
    cpp_oracle()
        .define("MESHOPTIMIZER_NO_SIMD", None)
        .include("oracle/vendor/src")
        .file("oracle/process_oracle.cpp")
        .compile("process_oracle");
}
