# optimesh

`optimesh` is a pure-Rust port of [meshoptimizer](https://github.com/zeux/meshoptimizer)
v1.1 (upstream commit `b2faaa1`), plus a port of its gltfpack glTF optimizer in
`gltfpack/`. Every algorithm is proven bit-exact against the upstream C++,
compiled as a test-only oracle: differential tests run identical inputs through
both implementations and assert identical output (integers exact, floats
compared bit-for-bit). The library and gltfpack are safe Rust
(`#![deny(unsafe_code)]`) and build for `wasm32-unknown-unknown`. A default
build contains no `unsafe` at all. The optional `simd` feature adds it in two
forms and no others: `src/simd.rs`, which moves vectors to and from memory, and
one call per public entry point to enter a `#[target_feature]` path. The vector
arithmetic between them is safe, so no kernel is an `unsafe fn`. The only other
`unsafe` is the JavaScript ABI shim (`js/wasm`, at its raw-pointer boundary) and
the test-only oracle FFI.

- `src/` - the library: all 20 upstream translation units (index generation and
  compression, vertex cache/fetch/overdraw optimization, simplification,
  clusterization and meshlets, vertex/index codecs and filters, stripification,
  quantization, tangent generation, spatial ordering, rasterization-based
  analysis).
- `gltfpack/` - the tool: a working `gltfpack` CLI producing byte-identical
  output to upstream for glTF/GLB and OBJ inputs (texture re-encoding excluded;
  it needs non-Rust encoders).
- `tools/` - the development tools: `codectest` (codec compression analysis),
  `codecbench` (codec throughput benchmark), `vcachetuner` (the differential-
  evolution tuner behind the vertex-cache score tables, with a byte-identical
  sdefl deflate port), `vcachetester` and a WGSL GPU meshlet decoder (both on
  wgpu, behind the `tester` feature), and the vendored Python helpers under
  `tools/py/`.
- `demo/` - the demo testbed (`demo <mesh.obj>` prints every algorithm's
  size/quality statistics; `-n` runs the cluster-LOD/Nanite demo built on the
  `clusterlod` module, `-d` the development subset), printing output identical
  to the upstream testbed. Its unit test suite lives in the library crate as
  `tests/upstream/` and runs in a plain `cargo test`. The `index.html` and
  `simplify.html` browser demos run against the shipped `js/` modules (serve
  the repo root; see `demo/README.md`).
- `fuzz/` - cargo-fuzz targets for the codecs, clusterizer, and simplifier,
  fuzzing differentially: every input runs through the Rust port and the C
  reference, and outputs must match. `cargo xtask fuzz [secs]` runs all
  three targets bounded (default 60s each); run one directly with
  `cargo +nightly fuzz run <codec|cluster|simplify>`. Both need a nightly
  toolchain and `cargo install cargo-fuzz`. The corpus under `fuzz/corpus/`
  is generated, not tracked: libFuzzer saves an input there whenever it
  reaches new coverage, so a fresh clone starts cold and rebuilds coverage
  simply by fuzzing (bound a session with `-- -max_total_time=<secs>`).
  `cargo +nightly fuzz cmin <target>` minimizes a grown corpus to the subset
  that preserves coverage; any crash or divergence lands as a reproducer
  file under `fuzz/artifacts/`.
- `js/` - the JavaScript packages (decoder/encoder/simplifier/clusterizer/
  tangents): upstream's glue and tests, byte-for-byte, with the embedded wasm
  regenerated from the `js/wasm` Rust shim. All 56 upstream JS tests pass
  unmodified; rebuild and retest with `cargo xtask js`.

## Using it

```sh
cargo build --release                      # the library
cd gltfpack && cargo build --release       # the gltfpack CLI
./target/release/gltfpack -i scene.gltf -o scene.glb
```

Minimum supported Rust: 1.87. No runtime dependencies beyond `libm`.

The optional `simd` feature ports upstream's vectorized paths: SSE2 through
SSE4.1 on x86_64, NEON on aarch64, and simd128 on wasm32. On x86_64 anything
above the SSE2 baseline is chosen at runtime, so the build stays portable. wasm
needs the feature enabled at compile time:

```sh
cargo build --release --features simd
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --features simd \
  --target wasm32-unknown-unknown
```

## Verifying it

All correctness proof is differential and needs a C++ toolchain (the `oracle`
feature compiles the vendored upstream into the test binary; it is never part
of a normal build).

```sh
cargo xtask check      # the full gate (fmt, clippy, tests, wasm, doc, vendor, coverage)
cargo test --features oracle                  # library suite only
cd gltfpack && cargo test --features oracle   # gltfpack suite only
```

The vectorized paths are proven against upstream's *own* vectorized paths, which
the `oracle-simd` feature compiles instead of the scalar reference:

```sh
cargo test --features simd,oracle-simd
```

The two oracles are not interchangeable. Upstream's vector filters use hardware
reciprocal and rsqrt approximations, and its scalar filters use exact division
and square root, so the two disagree by design and each arch's approximation
disagrees with the others. `simd` therefore matches `oracle-simd`, and the
scalar build matches `oracle`; pairing a build against the other oracle will
report differences in the vertex filters that are not defects. Every other
vectorized path is integer-only and matches both oracles bit for bit.

To run the aarch64 suite on an x86 host, install `qemu-user` and
`g++-aarch64-linux-gnu` (the runner is already configured in `.cargo/config.toml`):

```sh
rustup target add aarch64-unknown-linux-gnu
CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++ \
CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
  cargo test --release --features simd,oracle-simd --target aarch64-unknown-linux-gnu
```

## Development

Every change must pass `cargo xtask check`, which runs the full gate:
bit-exactness against the oracle for both the scalar and the vectorized paths,
formatting, clippy, wasm-cleanliness, rustdoc, the source-hygiene scan,
vendored-source integrity, and the public-API coverage ledger. The gate covers
the host architecture; the aarch64 suite is a manual cross-run (see above).
Every `cargo xtask` command:

| Command | What it does |
| --- | --- |
| `check` | run every quality gate |
| `scan` | run the source-hygiene scan on its own |
| `tidy` | delete macOS AppleDouble (`._*`) and `.DS_Store` files, which break the oracle build |
| `vendor <path>` | refresh the vendored upstream from a local checkout |
| `vendor --clone <ref>` | the same, cloning `zeux/meshoptimizer` at `<ref>` first |
| `vendor-verify` | check the vendored C++ still matches the recorded hashes |
| `coverage` | check every public C function has a coverage-ledger row |
| `js` | rebuild the wasm modules and run the JS test suites |
| `fuzz [secs]` | fuzz all three cargo-fuzz targets differentially, bounded (default 60s each) |

The C++ under each `oracle/` directory is a pinned, byte-verified copy of
upstream (the commit is recorded in the per-directory `PROVENANCE.txt` files);
never edit it by hand.

### Staying in sync with upstream

The vendored oracle is the reference the Rust port is proven against, so moving
to a newer upstream goes like this:

1. `cargo xtask vendor --clone <upstream-ref>` (or `vendor <path>` for a local
   checkout) copies the new sources into every `oracle/vendor` tree, refreshes
   the browser-demo assets, re-pins the `PROVENANCE.txt` files to the new
   commit, and regenerates the integrity manifest.
2. `cargo xtask check` re-runs the differential tests against the new upstream;
   any behavioral change surfaces as a failing oracle test.
3. Port each divergence in the Rust code until the oracle tests pass again.
4. `cargo xtask coverage` flags any public function the new upstream added that
   is not yet ported or accounted for.

Between syncs, `cargo xtask vendor-verify` (also run by `check`) guarantees the
vendored C++ has not drifted from its recorded hashes.

## License

MIT, matching upstream meshoptimizer.
