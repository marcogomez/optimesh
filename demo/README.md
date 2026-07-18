# demo

The meshoptimizer demo testbed and its companion browser viewers.

## Native testbed

`demo <mesh.obj...>` runs every library algorithm over each mesh and prints
size/quality/timing statistics; `demo -n <mesh.obj>` runs the cluster-LOD
(Nanite-style) demo built on the `clusterlod` module; `demo -d <mesh.obj>`
runs the development subset.

```sh
cargo run --release -- pirate.obj
cargo run --release -- -n pirate.obj
```

The reference testbed embeds a unit-test suite that runs when invoked with no
arguments; those tests live in the library crate as `tests/upstream/` and run
under a plain `cargo test`. Output parity with the C++ testbed is proven by
`tests/demo_oracle.rs` (the `oracle` feature), which compiles the vendored C
demo and diffs both programs' output on `pirate.obj`.

## Browser demos

`index.html` renders `pirate.glb` with Three.js through the Meshopt glTF
decoder; `simplify.html` is an interactive simplification playground. Both
import the shipped JavaScript modules from the repo-root `js/` package
(`../js/meshopt_decoder.mjs`, `../js/meshopt_simplifier.js`), which are backed
by the Rust wasm build, so they exercise the port directly.

Serve the repository root (not this directory) so the `../js/` and `/js/`
imports resolve, then open `/demo/index.html`:

```sh
python3 -m http.server        # from the repository root
# then browse to http://localhost:8000/demo/index.html
```

`simplify.html`'s optional "auto update" reload uses absolute `/js/` paths and
likewise expects the server rooted at the repository root.

## GPU meshlet decoder

The reference GPU decoder for meshopt-encoded meshlets is provided as a
portable WGSL shader with a wgpu differential test in the `tools` crate (run
with `cargo test --features tester` there); see that crate for details.

## Assets and provenance

`pirate.obj`, `pirate.glb`, `index.html`, and `simplify.html` are vendored
from upstream meshoptimizer (`demo/`) unmodified. `oracle/` holds the
test-only C++ sources; see `oracle/PROVENANCE.txt`.
