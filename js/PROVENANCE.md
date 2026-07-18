# js/ provenance

The JavaScript modules, type declarations, tests, and package metadata are
vendored from upstream meshoptimizer commit
`b2faaa14d61c37180299f7c888ead0612a1a8730` with exactly one class of change:
the base64-style wasm payloads embedded in the `// embed!`-marked strings are
regenerated from the pure-Rust `js/wasm` crate instead of the C++ builds.

- `js/wasm/` (ours): a wasm32 cdylib exporting the C ABI the glue expects
  (symbol names, argument orders, the sbrk allocation protocol, and in-place
  index optimization), one cargo feature per module so each file embeds a
  lean binary.
- `meshopt_decoder.mjs`/`.cjs` embed the decoder build in both the `base` and
  `simd` slots (the Rust build is scalar; the runtime SIMD detector simply
  picks the same module).
- Everything else (`meshopt_*.js`, `*.test.js`, `*.d.ts`, `index.js`,
  `benchmark.js`, `wasi_trace.js`, `package.json`, `README.md`) is upstream,
  byte-for-byte.

Regenerate the wasm payloads and run the upstream test suites with:
`cargo xtask js`. The suites (encoder 19, decoder 21, simplifier 10,
clusterizer 4, tangents 2) run unmodified against the Rust-backed modules.
