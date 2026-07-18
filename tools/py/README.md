# Vendored Python helpers

Upstream meshoptimizer's Python development scripts, vendored unchanged from
commit `b2faaa14d61c37180299f7c888ead0612a1a8730` (they are already portable in
their natural language, so a Rust rewrite would add nothing):

- `bitmask.py` - uses the Z3 solver to derive magic constants for codec bit
  tricks (`pip install z3-solver` to run). A derivation aid, not a build step.
- `gltfbasis.py` - batch-encodes textures with an external `basisu` binary and
  plots quality/size trade-offs (needs matplotlib). Tied to texture encoding,
  which the pure-Rust port does not do.
- `wasmpack.py` - packs a wasm binary into the upstream JavaScript modules'
  embedded-base64 form. `cargo xtask js` drives it after each wasm rebuild, so
  the shipped modules embed the Rust-built binary.

Refreshed by `cargo xtask vendor` along with the oracle sources.
