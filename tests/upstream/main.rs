//! Native Rust tests covering hardcoded encoded streams, malformed-input
//! rejection, roundtrips, and algorithm invariants, all independent of the
//! differential oracle (this file runs under a plain `cargo test`).
//!
//! Tests that flip the process-global codec versions hold the fixtures module's
//! version lock and restore the defaults when done.

mod clusterizer;
mod filters;
mod fixtures;
mod index_codec;
mod index_generator;
mod meshlet_codec;
mod opacity_tangents;
mod partition_remap;
mod quantization;
mod simplifier;
mod vertex_codec;
