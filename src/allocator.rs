//! Scratch allocation strategy.
//!
//! Every module in this crate allocates its temporary buffers with `Vec` and
//! `Box`, which route through Rust's global allocator. A host that needs custom
//! allocation installs a `#[global_allocator]`, and that covers this crate's
//! scratch transparently, with no per-call plumbing.
//!
//! There is therefore no per-call allocator hook in this crate, and none is
//! needed.
