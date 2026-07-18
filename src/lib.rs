//! A pure-Rust port of the meshoptimizer geometry processing library.
//!
//! Each module corresponds to one component of the upstream C++ library and is
//! verified bit-exact against it by differential tests (enable the `oracle`
//! feature to run them, or `oracle-simd` to check the vectorized paths against
//! upstream's own). The library has no C dependency and builds for
//! `wasm32-unknown-unknown`.
//!
//! A default build is entirely safe Rust. The `simd` feature adds `unsafe` in
//! two forms and no others: `src/simd.rs`, which moves vectors to and from memory,
//! and one call per public entry point to enter a `#[target_feature]` path. The
//! vector arithmetic in between is safe, so no kernel is an `unsafe fn`.

#![deny(unsafe_code)]

/// The vector load/store boundary: the only code here that takes a raw pointer.
#[cfg(feature = "simd")]
#[macro_use]
mod simd;

pub mod allocator;
pub mod clusterizer;
pub mod indexanalyzer;
pub mod indexcodec;
pub mod indexgenerator;
pub mod meshletcodec;
pub mod meshletutils;
pub mod opacitymap;
pub mod overdrawoptimizer;
pub mod partition;
pub mod quantization;
pub mod rasterizer;
pub mod simplifier;
pub mod spatialorder;
pub mod stripifier;
pub mod tangentspace;
pub mod vcacheoptimizer;
pub mod vertexcodec;
pub mod vertexfilter;
pub mod vfetchoptimizer;

/// Shared serialization point for the differential tests.
///
/// The C++ oracle keeps process-global state (an encoder version, an allocator
/// hook). Cargo runs tests on many threads at once, so every test that calls
/// into the oracle holds this lock for its duration to keep that global state
/// from being raced.
#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
mod test_oracle {
    use std::sync::{Mutex, MutexGuard, OnceLock};

    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    /// Acquires the global oracle lock, recovering from a poisoned mutex so one
    /// failing test does not cascade into every later test panicking on lock.
    pub fn lock() -> MutexGuard<'static, ()> {
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
