//! Development tools for meshoptimizer. The library part is the sdefl DEFLATE
//! compressor, which the vertex-cache tuner uses to measure compressed index
//! sizes; the binaries are the codec benchmark, the codec test, and the
//! vertex-cache tuner and tester.
//!
//! Behind the `tester` feature, the `meshletgpu` module hosts a portable WGSL
//! meshlet decoder on a wgpu harness that a differential test drives against
//! the library's CPU decoder, and `vcachetester` probes real GPU vertex caches.

#![deny(unsafe_code)]

pub mod meshletgpu;
pub mod sdefl;
pub mod util;
pub mod vcachetester;
pub mod vcachetuner;

/// Serializes oracle calls: the C oracle keeps one static sdefl state, so
/// concurrent test threads must not enter it simultaneously.
#[cfg(all(test, feature = "oracle"))]
fn oracle_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().expect("oracle lock is never poisoned")
}
