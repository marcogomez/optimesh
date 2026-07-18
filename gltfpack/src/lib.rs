//! gltfpack, a glTF optimizer: it reads a glTF, GLB, or OBJ scene, optimizes and
//! quantizes its geometry, compresses the vertex data, and writes a compact glTF
//! or GLB back out.
//!
//! The crate is safe Rust and leans on the [`optimesh`] crate for the
//! geometry optimization primitives (vertex welding, cache/fetch reordering,
//! simplification, and vertex/index codecs).

#![deny(unsafe_code)]

pub mod animation;
pub mod cgltf;
pub mod data;
pub mod fast_obj;
pub mod fileio;
pub mod gltfpack;
pub mod image;
pub mod json;
pub mod material;
pub mod mesh;
pub mod node;
pub mod parsegltf;
pub mod parseobj;
pub mod stream;
pub mod write;

/// Keeps the vendored oracle's diagnostics out of the differential-test log.
///
/// The oracle prints warnings straight to file descriptor 2, which the test
/// harness output capture does not intercept, so they would otherwise leak into
/// the test output. Pointing that descriptor at /dev/null once at process start
/// suppresses them. Rust warnings and panic messages travel through the harness
/// capture instead, so they still appear.
#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_stderr {
    #[ctor::ctor]
    fn silence() {
        use std::os::unix::io::AsRawFd;
        if let Ok(devnull) = std::fs::File::create("/dev/null") {
            unsafe {
                libc::dup2(devnull.as_raw_fd(), 2);
            }
        }
    }
}
