//! Golden byte gate.
//!
//! Committed SHA-256 hashes of the differential oracle's output over a fixed,
//! deterministic corpus of the bit-exact codecs and quantizers. A plain
//! `cargo test` recomputes the pure-Rust output over the same corpus and
//! asserts the hashes match, so a parity regression is caught even where no C++
//! toolchain is present and the `oracle` differential tests cannot run. With
//! the `oracle` feature the same corpus is additionally run through the vendored
//! C++ and checked against both the committed hashes and the Rust output.
//!
//! Refresh the committed hashes after a re-vendor with:
//!   BAKE_GOLDENS=1 cargo test --features oracle --test goldens

use optimesh::indexcodec::{
    encode_index_buffer, encode_index_buffer_bound, encode_index_sequence,
    encode_index_sequence_bound, set_encode_index_version,
};
use optimesh::quantization::{quantize_float, quantize_half};
use optimesh::vertexcodec::{encode_vertex_buffer_bound, encode_vertex_buffer_level};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Serializes the two golden tests: both drive the process-global codec version
/// (and, under the oracle feature, the C library's global state), so they must
/// not run at the same time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Path to the committed manifest of golden case hashes.
const MANIFEST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/goldens/manifest.tsv");

/// Whether the run should rewrite the committed hashes instead of checking them.
fn baking() -> bool {
    std::env::var_os("BAKE_GOLDENS").is_some()
}

// The corpus inputs are generated here and shared by the Rust and oracle
// runners, so both encode the exact same bytes.

/// A vertex buffer whose consecutive bytes drift by small amounts, so the codec
/// exercises its narrow bit widths rather than only literals. Returns the bytes,
/// the vertex count, and the per-vertex size.
fn vertex_input(seed: u64) -> (Vec<u8>, usize, usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let vertex_count = 256usize;
    let vertex_size = 16usize;
    let mut data = vec![0u8; vertex_count * vertex_size];
    let mut current = vec![0u8; vertex_size];
    for b in current.iter_mut() {
        *b = rng.gen();
    }
    for v in 0..vertex_count {
        for k in 0..vertex_size {
            if rng.gen_bool(0.3) {
                current[k] = current[k].wrapping_add(rng.gen_range(0u8..4).wrapping_sub(2));
            }
            data[v * vertex_size + k] = current[k];
        }
    }
    (data, vertex_count, vertex_size)
}

/// A triangle index buffer over `VERTEX_COUNT` vertices.
fn index_input(seed: u64) -> (Vec<u32>, usize) {
    const VERTEX_COUNT: u32 = 128;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let index_count = 128usize * 3;
    let indices = (0..index_count)
        .map(|_| rng.gen_range(0..VERTEX_COUNT))
        .collect();
    (indices, VERTEX_COUNT as usize)
}

/// The float values the quantizer cases run over.
fn quant_sweep() -> Vec<f32> {
    (0..1000).map(|i| (i as f32) / 500.0 - 1.0).collect()
}

/// Lowercase-hex SHA-256 of `bytes`.
fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Reads the committed manifest into a `case -> sha256` map, or `None` if it
/// does not exist yet.
fn read_manifest() -> Option<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(MANIFEST).ok()?;
    Some(
        text.lines()
            .filter_map(|line| line.split_once('\t'))
            .map(|(name, sha)| (name.to_string(), sha.to_string()))
            .collect(),
    )
}

/// Runs the pure-Rust implementation over the corpus. Available in every build,
/// so the toolchain-free gate can run without the oracle.
fn rust_goldens() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();

    let (vertices, vc, vs) = vertex_input(1);
    for &version in &[0i32, 1] {
        let mut buf = vec![0u8; encode_vertex_buffer_bound(vc, vs)];
        let n = encode_vertex_buffer_level(&mut buf, &vertices, vc, vs, 2, version);
        buf.truncate(n);
        out.push((format!("vertex/encode_v{version}"), buf));
    }

    let (indices, vc) = index_input(2);
    for &version in &[0i32, 1] {
        set_encode_index_version(version);

        let mut buf = vec![0u8; encode_index_buffer_bound(indices.len(), vc)];
        let n = encode_index_buffer(&mut buf, &indices);
        buf.truncate(n);
        out.push((format!("index/encode_v{version}"), buf));

        let mut seq = vec![0u8; encode_index_sequence_bound(indices.len(), vc)];
        let sn = encode_index_sequence(&mut seq, &indices);
        seq.truncate(sn);
        out.push((format!("index_sequence/encode_v{version}"), seq));
    }
    set_encode_index_version(1);

    let sweep = quant_sweep();
    let mut half = Vec::new();
    for &v in &sweep {
        half.extend_from_slice(&quantize_half(v).to_le_bytes());
    }
    out.push(("quantize/half".to_string(), half));
    for bits in [8u32, 10, 16] {
        let mut floats = Vec::new();
        for &v in &sweep {
            floats.extend_from_slice(&quantize_float(v, bits).to_bits().to_le_bytes());
        }
        out.push((format!("quantize/float_{bits}"), floats));
    }

    out
}

/// The toolchain-free regression gate: the pure-Rust output over the corpus must
/// hash to the committed values.
#[test]
fn goldens_match_committed() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if baking() {
        // The bake path runs through the oracle in `goldens_oracle`.
        return;
    }
    let manifest = read_manifest().expect(
        "goldens/manifest.tsv missing; bake it with \
         `BAKE_GOLDENS=1 cargo test --features oracle --test goldens`",
    );
    let rust = rust_goldens();

    let mut problems = Vec::new();
    let mut produced = std::collections::BTreeSet::new();
    for (name, bytes) in &rust {
        produced.insert(name.clone());
        let got = hash(bytes);
        match manifest.get(name) {
            Some(want) if *want == got => {}
            Some(want) => problems.push(format!("  {name}: got {got}, want {want}")),
            None => problems.push(format!("  {name}: produced but absent from the manifest")),
        }
    }
    for name in manifest.keys() {
        if !produced.contains(name) {
            problems.push(format!("  {name}: in the manifest but not produced"));
        }
    }
    assert!(
        problems.is_empty(),
        "golden mismatch:\n{}",
        problems.join("\n")
    );
}

#[cfg(any(feature = "oracle", feature = "oracle-simd"))]
mod oracle {
    use super::*;

    extern "C" {
        fn meshopt_encodeVertexBufferBound(vertex_count: usize, vertex_size: usize) -> usize;
        fn meshopt_encodeVertexBufferLevel(
            buffer: *mut u8,
            buffer_size: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
            level: i32,
            version: i32,
        ) -> usize;
        fn meshopt_encodeIndexVersion(version: i32);
        fn meshopt_encodeIndexBufferBound(index_count: usize, vertex_count: usize) -> usize;
        fn meshopt_encodeIndexBuffer(
            buffer: *mut u8,
            buffer_size: usize,
            indices: *const u32,
            index_count: usize,
        ) -> usize;
        fn meshopt_encodeIndexSequenceBound(index_count: usize, vertex_count: usize) -> usize;
        fn meshopt_encodeIndexSequence(
            buffer: *mut u8,
            buffer_size: usize,
            indices: *const u32,
            index_count: usize,
        ) -> usize;
        fn meshopt_quantizeHalf(v: f32) -> u16;
        fn meshopt_quantizeFloat(v: f32, n: i32) -> f32;
    }

    /// Runs the vendored C++ over the identical corpus. Its hashes are the
    /// committed goldens (baked), and the ground truth the Rust output is
    /// checked against.
    pub fn goldens() -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();

        let (vertices, vc, vs) = vertex_input(1);
        for &version in &[0i32, 1] {
            let bound = unsafe { meshopt_encodeVertexBufferBound(vc, vs) };
            let mut buf = vec![0u8; bound];
            let n = unsafe {
                meshopt_encodeVertexBufferLevel(
                    buf.as_mut_ptr(),
                    bound,
                    vertices.as_ptr(),
                    vc,
                    vs,
                    2,
                    version,
                )
            };
            buf.truncate(n);
            out.push((format!("vertex/encode_v{version}"), buf));
        }

        let (indices, vc) = index_input(2);
        for &version in &[0i32, 1] {
            unsafe { meshopt_encodeIndexVersion(version) };

            let bound = unsafe { meshopt_encodeIndexBufferBound(indices.len(), vc) };
            let mut buf = vec![0u8; bound];
            let n = unsafe {
                meshopt_encodeIndexBuffer(buf.as_mut_ptr(), bound, indices.as_ptr(), indices.len())
            };
            buf.truncate(n);
            out.push((format!("index/encode_v{version}"), buf));

            let sbound = unsafe { meshopt_encodeIndexSequenceBound(indices.len(), vc) };
            let mut seq = vec![0u8; sbound];
            let sn = unsafe {
                meshopt_encodeIndexSequence(
                    seq.as_mut_ptr(),
                    sbound,
                    indices.as_ptr(),
                    indices.len(),
                )
            };
            seq.truncate(sn);
            out.push((format!("index_sequence/encode_v{version}"), seq));
        }
        unsafe { meshopt_encodeIndexVersion(1) };

        let sweep = quant_sweep();
        let mut half = Vec::new();
        for &v in &sweep {
            let h = unsafe { meshopt_quantizeHalf(v) };
            half.extend_from_slice(&h.to_le_bytes());
        }
        out.push(("quantize/half".to_string(), half));
        for bits in [8i32, 10, 16] {
            let mut floats = Vec::new();
            for &v in &sweep {
                let q = unsafe { meshopt_quantizeFloat(v, bits) };
                floats.extend_from_slice(&q.to_bits().to_le_bytes());
            }
            out.push((format!("quantize/float_{bits}"), floats));
        }

        out
    }
}

/// Writes the manifest from `entries`, sorted by case name.
#[cfg(any(feature = "oracle", feature = "oracle-simd"))]
fn write_manifest(entries: &[(String, String)]) {
    let mut sorted = entries.to_vec();
    sorted.sort();
    let body: String = sorted
        .iter()
        .map(|(name, sha)| format!("{name}\t{sha}\n"))
        .collect();
    let path = std::path::Path::new(MANIFEST);
    std::fs::create_dir_all(path.parent().expect("manifest path has a parent"))
        .expect("create goldens dir");
    std::fs::write(path, body).expect("write manifest");
}

/// With the oracle available: bake the committed hashes from the C++ output, or
/// (default) confirm the committed hashes still equal the oracle output and that
/// the Rust output matches the oracle byte-for-byte on the corpus.
#[cfg(any(feature = "oracle", feature = "oracle-simd"))]
#[test]
fn goldens_oracle() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let oracle = oracle::goldens();

    if baking() {
        let entries: Vec<_> = oracle
            .iter()
            .map(|(name, bytes)| (name.clone(), hash(bytes)))
            .collect();
        write_manifest(&entries);
        eprintln!("baked {} golden cases from the oracle", entries.len());
        return;
    }

    let manifest = read_manifest().expect("goldens/manifest.tsv missing; bake it first");
    let mut problems = Vec::new();
    for (name, bytes) in &oracle {
        let got = hash(bytes);
        match manifest.get(name) {
            Some(want) if *want == got => {}
            other => problems.push(format!("  {name}: oracle {got}, manifest {other:?}")),
        }
    }

    let rust = rust_goldens();
    assert_eq!(
        rust.len(),
        oracle.len(),
        "rust and oracle produced different case counts"
    );
    for ((rname, rbytes), (oname, obytes)) in rust.iter().zip(oracle.iter()) {
        assert_eq!(rname, oname, "case order diverged between rust and oracle");
        if rbytes != obytes {
            problems.push(format!("  {rname}: rust output differs from the oracle"));
        }
    }
    assert!(
        problems.is_empty(),
        "oracle golden problems:\n{}",
        problems.join("\n")
    );
}
