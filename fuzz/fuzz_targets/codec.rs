//! Fuzzes the index/vertex/meshlet codecs, requiring every decode verdict,
//! decoded buffer, and encoded stream to match the vendored C reference
//! exactly.
#![no_main]
#![allow(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use optimesh::indexcodec::{decode_index_buffer, decode_index_sequence};
use optimesh::meshletcodec::{
    decode_meshlet, decode_meshlet_raw, encode_meshlet, encode_meshlet_bound,
};
use optimesh::vertexcodec::{
    decode_vertex_buffer, encode_vertex_buffer_bound, encode_vertex_buffer_level,
    set_encode_vertex_version,
};

extern "C" {
    fn meshopt_decodeIndexBuffer(
        destination: *mut u8,
        index_count: usize,
        index_size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32;
    fn meshopt_decodeIndexSequence(
        destination: *mut u8,
        index_count: usize,
        index_size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32;
    fn meshopt_decodeVertexBuffer(
        destination: *mut u8,
        vertex_count: usize,
        vertex_size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32;
    fn meshopt_encodeVertexBufferLevel(
        buffer: *mut u8,
        buffer_size: usize,
        vertices: *const u8,
        vertex_count: usize,
        vertex_size: usize,
        level: i32,
        version: i32,
    ) -> usize;
    fn meshopt_encodeVertexVersion(version: i32);
    fn meshopt_encodeMeshlet(
        buffer: *mut u8,
        buffer_size: usize,
        vertices: *const u32,
        vertex_count: usize,
        triangles: *const u8,
        triangle_count: usize,
    ) -> usize;
    fn meshopt_decodeMeshlet(
        vertices: *mut core::ffi::c_void,
        vertex_count: usize,
        vertex_size: usize,
        triangles: *mut core::ffi::c_void,
        triangle_count: usize,
        triangle_size: usize,
        buffer: *const u8,
        buffer_size: usize,
    ) -> i32;
}

/// Both decoders must reach the same verdict on arbitrary input, and identical
/// output bytes when they accept. Count 66: divisible by 3 for index decoding,
/// above 64 to cover large vertex blocks.
fn fuzz_index_decoder(data: &[u8], index_size: usize, sequence: bool) {
    const COUNT: usize = 66;

    let (got, got32, got16);
    if index_size == 4 {
        let mut out = vec![0u32; COUNT];
        got = if sequence {
            decode_index_sequence(&mut out, data)
        } else {
            decode_index_buffer(&mut out, data)
        };
        got32 = out;
        got16 = Vec::new();
    } else {
        let mut out = vec![0u16; COUNT];
        got = if sequence {
            decode_index_sequence(&mut out, data)
        } else {
            decode_index_buffer(&mut out, data)
        };
        got16 = out;
        got32 = Vec::new();
    }

    let mut want = vec![0u8; COUNT * index_size];
    let rc = unsafe {
        if sequence {
            meshopt_decodeIndexSequence(
                want.as_mut_ptr(),
                COUNT,
                index_size,
                data.as_ptr(),
                data.len(),
            )
        } else {
            meshopt_decodeIndexBuffer(
                want.as_mut_ptr(),
                COUNT,
                index_size,
                data.as_ptr(),
                data.len(),
            )
        }
    };

    assert_eq!(
        got.is_ok(),
        rc == 0,
        "index decode verdict (size {index_size}, sequence {sequence})"
    );
    if got.is_ok() {
        let got_bytes: Vec<u8> = if index_size == 4 {
            got32.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            got16.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        assert_eq!(
            got_bytes, want,
            "index decode output (size {index_size}, sequence {sequence})"
        );
    }
}

/// The Rust and C vertex decoders must agree on the verdict and, when they
/// accept, produce identical bytes.
fn fuzz_vertex_decoder(data: &[u8], stride: usize) {
    const COUNT: usize = 66;

    let mut got = vec![0u8; COUNT * stride];
    let ok = decode_vertex_buffer(&mut got, COUNT, stride, data).is_ok();

    let mut want = vec![0u8; COUNT * stride];
    let rc = unsafe {
        meshopt_decodeVertexBuffer(want.as_mut_ptr(), COUNT, stride, data.as_ptr(), data.len())
    };

    assert_eq!(ok, rc == 0, "vertex decode verdict (stride {stride})");
    if ok {
        assert_eq!(got, want, "vertex decode output (stride {stride})");
    }
}

/// Encoding must be deterministic, roundtrip exactly, and match the reference
/// encoder byte for byte.
fn fuzz_vertex_roundtrip(data: &[u8], stride: usize, level: i32) {
    let count = data.len() / stride;
    let data = &data[..count * stride];

    let bound = encode_vertex_buffer_bound(count, stride);
    let mut encoded = vec![0u8; bound];
    let size = encode_vertex_buffer_level(&mut encoded, data, count, stride, level, -1);
    assert!(size > 0 && size <= bound, "encoded size within bound");

    // Encoding into a buffer of exactly the required size must reproduce the
    // same stream (the encoder is deterministic and respects the boundary).
    let mut exact = vec![0u8; size];
    let size2 = encode_vertex_buffer_level(&mut exact, data, count, stride, level, -1);
    assert_eq!(size2, size, "boundary encode size");
    assert_eq!(exact, encoded[..size], "boundary encode determinism");

    let mut decoded = vec![0u8; count * stride];
    decode_vertex_buffer(&mut decoded, count, stride, &exact).expect("own stream decodes");
    assert_eq!(decoded, data, "roundtrip");

    let mut want = vec![0u8; bound];
    let want_size = unsafe {
        meshopt_encodeVertexBufferLevel(
            want.as_mut_ptr(),
            bound,
            data.as_ptr(),
            count,
            stride,
            level,
            -1,
        )
    };
    assert_eq!(
        exact,
        want[..want_size],
        "encoded stream matches reference (stride {stride}, level {level})"
    );
}

/// The meshlet decoder must be safe on untrusted data and agree with the
/// reference on the verdict and, on success, the decoded values.
fn fuzz_meshlet_decode(vertex_count: usize, triangle_count: usize, data: &[u8]) {
    let mut rv = vec![0u32; vertex_count];
    let mut rt = vec![0u32; triangle_count];
    let got_raw = decode_meshlet_raw(&mut rv, &mut rt, vertex_count, triangle_count, data);

    let mut rv16 = vec![0u16; vertex_count];
    let mut rt3 = vec![0u8; triangle_count * 3];
    let got = decode_meshlet(&mut rv16, &mut rt3, vertex_count, triangle_count, data);
    assert_eq!(
        got.is_ok(),
        got_raw.is_ok(),
        "meshlet raw and typed verdicts agree"
    );

    let mut want_v = vec![0u32; vertex_count];
    let mut want_t = vec![0u8; triangle_count * 3];
    let rc = unsafe {
        meshopt_decodeMeshlet(
            want_v.as_mut_ptr().cast(),
            vertex_count,
            4,
            want_t.as_mut_ptr().cast(),
            triangle_count,
            3,
            data.as_ptr(),
            data.len(),
        )
    };

    assert_eq!(got.is_ok(), rc == 0, "meshlet decode verdict");
    if rc == 0 {
        assert_eq!(rt3, want_t, "meshlet triangle output");
        let rv_low: Vec<u16> = want_v.iter().map(|&v| v as u16).collect();
        assert_eq!(rv16, rv_low, "meshlet vertex output");
    }
}

/// Index data must roundtrip through the meshlet codec modulo triangle
/// rotation, and vertex references exactly; streams must match the reference.
fn fuzz_meshlet_roundtrip(data: &[u8]) {
    let triangle_count = (data.len() / 3).min(256);
    let triangles = &data[..triangle_count * 3];

    let mut buf = vec![0u8; 4096];
    let enc = encode_meshlet(&mut buf, &[], 0, triangles, triangle_count);
    assert!(
        enc > 0 && enc <= encode_meshlet_bound(0, triangle_count),
        "triangle encode within bound"
    );

    let mut want_buf = vec![0u8; 4096];
    let want_enc = unsafe {
        meshopt_encodeMeshlet(
            want_buf.as_mut_ptr(),
            4096,
            std::ptr::null(),
            0,
            triangles.as_ptr(),
            triangle_count,
        )
    };
    assert_eq!(
        buf[..enc],
        want_buf[..want_enc],
        "meshlet triangle stream matches reference"
    );

    let mut rt = vec![0u32; triangle_count];
    decode_meshlet(
        &mut [] as &mut [u32],
        &mut rt,
        0,
        triangle_count,
        &buf[..enc],
    )
    .expect("own stream decodes");

    for (i, &tri) in rt.iter().enumerate() {
        let (a, b, c) = (
            triangles[i * 3] as u32,
            triangles[i * 3 + 1] as u32,
            triangles[i * 3 + 2] as u32,
        );
        let abc = a | (b << 8) | (c << 16);
        let bca = b | (c << 8) | (a << 16);
        let cba = c | (a << 8) | (b << 16);
        assert!(
            tri == abc || tri == bca || tri == cba,
            "triangle {i} is a rotation"
        );
    }

    let vertex_count = (data.len() / 4).min(256);
    let vertices: Vec<u32> = data
        .chunks_exact(4)
        .take(vertex_count)
        .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let tri = [0u8, 1, 2];

    let enc = encode_meshlet(&mut buf, &vertices, vertex_count, &tri, 1);
    assert!(
        enc > 0 && enc <= encode_meshlet_bound(vertex_count, 1),
        "vertex encode within bound"
    );

    let mut rv = vec![0u32; vertex_count];
    let mut rt1 = [0u32; 1];
    decode_meshlet(&mut rv, &mut rt1, vertex_count, 1, &buf[..enc]).expect("own stream decodes");
    assert_eq!(rv, vertices, "vertex references roundtrip");
}

fuzz_target!(|data: &[u8]| {
    fuzz_index_decoder(data, 2, false);
    fuzz_index_decoder(data, 4, false);
    fuzz_index_decoder(data, 2, true);
    fuzz_index_decoder(data, 4, true);

    fuzz_vertex_decoder(data, 4);
    fuzz_vertex_decoder(data, 16);
    fuzz_vertex_decoder(data, 24);
    fuzz_vertex_decoder(data, 32);

    // One version/level combination per input, biased towards version 1.
    let data0 = data.first().copied().unwrap_or(0);
    let level = (data0 % 5) as i32;
    let version = if level < 4 { 1 } else { 0 };
    set_encode_vertex_version(version);
    unsafe { meshopt_encodeVertexVersion(version) };

    fuzz_vertex_roundtrip(data, 4, level);
    fuzz_vertex_roundtrip(data, 16, level);
    fuzz_vertex_roundtrip(data, 24, level);
    fuzz_vertex_roundtrip(data, 32, level);

    if data.len() > 2 {
        fuzz_meshlet_decode(data[0] as usize + 1, data[1] as usize + 1, &data[2..]);
    }

    fuzz_meshlet_roundtrip(data);
});
