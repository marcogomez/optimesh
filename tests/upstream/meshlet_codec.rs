//! Meshlet codec tests: encoded size bounds, decode safety over truncated
//! input, agreement between the typed and raw decoders, and known-good
//! streams.

use optimesh::meshletcodec::{
    decode_meshlet, decode_meshlet_raw, encode_meshlet, encode_meshlet_bound, MeshletTriangle,
    MeshletVertex,
};

/// Five local triangles exercising edge reuse and restarts, ending on a
/// repeated-corner degenerate triangle.
const SAFETY_TRIANGLES: [u8; 15] = [0, 1, 2, 2, 1, 3, 3, 5, 4, 2, 0, 6, 6, 6, 6];
/// Seven vertex indices mixing small and large deltas, including a decrease.
const SAFETY_VERTICES: [u32; 7] = [5, 12, 140, 0, 12389, 123456789, 7];

/// Encodes the safety fixture and returns the stream trimmed to its exact length.
fn encoded_safety_meshlet() -> Vec<u8> {
    let mut enc = vec![0u8; 256];
    let size = encode_meshlet(&mut enc, &SAFETY_VERTICES, 7, &SAFETY_TRIANGLES, 5);
    assert!(size > 0);
    enc.truncate(size);
    enc
}

/// The encoded stream fits within [`encode_meshlet_bound`], and a buffer one
/// byte too small is rejected.
#[test]
fn encode_meshlet_bound_holds() {
    let bound = encode_meshlet_bound(7, 5);
    let enc = encoded_safety_meshlet();
    assert!(enc.len() <= bound);

    // One byte short of the required size must fail.
    let mut short = vec![0u8; enc.len() - 1];
    assert_eq!(
        encode_meshlet(&mut short, &SAFETY_VERTICES, 7, &SAFETY_TRIANGLES, 5),
        0
    );
}

/// Decodes with the given vertex/triangle types and checks the values (vertex
/// list exact, triangles up to rotation).
fn validate_decode<
    V: MeshletVertex + Into<u32> + PartialEq + Copy + Default,
    T: MeshletTriangle + Default + Copy + Into<u32>,
>(
    data: &[u8],
    vertex_slots: usize,
    triangle_slots: usize,
    bytes_per_tri: bool,
) {
    let mut rv = vec![V::default(); vertex_slots];
    let mut rt = vec![T::default(); triangle_slots];

    decode_meshlet(&mut rv, &mut rt, SAFETY_VERTICES.len(), 5, data).expect("stream decodes");

    for (j, &v) in SAFETY_VERTICES.iter().enumerate() {
        let got: u32 = rv[j].into();
        // Narrow vertex types keep the low bits.
        let mask = if std::mem::size_of::<V>() == 2 {
            0xffff
        } else {
            u32::MAX
        };
        assert_eq!(got, v & mask, "vertex {j}");
    }

    for j in 0..5 {
        let (a, b, c) = (
            SAFETY_TRIANGLES[j * 3] as u32,
            SAFETY_TRIANGLES[j * 3 + 1] as u32,
            SAFETY_TRIANGLES[j * 3 + 2] as u32,
        );
        let tri: u32 = if bytes_per_tri {
            let t0: u32 = rt[j * 3].into();
            let t1: u32 = rt[j * 3 + 1].into();
            let t2: u32 = rt[j * 3 + 2].into();
            t0 | (t1 << 8) | (t2 << 16)
        } else {
            rt[j].into()
        };
        let abc = a | (b << 8) | (c << 16);
        let bca = b | (c << 8) | (a << 16);
        let cba = c | (a << 8) | (b << 16);
        assert!(tri == abc || tri == bca || tri == cba, "triangle {j}");
    }
}

/// Every vertex and triangle width decodes the fixture, any prefix or suffix
/// truncation is rejected, and the typed and raw decoders agree.
#[test]
fn decode_meshlet_safety() {
    let enc = encoded_safety_meshlet();

    validate_decode::<u32, u32>(&enc, 7, 5, false);
    validate_decode::<u32, u8>(&enc, 7, 5 * 3 + 1, true);
    validate_decode::<u16, u32>(&enc, 7 + 1, 5, false);
    validate_decode::<u16, u8>(&enc, 7 + 1, 5 * 3 + 1, true);

    // Any prefix or suffix truncation must be rejected, for both index widths.
    let mut rv = [0u32; 7];
    let mut rt = [0u32; 5];
    let mut rvs = [0u16; 7 + 1];
    let mut rts = [0u8; 5 * 3 + 1];
    let mut rvr = [0u32; 8];
    let mut rtr = [0u32; 8];

    for i in 1..enc.len() {
        assert!(decode_meshlet(&mut rv, &mut rt, 7, 5, &enc[..i]).is_err());
        assert!(decode_meshlet(&mut rv, &mut rt, 7, 5, &enc[i..]).is_err());
        assert!(decode_meshlet(&mut rvs, &mut rts, 7, 5, &enc[..i]).is_err());
        assert!(decode_meshlet(&mut rvs, &mut rts, 7, 5, &enc[i..]).is_err());
        assert!(decode_meshlet_raw(&mut rvr, &mut rtr, 7, 5, &enc[..i]).is_err());
        assert!(decode_meshlet_raw(&mut rvr, &mut rtr, 7, 5, &enc[i..]).is_err());
    }

    // The typed and raw decoders agree on valid input.
    decode_meshlet(&mut rv, &mut rt, 7, 5, &enc).expect("typed decode");
    decode_meshlet_raw(&mut rvr, &mut rtr, 7, 5, &enc).expect("raw decode");
    assert_eq!(rv, rvr[..7]);
    assert_eq!(rt, rtr[..5]);
}

/// A hand-encoded 46-byte stream decodes to its known vertices and triangles.
#[test]
fn decode_meshlet_basic() {
    let triangles: [u8; 15] = [0, 1, 2, 2, 1, 3, 4, 3, 5, 2, 0, 6, 6, 6, 6];
    let vertices: [u32; 7] = [5, 12, 140, 0, 12389, 123456789, 7];

    let encoded: [u8; 46] = [
        0x0a, 0x0c, 0xfe, 0x19, 0x01, 0xc8, 0x60, 0x00, 0x00, 0x5e, 0x39, 0xb7, 0x0e, 0x1d, 0x9a,
        0xb7, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x05, 0x02, 0x00, 0x06, 0x06, 0x06, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x87, 0xff, 0x2c, 0xff,
        0x0f,
    ];

    let mut rv = [0u32; 7];
    let mut rt = [0u8; 5 * 3 + 1];
    decode_meshlet(&mut rv, &mut rt, 7, 5, &encoded).expect("stream decodes");

    assert_eq!(rv, vertices);
    assert_eq!(rt[..15], triangles);
}

/// A larger hand-encoded stream (32 vertices, 44 triangles) decodes exactly.
#[test]
fn decode_meshlet_typical() {
    let triangles: [u8; 44 * 3] = [
        0, 1, 2, 0, 2, 3, 3, 2, 4, 3, 4, 5, 0, 3, 6, 6, 3, 5, 0, 6, 7, 7, 6, 8, 8, 6, 5, 7, 8, 9,
        8, 5, 10, 10, 5, 4, 10, 4, 11, 11, 4, 12, 11, 12, 13, 10, 11, 14, 10, 14, 8, 14, 11, 15,
        15, 11, 13, 15, 13, 16, 15, 16, 14, 16, 13, 17, 14, 16, 18, 14, 18, 8, 18, 16, 19, 19, 16,
        20, 20, 16, 17, 20, 17, 21, 20, 21, 22, 20, 22, 19, 22, 21, 23, 19, 22, 24, 19, 24, 25, 19,
        25, 18, 18, 25, 26, 18, 26, 8, 8, 26, 9, 22, 23, 27, 22, 27, 24, 27, 23, 28, 27, 28, 29,
        27, 29, 24, 29, 28, 30, 24, 29, 31,
    ];
    let vertices: [u32; 32] = [
        10, 11, 9, 12, 8, 13, 14, 15, 16, 17, 18, 19, 0, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 35, 36, 37, 38,
    ];

    let encoded: [u8; 53] = [
        0x14, 0x05, 0x04, 0x09, 0x08, 0x27, 0x26, 0x05, 0x05, 0x04, 0x08, 0x0d, 0x0e, 0x08, 0x11,
        0x13, 0x12, 0x08, 0x09, 0x16, 0x17, 0x18, 0x18, 0x0d, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00,
        0x00, 0x0c, 0x02, 0x38, 0x24, 0x43, 0x34, 0x20, 0x80, 0x61, 0x03, 0x61, 0x16, 0x26, 0x03,
        0x10, 0x66, 0x10, 0x12, 0xe3, 0x61, 0x10, 0x66,
    ];

    let mut rv = [0u32; 32];
    let mut rt = [0u8; 44 * 3];
    decode_meshlet(&mut rv, &mut rt, 32, 44, &encoded).expect("stream decodes");

    assert_eq!(rv, vertices);
    assert_eq!(rt[..], triangles[..]);
}
