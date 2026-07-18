//! Vertex filter tests: known-good octahedral/quaternion/exponent/color
//! encodings and decode roundtrips within quantization tolerance.

use optimesh::vertexfilter::{
    decode_filter_color16, decode_filter_color8, decode_filter_exp, decode_filter_oct16,
    decode_filter_oct8, decode_filter_quat, encode_filter_color16, encode_filter_color8,
    encode_filter_exp, encode_filter_oct16, encode_filter_oct8, encode_filter_quat, ExpMode,
};

/// reinterprets each byte's bit pattern as i8 so the unsigned hex fixtures can
/// feed the signed decode filters.
fn as_i8(data: &[u8]) -> Vec<i8> {
    data.iter().map(|&b| b as i8).collect()
}

/// reinterprets each signed byte's bits back to u8 for comparison against the
/// unsigned expected arrays.
fn as_u8(data: &[i8]) -> Vec<u8> {
    data.iter().map(|&b| b as u8).collect()
}

/// decode_filter_oct8 reconstructs four octahedrally-encoded normals to the
/// known signed-byte output, and a three-vertex prefix covers the tail path.
#[test]
fn decode_filter_oct8_matches() {
    let data: [u8; 16] = [
        0, 1, 127, 0, 0, 187, 127, 1, 255, 1, 127, 0, 14, 130, 127, 1,
    ];
    let expected: [u8; 16] = [0, 1, 127, 0, 0, 159, 82, 1, 255, 1, 127, 0, 1, 130, 241, 1];

    // Full buffer, then a 3-vertex prefix to cover tail processing.
    let mut full = as_i8(&data);
    decode_filter_oct8(&mut full);
    assert_eq!(as_u8(&full), expected);

    let mut tail = as_i8(&data[..12]);
    decode_filter_oct8(&mut tail);
    assert_eq!(as_u8(&tail), expected[..12]);
}

/// decode_filter_oct16 reconstructs octahedral normals encoded at 12-bit
/// precision and stored as signed 16-bit values, matching the known output,
/// and a three-vertex prefix covers the tail path.
#[test]
fn decode_filter_oct12_matches() {
    let data: [u16; 16] = [
        0, 1, 2047, 0, 0, 1870, 2047, 1, 2017, 1, 2047, 0, 14, 1300, 2047, 1,
    ];
    let expected: [u16; 16] = [
        0, 16, 32767, 0, 0, 32621, 3088, 1, 32764, 16, 471, 0, 307, 28541, 16093, 1,
    ];

    let mut full: Vec<i16> = data.iter().map(|&v| v as i16).collect();
    decode_filter_oct16(&mut full);
    let full_u: Vec<u16> = full.iter().map(|&v| v as u16).collect();
    assert_eq!(full_u, expected);

    let mut tail: Vec<i16> = data[..12].iter().map(|&v| v as i16).collect();
    decode_filter_oct16(&mut tail);
    let tail_u: Vec<u16> = tail.iter().map(|&v| v as u16).collect();
    assert_eq!(tail_u, expected[..12]);
}

/// decode_filter_quat rebuilds four quaternion frames whose stored codes cover
/// all four dropped-component positions, matching the known output, and a
/// three-frame prefix covers the tail path.
#[test]
fn decode_filter_quat12_matches() {
    let data: [u16; 16] = [
        0, 1, 0, 0x7fc, 0, 1870, 0, 0x7fd, 2017, 1, 0, 0x7fe, 14, 1300, 0, 0x7ff,
    ];
    let expected: [u16; 16] = [
        32767, 0, 11, 0, 0, 25013, 0, 21166, 11, 0, 23504, 22830, 158, 14715, 0, 29277,
    ];

    let mut full: Vec<i16> = data.iter().map(|&v| v as i16).collect();
    decode_filter_quat(&mut full);
    let full_u: Vec<u16> = full.iter().map(|&v| v as u16).collect();
    assert_eq!(full_u, expected);

    let mut tail: Vec<i16> = data[..12].iter().map(|&v| v as i16).collect();
    decode_filter_quat(&mut tail);
    let tail_u: Vec<u16> = tail.iter().map(|&v| v as u16).collect();
    assert_eq!(tail_u, expected[..12]);
}

/// decode_filter_exp expands four mantissa-and-exponent words to the known
/// float bit patterns, over the full buffer and a three-word prefix.
#[test]
fn decode_filter_exp_matches() {
    let data: [u32; 4] = [0, 0xff000003, 0x02fffff7, 0xfe7fffff];
    let expected: [u32; 4] = [0, 0x3fc00000, 0xc2100000, 0x49fffffe];

    let mut full = data;
    decode_filter_exp(&mut full);
    assert_eq!(full, expected);

    let mut tail = [data[0], data[1], data[2]];
    decode_filter_exp(&mut tail);
    assert_eq!(tail, expected[..3]);
}

// The 0.707 values are intentional approximations, not the precise constant,
// so the approximation itself is the data under test.
#[allow(clippy::approx_constant)]
const OCT_INPUT: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.7071068, 0.0, 0.707168, 1.0, -0.7071068, 0.0,
    -0.707168, 1.0,
];

/// encode_filter_oct8 packs four unit normals into the known signed-byte
/// octahedral encoding, and decoding recovers each component to within 1e-2.
#[test]
fn encode_filter_oct8_matches() {
    let expected: [u8; 16] = [
        0x7f, 0, 0x7f, 0, 0, 0x81, 0x7f, 0, 0x3f, 0, 0x7f, 0x7f, 0x81, 0x40, 0x7f, 0x7f,
    ];

    let mut encoded = [0i8; 16];
    encode_filter_oct8(&mut encoded, 8, &OCT_INPUT);
    assert_eq!(as_u8(&encoded), expected);

    let mut decoded = encoded;
    decode_filter_oct8(&mut decoded);
    for (d, v) in decoded.iter().zip(OCT_INPUT) {
        assert!((*d as f32 / 127.0 - v).abs() < 1e-2);
    }
}

/// encode_filter_oct16 at 12-bit precision packs four unit normals to the
/// known 16-bit octahedral encoding, and decoding recovers each component to
/// within 1e-3.
#[test]
fn encode_filter_oct12_matches() {
    let expected: [u16; 16] = [
        0x7ff, 0, 0x7ff, 0, 0x0, 0xf801, 0x7ff, 0, 0x3ff, 0, 0x7ff, 0x7fff, 0xf801, 0x400, 0x7ff,
        0x7fff,
    ];

    let mut encoded = [0i16; 16];
    encode_filter_oct16(&mut encoded, 12, &OCT_INPUT);
    let encoded_u: Vec<u16> = encoded.iter().map(|&v| v as u16).collect();
    assert_eq!(encoded_u, expected);

    let mut decoded = encoded;
    decode_filter_oct16(&mut decoded);
    for (d, v) in decoded.iter().zip(OCT_INPUT) {
        assert!((*d as f32 / 32767.0 - v).abs() < 1e-3);
    }
}

/// encode_filter_quat at 12-bit precision packs four unit quaternions to the
/// known encoding, and decoding recovers each up to sign (the double cover),
/// so the magnitude of dot(original, decoded) is within 1e-4 of one.
#[test]
fn encode_filter_quat12_matches() {
    // As with OCT_INPUT, the 0.707 approximations are the data under test.
    #[allow(clippy::approx_constant)]
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.7071068, 0.0, 0.0, 0.707168, -0.7071068, 0.0,
        0.0, -0.707168,
    ];
    let expected: [u16; 16] = [
        0, 0, 0, 0x7fc, 0, 0, 0, 0x7fd, 0x7ff, 0, 0, 0x7ff, 0x7ff, 0, 0, 0x7ff,
    ];

    let mut encoded = [0i16; 16];
    encode_filter_quat(&mut encoded, 12, &data);
    let encoded_u: Vec<u16> = encoded.iter().map(|&v| v as u16).collect();
    assert_eq!(encoded_u, expected);

    let mut decoded = encoded;
    decode_filter_quat(&mut decoded);

    // The decoded quaternion must match up to sign (double cover).
    for i in 0..4 {
        let dp: f32 = (0..4)
            .map(|k| data[i * 4 + k] * decoded[i * 4 + k] as f32 / 32767.0)
            .sum();
        assert!((dp.abs() - 1.0).abs() < 1e-4);
    }
}

const EXP_INPUT: [f32; 4] = [1.0, -23.4, -0.1, 11.0];

const EXP_SEPARATE: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xefffcccd, 0xf6002c00];
const EXP_SHARED_VECTOR: [u32; 4] = [0xf7000200, 0xf7ffd133, 0xf6ffff9a, 0xf6002c00];
const EXP_SHARED_COMPONENT: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xf3fffccd, 0xf7001600];

/// encodes data through encode_filter_exp into a fresh buffer of matching
/// length, returning the packed words.
fn encode_exp(data: &[f32], stride: usize, bits: u32, mode: ExpMode) -> Vec<u32> {
    let mut encoded = vec![0u32; data.len()];
    encode_filter_exp(&mut encoded, stride, bits, data, mode);
    encoded
}

/// encode_filter_exp reproduces the known separate, shared-vector, and
/// shared-component streams for one input, and each decodes back to within
/// 1e-3.
#[test]
fn encode_filter_exp_matches() {
    let encoded1 = encode_exp(&EXP_INPUT, 8, 15, ExpMode::Separate);
    let encoded2 = encode_exp(&EXP_INPUT, 8, 15, ExpMode::SharedVector);
    let encoded3 = encode_exp(&EXP_INPUT, 8, 15, ExpMode::SharedComponent);

    assert_eq!(encoded1, EXP_SEPARATE);
    assert_eq!(encoded2, EXP_SHARED_VECTOR);
    assert_eq!(encoded3, EXP_SHARED_COMPONENT);

    for encoded in [encoded1, encoded2, encoded3] {
        let mut decoded = encoded;
        decode_filter_exp(&mut decoded);
        for (d, v) in decoded.iter().zip(EXP_INPUT) {
            assert!((f32::from_bits(*d) - v).abs() < 1e-3);
        }
    }
}

/// encode_filter_exp in separate mode drives signed zeros and the smallest
/// normal floats to a zero mantissa, so every value decodes back to exactly
/// 0.0.
#[test]
fn encode_filter_exp_zero() {
    let data: [f32; 4] = [0.0, -0.0, 1.1754944e-38, -1.1754944e-38];
    let expected: [u32; 4] = [0xf2000000, 0xf2000000, 0x8e000000, 0x8e000000];

    let encoded = encode_exp(&data, 4, 15, ExpMode::Separate);
    assert_eq!(encoded, expected);

    let mut decoded = encoded;
    decode_filter_exp(&mut decoded);
    for d in decoded {
        assert_eq!(f32::from_bits(d), 0.0);
    }
}

/// encode_filter_exp in the shared-vector and shared-component modes
/// reproduces the known streams and still decodes the exact zeros at both
/// ends back to 0.0, though the shared exponent is chosen from nonzero values.
#[test]
fn encode_filter_exp_zero_shared() {
    let data: [f32; 4] = [0.0, 0.1, -0.025, -0.0];
    let expected1: [u32; 4] = [0xef000000, 0xef003333, 0xedffcccd, 0xed000000];
    let expected2: [u32; 4] = [0xed000000, 0xef003333, 0xedffcccd, 0xef000000];

    let encoded1 = encode_exp(&data, 8, 15, ExpMode::SharedVector);
    let encoded2 = encode_exp(&data, 8, 15, ExpMode::SharedComponent);

    assert_eq!(encoded1, expected1);
    assert_eq!(encoded2, expected2);

    for encoded in [encoded1, encoded2] {
        let mut decoded = encoded;
        decode_filter_exp(&mut decoded);
        for (d, v) in decoded.iter().zip(data) {
            assert!((f32::from_bits(*d) - v).abs() < 1e-5);
        }
        // Zeroes must be preserved exactly.
        assert_eq!(f32::from_bits(decoded[0]), 0.0);
        assert_eq!(f32::from_bits(decoded[3]), 0.0);
    }
}

// Encoding in place over the source floats cannot be expressed with exclusive
// borrows; the property that matters, output identical to the out-of-place
// calls, is covered by comparing against the same expected streams.
/// each exponent mode re-encodes EXP_INPUT to its canonical stream, standing
/// in for an in-place encode with aliased source and destination.
#[test]
fn encode_filter_exp_alias() {
    assert_eq!(
        encode_exp(&EXP_INPUT, 8, 15, ExpMode::Separate),
        EXP_SEPARATE
    );
    assert_eq!(
        encode_exp(&EXP_INPUT, 8, 15, ExpMode::SharedVector),
        EXP_SHARED_VECTOR
    );
    assert_eq!(
        encode_exp(&EXP_INPUT, 8, 15, ExpMode::SharedComponent),
        EXP_SHARED_COMPONENT
    );
}

/// encode_filter_exp in clamped mode forces every component exponent
/// non-negative, changing the small third value's encoding, and each still
/// decodes back to within 1e-3.
#[test]
fn encode_filter_exp_clamp() {
    // The third value's exponent is clamped to non-negative.
    let expected: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xf2fff99a, 0xf6002c00];

    let encoded = encode_exp(&EXP_INPUT, 8, 15, ExpMode::Clamped);
    assert_eq!(encoded, expected);

    let mut decoded = encoded;
    decode_filter_exp(&mut decoded);
    for (d, v) in decoded.iter().zip(EXP_INPUT) {
        assert!((f32::from_bits(*d) - v).abs() < 1e-3);
    }
}

const COLOR_INPUT: [f32; 16] = [
    1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.25, 0.4, 0.4, 0.4, 0.75,
];

/// encode_filter_color8 packs four colors to the known YCoCg byte encoding,
/// decoding recovers each channel to within 1e-2, and a gray input stays
/// exactly gray (equal r, g, b).
#[test]
fn encode_filter_color8_matches() {
    let expected: [u8; 16] = [
        0x40, 0x7f, 0xc1, 0xff, 0x7f, 0x00, 0x7f, 0xc0, 0x40, 0x81, 0xc0, 0xa0, 0x66, 0x00, 0x00,
        0xdf,
    ];

    let mut encoded = [0u8; 16];
    encode_filter_color8(&mut encoded, 8, &COLOR_INPUT);
    assert_eq!(encoded, expected);

    let mut decoded = encoded;
    decode_filter_color8(&mut decoded);
    for (d, v) in decoded.iter().zip(COLOR_INPUT) {
        assert!((*d as f32 / 255.0 - v).abs() < 1e-2);
    }

    // Grayscale must be preserved.
    assert!(decoded[12] == decoded[13] && decoded[12] == decoded[14]);
}

/// encode_filter_color16 at 12-bit precision packs four colors to the known
/// YCoCg encoding, decoding recovers each channel to within 1e-3, and a gray
/// input stays exactly gray.
#[test]
fn encode_filter_color12_matches() {
    let expected: [u16; 16] = [
        0x0400, 0x07ff, 0xfc01, 0x0fff, 0x07ff, 0x0000, 0x07ff, 0x0c00, 0x0400, 0xf801, 0xfc00,
        0x0a00, 0x0666, 0x0000, 0x0000, 0x0dff,
    ];

    let mut encoded = [0u16; 16];
    encode_filter_color16(&mut encoded, 12, &COLOR_INPUT);
    assert_eq!(encoded, expected);

    let mut decoded = encoded;
    decode_filter_color16(&mut decoded);
    for (d, v) in decoded.iter().zip(COLOR_INPUT) {
        assert!((*d as f32 / 65535.0 - v).abs() < 1e-3);
    }

    assert!(decoded[12] == decoded[13] && decoded[12] == decoded[14]);
}
