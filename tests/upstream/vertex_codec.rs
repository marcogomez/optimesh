//! Vertex codec tests: known-good streams for both format versions (including
//! a custom-encoder stream exercising every v1 feature), bit-group and delta
//! edge cases, memory safety, and version sniffing.

use crate::fixtures::*;
use optimesh::vertexcodec::set_encode_vertex_version;
use optimesh::vertexcodec::{
    decode_vertex_buffer, decode_vertex_version, encode_vertex_buffer, encode_vertex_buffer_bound,
    encode_vertex_buffer_level,
};

/// Encodes `count` vertices of `size` bytes each and returns the stream trimmed
/// to its written length.
fn encoded_vertex_buffer(data: &[u8], count: usize, size: usize) -> Vec<u8> {
    let mut buffer = vec![0u8; encode_vertex_buffer_bound(count, size)];
    let written = encode_vertex_buffer(&mut buffer, data, count, size);
    buffer.truncate(written);
    buffer
}

/// A known-good v0 stream decodes to the reference vertex buffer.
#[test]
fn decode_vertex_v0() {
    let expected = vertex_bytes(&VERTEX_BUFFER);

    let mut decoded = vec![0u8; expected.len()];
    decode_vertex_buffer(
        &mut decoded,
        VERTEX_BUFFER.len(),
        VERTEX_SIZE,
        &VERTEX_DATA_V0,
    )
    .expect("v0 stream decodes");
    assert_eq!(decoded, expected);
}

/// A hand-built v0 stream decodes to the expected bytes.
#[test]
fn decode_vertex_v0_more() {
    let expected: [u8; 64] = [
        0, 0, 0, 0, 0, 1, 2, 8, 0, 2, 4, 16, 0, 3, 6, 24, 0, 4, 8, 32, 0, 5, 10, 40, 0, 6, 12, 48,
        0, 7, 14, 56, 0, 8, 16, 64, 0, 9, 18, 72, 0, 10, 20, 80, 0, 11, 22, 88, 0, 12, 24, 96, 0,
        13, 26, 104, 0, 14, 28, 112, 0, 15, 30, 120,
    ];

    let input: [u8; 65] = [
        0xa0, 0x00, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44,
        0x44, 0x03, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut decoded = [0u8; 64];
    decode_vertex_buffer(&mut decoded, 16, 4, &input).expect("stream decodes");
    assert_eq!(decoded, expected);
}

/// A hand-built v0 stream using encoding mode 2 decodes to the expected bytes.
#[test]
fn decode_vertex_v0_mode2() {
    let expected: [u8; 64] = [
        0, 0, 0, 0, 4, 5, 6, 7, 8, 10, 12, 14, 12, 15, 18, 21, 16, 20, 24, 28, 20, 25, 30, 35, 24,
        30, 36, 42, 28, 35, 42, 49, 32, 40, 48, 56, 36, 45, 54, 63, 40, 50, 60, 70, 44, 55, 66, 77,
        48, 60, 72, 84, 52, 65, 78, 91, 56, 70, 84, 98, 60, 75, 90, 105,
    ];

    let input: [u8; 69] = [
        0xa0, 0x02, 0x08, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x02, 0x0a, 0xaa, 0xaa, 0xaa,
        0xaa, 0xaa, 0xaa, 0xaa, 0x02, 0x0c, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x02, 0x0e,
        0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut decoded = [0u8; 64];
    decode_vertex_buffer(&mut decoded, 16, 4, &input).expect("stream decodes");
    assert_eq!(decoded, expected);
}

/// A known-good v1 stream decodes to the reference vertex buffer.
#[test]
fn decode_vertex_v1() {
    let expected = vertex_bytes(&VERTEX_BUFFER);

    let mut decoded = vec![0u8; expected.len()];
    decode_vertex_buffer(
        &mut decoded,
        VERTEX_BUFFER.len(),
        VERTEX_SIZE,
        &VERTEX_DATA_V1,
    )
    .expect("v1 stream decodes");
    assert_eq!(decoded, expected);
}

/// A custom-encoded v1 stream that exercises every v1 feature decodes to the
/// reference vertex buffer.
#[test]
fn decode_vertex_v1_custom() {
    let expected = vertex_bytes(&VERTEX_BUFFER);

    let mut decoded = vec![0u8; expected.len()];
    decode_vertex_buffer(
        &mut decoded,
        VERTEX_BUFFER.len(),
        VERTEX_SIZE,
        &VERTEX_DATA_V1_CUSTOM,
    )
    .expect("custom v1 stream decodes");
    assert_eq!(decoded, expected);
}

/// A v1 stream with cross-byte deltas decodes to the expected 16-bit words.
#[test]
fn decode_vertex_v1_deltas() {
    let expected: [u16; 64] = [
        248, 248, 240, 240, 249, 250, 243, 244, 250, 252, 246, 248, 251, 254, 249, 252, 252, 256,
        252, 256, 253, 258, 255, 260, 254, 260, 258, 264, 255, 262, 261, 268, 256, 264, 264, 272,
        257, 262, 267, 268, 258, 260, 270, 264, 259, 258, 273, 260, 260, 256, 276, 256, 261, 254,
        279, 252, 262, 252, 282, 248, 263, 250, 285, 244,
    ];

    let input: [u8; 59] = [
        0xa1, 0x99, 0x99, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x43, 0x33,
        0x33, 0x33, 0x02, 0x06, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x02, 0x08, 0x88, 0x88,
        0x88, 0x87, 0x77, 0x77, 0x77, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xf8, 0x00, 0xf8, 0x00, 0xf0, 0x00, 0xf0, 0x00, 0x01, 0x01,
    ];

    let mut decoded = [0u8; 128];
    decode_vertex_buffer(&mut decoded, 16, 8, &input).expect("stream decodes");
    let words: Vec<u16> = decoded
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(words, expected);
}

/// Feeds every possible destination length to the encoder: any buffer smaller
/// than the exact encoded size writes nothing and returns 0, and only the
/// exactly sized buffer succeeds.
fn encode_vertex_memory_safe() {
    let data = vertex_bytes(&VERTEX_BUFFER);
    let buffer = encoded_vertex_buffer(&data, VERTEX_BUFFER.len(), VERTEX_SIZE);

    for i in 0..=buffer.len() {
        let mut short = vec![0u8; i];
        let result = encode_vertex_buffer(&mut short, &data, VERTEX_BUFFER.len(), VERTEX_SIZE);
        if i == buffer.len() {
            assert_eq!(result, buffer.len());
        } else {
            assert_eq!(result, 0);
        }
    }
}

/// Feeds every truncated prefix of a valid stream to the decoder: only the
/// complete stream decodes, and every shorter prefix fails.
fn decode_vertex_memory_safe() {
    let data = vertex_bytes(&VERTEX_BUFFER);
    let buffer = encoded_vertex_buffer(&data, VERTEX_BUFFER.len(), VERTEX_SIZE);

    let mut decoded = vec![0u8; data.len()];
    for i in 0..=buffer.len() {
        let short = buffer[..i].to_vec();
        let result = decode_vertex_buffer(&mut decoded, VERTEX_BUFFER.len(), VERTEX_SIZE, &short);
        assert_eq!(result.is_ok(), i == buffer.len());
    }
}

/// A valid stream with one trailing byte appended must be rejected.
fn decode_vertex_reject_extra_bytes() {
    let data = vertex_bytes(&VERTEX_BUFFER);
    let mut buffer = encoded_vertex_buffer(&data, VERTEX_BUFFER.len(), VERTEX_SIZE);
    buffer.push(0);

    let mut decoded = vec![0u8; data.len()];
    assert!(decode_vertex_buffer(&mut decoded, VERTEX_BUFFER.len(), VERTEX_SIZE, &buffer).is_err());
}

/// A stream whose header byte is cleared, leaving an invalid version tag, must
/// be rejected.
fn decode_vertex_reject_malformed_headers() {
    let data = vertex_bytes(&VERTEX_BUFFER);
    let mut buffer = encoded_vertex_buffer(&data, VERTEX_BUFFER.len(), VERTEX_SIZE);
    buffer[0] = 0;

    let mut decoded = vec![0u8; data.len()];
    assert!(decode_vertex_buffer(&mut decoded, VERTEX_BUFFER.len(), VERTEX_SIZE, &buffer).is_err());
}

/// Round-trips a block that uses the 0/2/4/8-bit group widths in one stream.
fn decode_vertex_bit_groups() {
    let mut data = [0u8; 16 * 4];
    for i in 0..16 {
        data[i * 4] = 0;
        data[i * 4 + 1] = i as u8;
        data[i * 4 + 2] = (i * 2) as u8;
        data[i * 4 + 3] = (i * 8) as u8;
    }

    let buffer = encoded_vertex_buffer(&data, 16, 4);
    let mut decoded = [0u8; 16 * 4];
    decode_vertex_buffer(&mut decoded, 16, 4, &buffer).expect("stream decodes");
    assert_eq!(decoded, data);
}

/// Round-trips a block that mixes the 0/2/4/8-bit group widths with sentinel
/// groups in one stream.
fn decode_vertex_bit_group_sentinels() {
    let mut data = [0u8; 16 * 4];
    for i in 0..16 {
        if i == 7 || i == 13 {
            data[i * 4..i * 4 + 4].fill(42);
        } else {
            data[i * 4] = 0;
            data[i * 4 + 1] = i as u8;
            data[i * 4 + 2] = (i * 2) as u8;
            data[i * 4 + 3] = (i * 8) as u8;
        }
    }

    let buffer = encoded_vertex_buffer(&data, 16, 4);
    let mut decoded = [0u8; 16 * 4];
    decode_vertex_buffer(&mut decoded, 16, 4, &buffer).expect("stream decodes");
    assert_eq!(decoded, data);
}

/// Several 2-bit sentinels including lane 12; lane 3 is clear so bit 30 does
/// not alias bit 0 during sentinel counting.
fn decode_vertex_bit_group_sentinel_count() {
    let expected: [u8; 13 * 4] = [
        0xff, 0, 0, 0, 0xfe, 0, 0, 0, 0xfd, 0, 0, 0, 0xfd, 0, 0, 0, 0xfd, 0, 0, 0, 0xfc, 0, 0, 0,
        0xfb, 0, 0, 0, 0xfb, 0, 0, 0, 0xfa, 0, 0, 0, 0xfa, 0, 0, 0, 0xf9, 0, 0, 0, 0xf9, 0, 0, 0,
        0xf8, 0, 0, 0,
    ];

    let input: [u8; 40] = [
        0xa1, 0xa9, 0x01, 0xfc, 0x3c, 0xcc, 0xcc, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut decoded = [0u8; 13 * 4];
    decode_vertex_buffer(&mut decoded, 13, 4, &input).expect("stream decodes");
    assert_eq!(decoded, expected);
}

/// Round-trips 16-bit values that cross a byte boundary, forcing wider deltas.
fn decode_vertex_deltas() {
    let mut data = [0u16; 16 * 4];
    for i in 0..16 {
        data[i * 4] = (0xf8 + i) as u16;
        data[i * 4 + 1] = (0xf8 + if i < 8 { i } else { 16 - i } * 2) as u16;
        data[i * 4 + 2] = (0xf0 + i * 3) as u16;
        data[i * 4 + 3] = (0xf0 + if i < 8 { i } else { 16 - i } * 4) as u16;
    }
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut buffer = vec![0u8; encode_vertex_buffer_bound(16, 8)];
    let written = encode_vertex_buffer_level(&mut buffer, &bytes, 16, 8, 2, -1);
    buffer.truncate(written);

    let mut decoded = vec![0u8; bytes.len()];
    decode_vertex_buffer(&mut decoded, 16, 8, &buffer).expect("stream decodes");
    assert_eq!(decoded, bytes);
}

/// Round-trips 32-bit values whose set bits sit at varying offsets, forcing
/// the xor encoding path.
fn decode_vertex_bit_xor() {
    let mut data = [0u32; 16 * 4];
    for i in 0..16u32 {
        data[i as usize * 4] = i;
        data[i as usize * 4 + 1] = i << 2;
        data[i as usize * 4 + 2] = i << 15;
        data[i as usize * 4 + 3] = i << 28;
    }
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut buffer = vec![0u8; encode_vertex_buffer_bound(16, 16)];
    let written = encode_vertex_buffer_level(&mut buffer, &bytes, 16, 16, 3, -1);
    buffer.truncate(written);

    let mut decoded = vec![0u8; bytes.len()];
    decode_vertex_buffer(&mut decoded, 16, 16, &buffer).expect("stream decodes");
    assert_eq!(decoded, bytes);
}

/// Round-trips 128 vertices, spanning several of the 16-vertex byte groups
/// within a single block.
fn decode_vertex_large() {
    let mut data = [0u8; 128 * 4];
    for i in 0..128 {
        data[i * 4] = 0;
        data[i * 4 + 1] = i as u8;
        data[i * 4 + 2] = (i * 2) as u8;
        data[i * 4 + 3] = (i * 8) as u8;
    }

    let buffer = encoded_vertex_buffer(&data, 128, 4);
    let mut decoded = [0u8; 128 * 4];
    decode_vertex_buffer(&mut decoded, 128, 4, &buffer).expect("stream decodes");
    assert_eq!(decoded[..], data[..]);
}

/// Round-trips 13 vertices; the count is not a multiple of the 16-vertex byte
/// group, so the padded tail group is exercised.
fn decode_vertex_small() {
    let mut data = [0u8; 13 * 4];
    for i in 0..13 {
        data[i * 4] = 0;
        data[i * 4 + 1] = i as u8;
        data[i * 4 + 2] = (i * 2) as u8;
        data[i * 4 + 3] = (i * 8) as u8;
    }

    let buffer = encoded_vertex_buffer(&data, 13, 4);
    let mut decoded = [0u8; 13 * 4];
    decode_vertex_buffer(&mut decoded, 13, 4, &buffer).expect("stream decodes");
    assert_eq!(decoded, data);
}

/// A zero-vertex buffer encodes and decodes back to empty.
fn encode_vertex_empty() {
    let buffer = encoded_vertex_buffer(&[], 0, 16);
    decode_vertex_buffer(&mut [], 0, 16, &buffer).expect("empty stream decodes");
}

/// decode_vertex_version reports the format version from the header byte and
/// returns None for unknown or empty inputs.
#[test]
fn decode_version_sniffing() {
    assert_eq!(decode_vertex_version(b"\xa0"), Some(0));
    assert_eq!(decode_vertex_version(b"\xa1"), Some(1));
    assert_eq!(decode_vertex_version(b"\xa1hello"), Some(1));

    assert_eq!(decode_vertex_version(b""), None);
    assert_eq!(decode_vertex_version(b"\xa7"), None);
    assert_eq!(decode_vertex_version(b"\xb1"), None);
}

/// The encode/decode battery must hold for both vertex codec format versions,
/// so it runs once per version under a shared lock on the global version state.
#[test]
fn vertex_codec_under_both_versions() {
    let _guard = version_lock();
    for version in 0..=1 {
        set_encode_vertex_version(version);

        decode_vertex_memory_safe();
        decode_vertex_reject_extra_bytes();
        decode_vertex_reject_malformed_headers();
        decode_vertex_bit_groups();
        decode_vertex_bit_group_sentinels();
        decode_vertex_bit_group_sentinel_count();
        decode_vertex_deltas();
        decode_vertex_bit_xor();
        decode_vertex_large();
        decode_vertex_small();
        encode_vertex_empty();
        encode_vertex_memory_safe();
    }
}
