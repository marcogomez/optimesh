//! Index buffer and index sequence codec tests: known-good streams for both
//! format versions, memory safety at every buffer size, and malformed-input
//! rejection.

use crate::fixtures::*;
use optimesh::indexcodec::{
    decode_index_buffer, decode_index_sequence, decode_index_version, encode_index_buffer,
    encode_index_buffer_bound, encode_index_sequence, encode_index_sequence_bound,
};

/// Encodes a triangle index buffer, sizing the scratch buffer for
/// `vertex_count` vertices, and returns the stream trimmed to its written length.
fn encoded_index_buffer(indices: &[u32], vertex_count: usize) -> Vec<u8> {
    let mut buffer = vec![0u8; encode_index_buffer_bound(indices.len(), vertex_count)];
    let size = encode_index_buffer(&mut buffer, indices);
    buffer.truncate(size);
    buffer
}

/// Encodes an index sequence, sizing the scratch buffer for `vertex_count`
/// vertices, and returns the stream trimmed to its written length.
fn encoded_index_sequence(indices: &[u32], vertex_count: usize) -> Vec<u8> {
    let mut buffer = vec![0u8; encode_index_sequence_bound(indices.len(), vertex_count)];
    let size = encode_index_sequence(&mut buffer, indices);
    buffer.truncate(size);
    buffer
}

/// A known-good v0 stream decodes to the reference index buffer.
#[test]
fn decode_index_v0() {
    let mut decoded = [0u32; INDEX_BUFFER.len()];
    decode_index_buffer(&mut decoded, &INDEX_DATA_V0).expect("v0 stream decodes");
    assert_eq!(decoded, INDEX_BUFFER);
}

/// A known-good v1 stream decodes to the tricky reference buffer that exercises
/// the v1-only restart and last-index codes.
#[test]
fn decode_index_v1() {
    let mut decoded = [0u32; INDEX_BUFFER_TRICKY.len()];
    decode_index_buffer(&mut decoded, &INDEX_DATA_V1).expect("v1 stream decodes");
    assert_eq!(decoded, INDEX_BUFFER_TRICKY);
}

/// A hand-built v1 stream decodes to a twelve-index mesh, reaching the rare code
/// path that reads triangle corners as explicit indices from the data region
/// (b in 4 6 5, then all of 7 8 9).
#[test]
fn decode_index_v1_more() {
    let input: [u8; 27] = [
        0xe1, 0xf0, 0x10, 0xfe, 0xff, 0xf0, 0x0c, 0xff, 0x02, 0x02, 0x02, 0x00, 0x76, 0x87, 0x56,
        0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
    ];
    let expected: [u32; 12] = [0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9];

    let mut decoded = [0u32; 12];
    decode_index_buffer(&mut decoded, &input).expect("stream decodes");
    assert_eq!(decoded, expected);
}

/// A v1 stream whose last three triangles each continue from a different cached
/// edge (ring distances 2, 3, 4) with one fresh vertex apiece, so the data
/// region holds only the padding table.
#[test]
fn decode_index_v1_three_edges() {
    let input: [u8; 21] = [
        0xe1, 0xf0, 0x20, 0x30, 0x40, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89,
        0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
    ];
    let expected: [u32; 12] = [0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5];

    let mut decoded = [0u32; 12];
    decode_index_buffer(&mut decoded, &input).expect("stream decodes");
    assert_eq!(decoded, expected);
}

/// The encoder's own stream decodes into a 16-bit destination, and every
/// narrowed index equals its 32-bit value.
#[test]
fn decode_index_16() {
    let buffer = encoded_index_buffer(&INDEX_BUFFER, 10);

    let mut decoded = [0u16; INDEX_BUFFER.len()];
    decode_index_buffer(&mut decoded, &buffer).expect("stream decodes into u16");

    for (d, i) in decoded.iter().zip(INDEX_BUFFER) {
        assert_eq!(*d as u32, i);
    }
}

/// Feeds the encoder every output length from zero up to the exact encoded size:
/// only the exactly sized buffer is written and returns its length, and every
/// shorter buffer returns 0.
#[test]
fn encode_index_memory_safe() {
    let buffer = encoded_index_buffer(&INDEX_BUFFER, 10);

    // Encoding must succeed exactly when the output buffer is large enough
    // (reallocated per attempt so out-of-bounds access cannot hide).
    for i in 0..=buffer.len() {
        let mut short = vec![0u8; i];
        let result = encode_index_buffer(&mut short, &INDEX_BUFFER);
        if i == buffer.len() {
            assert_eq!(result, buffer.len());
        } else {
            assert_eq!(result, 0);
        }
    }
}

/// Feeds every truncated prefix of a valid stream to the decoder: only the
/// complete stream decodes, and every shorter prefix fails.
#[test]
fn decode_index_memory_safe() {
    let buffer = encoded_index_buffer(&INDEX_BUFFER, 10);

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    for i in 0..=buffer.len() {
        let short = buffer[..i].to_vec();
        let result = decode_index_buffer(&mut decoded, &short);
        assert_eq!(result.is_ok(), i == buffer.len());
    }
}

/// A valid stream with one trailing byte appended must be rejected, since the
/// decoder has to consume the data region exactly.
#[test]
fn decode_index_reject_extra_bytes() {
    let mut buffer = encoded_index_buffer(&INDEX_BUFFER, 10);
    buffer.push(0);

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    assert!(decode_index_buffer(&mut decoded, &buffer).is_err());
}

/// A stream whose header byte is zeroed no longer carries the index-buffer
/// marker in its high nibble and must be rejected.
#[test]
fn decode_index_reject_malformed_headers() {
    let mut buffer = encoded_index_buffer(&INDEX_BUFFER, 10);
    buffer[0] = 0;

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    assert!(decode_index_buffer(&mut decoded, &buffer).is_err());
}

/// A stream whose header low nibble is set to 0x0f names version 15, past the
/// highest decodable version, and must be rejected.
#[test]
fn decode_index_reject_invalid_version() {
    let mut buffer = encoded_index_buffer(&INDEX_BUFFER, 10);
    buffer[0] |= 0x0f;

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    assert!(decode_index_buffer(&mut decoded, &buffer).is_err());
}

/// A corrupt stream whose only data bytes are the 16-byte padding forces a
/// rare-case triangle to read a five-byte vbyte from that padding; the
/// per-triangle bounds check then rejects the stream instead of decoding past it.
#[test]
fn decode_index_malformed_vbyte() {
    let input: [u8; 39] = [
        0xe1, 0x20, 0x20, 0x20, 0xff, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0xff, 0xff, 0xff, 0xff, 0x20, 0x20,
        0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    ];

    let mut decoded = [0u32; 66];
    assert!(decode_index_buffer(&mut decoded, &input).is_err());
}

/// The encoder's own stream for the tricky buffer round-trips, so the restart
/// and last-index codes it emits decode back to the original indices.
#[test]
fn roundtrip_index_tricky() {
    let buffer = encoded_index_buffer(&INDEX_BUFFER_TRICKY, 6);

    let mut decoded = [0u32; INDEX_BUFFER_TRICKY.len()];
    decode_index_buffer(&mut decoded, &buffer).expect("own stream decodes");
    assert_eq!(decoded, INDEX_BUFFER_TRICKY);
}

/// A zero-triangle buffer encodes and decodes back to empty.
#[test]
fn encode_index_empty() {
    let buffer = encoded_index_buffer(&[], 0);
    decode_index_buffer::<u32>(&mut [], &buffer).expect("empty stream decodes");
}

/// A known-good v1 stream decodes to the reference index sequence, whose large
/// jumps drive the two-baseline delta switch.
#[test]
fn decode_index_sequence_v1() {
    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    decode_index_sequence(&mut decoded, &INDEX_SEQUENCE_V1).expect("v1 sequence decodes");
    assert_eq!(decoded, INDEX_SEQUENCE);
}

/// The encoder's own sequence stream decodes into a 16-bit destination, and
/// every narrowed index equals its 32-bit value.
#[test]
fn decode_index_sequence_16() {
    let buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);

    let mut decoded = [0u16; INDEX_SEQUENCE.len()];
    decode_index_sequence(&mut decoded, &buffer).expect("sequence decodes into u16");

    for (d, i) in decoded.iter().zip(INDEX_SEQUENCE) {
        assert_eq!(*d as u32, i);
    }
}

/// Feeds the encoder every output length from zero up to the exact encoded size:
/// only the exactly sized buffer is written and returns its length, and every
/// shorter buffer returns 0.
#[test]
fn encode_index_sequence_memory_safe() {
    let buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);

    for i in 0..=buffer.len() {
        let mut short = vec![0u8; i];
        let result = encode_index_sequence(&mut short, &INDEX_SEQUENCE);
        if i == buffer.len() {
            assert_eq!(result, buffer.len());
        } else {
            assert_eq!(result, 0);
        }
    }
}

/// Feeds every truncated prefix of a valid sequence stream to the decoder: only
/// the complete stream decodes, and every shorter prefix fails.
#[test]
fn decode_index_sequence_memory_safe() {
    let buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    for i in 0..=buffer.len() {
        let short = buffer[..i].to_vec();
        let result = decode_index_sequence(&mut decoded, &short);
        assert_eq!(result.is_ok(), i == buffer.len());
    }
}

/// A valid sequence stream with one trailing byte appended must be rejected,
/// since the decoder has to consume the data region exactly.
#[test]
fn decode_index_sequence_reject_extra_bytes() {
    let mut buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);
    buffer.push(0);

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    assert!(decode_index_sequence(&mut decoded, &buffer).is_err());
}

/// A sequence stream whose header byte is zeroed no longer carries the sequence
/// marker in its high nibble and must be rejected.
#[test]
fn decode_index_sequence_reject_malformed_headers() {
    let mut buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);
    buffer[0] = 0;

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    assert!(decode_index_sequence(&mut decoded, &buffer).is_err());
}

/// A sequence stream whose header low nibble is set to 0x0f names version 15,
/// past the highest decodable version, and must be rejected.
#[test]
fn decode_index_sequence_reject_invalid_version() {
    let mut buffer = encoded_index_sequence(&INDEX_SEQUENCE, 1001);
    buffer[0] |= 0x0f;

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    assert!(decode_index_sequence(&mut decoded, &buffer).is_err());
}

/// A zero-length sequence encodes and decodes back to empty.
#[test]
fn encode_index_sequence_empty() {
    let buffer = encoded_index_sequence(&[], 0);
    decode_index_sequence::<u32>(&mut [], &buffer).expect("empty sequence decodes");
}

/// decode_index_version reads the format version from an index-buffer header
/// (high nibble 0xe0) or a sequence header (high nibble 0xd0), and returns None
/// for empty input or a high nibble that marks neither (0xa0 is the vertex
/// codec's).
#[test]
fn decode_version_sniffing() {
    assert_eq!(decode_index_version(b"\xe0"), Some(0));
    assert_eq!(decode_index_version(b"\xd1"), Some(1));
    assert_eq!(decode_index_version(b"\xe1hello"), Some(1));

    assert_eq!(decode_index_version(b""), None);
    assert_eq!(decode_index_version(b"\xa7"), None);
    assert_eq!(decode_index_version(b"\xa1"), None);
}
