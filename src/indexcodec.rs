//! Lossless compression of triangle index buffers and index sequences.
//!
//! Triangle indices are encoded relative to a pair of sliding edge and vertex
//! caches, so a cache-optimized mesh codes down to roughly one byte per
//! triangle. It is based on Fabian Giesen, "Simple lossless index buffer
//! compression" (2013) and Conor Stokes, "Vertex Cache Optimised Index Buffer
//! Compression" (2014).

use std::sync::atomic::{AtomicI32, Ordering};

/// High nibble marking a triangle-index-buffer stream.
const INDEX_HEADER: u8 = 0xe0;
/// High nibble marking an index-sequence stream.
const SEQUENCE_HEADER: u8 = 0xd0;
/// Highest stream format version this code can decode.
const DECODE_INDEX_VERSION: u32 = 1;

/// Format version the encoder writes, shared process-wide and settable through
/// [`set_encode_index_version`]. Defaults to the current format version.
static ENCODE_INDEX_VERSION: AtomicI32 = AtomicI32::new(1);

/// Maps a packed `(feb, fec)` code pair to a single byte for the most common
/// triangle shapes. The last two entries are unused by the encoder.
const CODE_AUX_ENCODING_TABLE: [u8; 16] = [
    0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0, 0,
];

/// Triangle corner rotations: `ROTATIONS[r..r + 3]` lists the corner order after
/// rotating a triangle by `r`.
const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];

/// Sets the format version the encoder produces (0 or 1).
///
/// The setting is process-global and changes the byte stream that
/// [`encode_index_buffer`] and [`encode_index_sequence`] write.
pub fn set_encode_index_version(version: i32) {
    debug_assert!((0..=DECODE_INDEX_VERSION as i32).contains(&version));
    ENCODE_INDEX_VERSION.store(version, Ordering::Relaxed);
}

/// Output index width: how a decoded 32-bit index is narrowed for storage.
pub trait IndexWrite: Copy {
    /// Narrows a decoded index to the output type.
    fn from_u32(value: u32) -> Self;
}

impl IndexWrite for u16 {
    fn from_u32(value: u32) -> Self {
        value as u16
    }
}

impl IndexWrite for u32 {
    fn from_u32(value: u32) -> Self {
        value
    }
}

/// Why decoding an index stream failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The header byte is missing or names an unsupported format or version.
    Header,
    /// The buffer is too small to hold a stream of the requested length.
    BufferSize,
    /// Decoding finished without consuming the stream exactly, so it is corrupt.
    ExtraData,
}

/// Appends bytes to a buffer at a moving position.
struct ByteWriter<'a> {
    buffer: &'a mut [u8],
    pos: usize,
}

impl ByteWriter<'_> {
    /// Writes one byte and advances.
    fn push(&mut self, byte: u8) {
        self.buffer[self.pos] = byte;
        self.pos += 1;
    }

    /// Writes a 32-bit value as 7-bit groups, low group first, with the high bit
    /// of each group set while more groups follow.
    fn encode_vbyte(&mut self, mut value: u32) {
        loop {
            let remaining = value >> 7;
            self.push((value & 127) as u8 | if remaining != 0 { 128 } else { 0 });
            value = remaining;
            if value == 0 {
                break;
            }
        }
    }

    /// Writes an index as a zig-zag encoded delta from `last`.
    fn encode_index(&mut self, index: u32, last: u32) {
        let delta = index.wrapping_sub(last);
        let zigzag = (delta << 1) ^ (((delta as i32) >> 31) as u32);
        self.encode_vbyte(zigzag);
    }
}

/// Reads bytes from a buffer at a moving position.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl ByteReader<'_> {
    /// Reads one byte and advances.
    fn read_byte(&mut self) -> u8 {
        let byte = self.data[self.pos];
        self.pos += 1;
        byte
    }

    /// Reads a value written by [`ByteWriter::encode_vbyte`]. The loop is bounded
    /// to five bytes so malformed input still terminates.
    fn decode_vbyte(&mut self) -> u32 {
        let lead = self.read_byte();
        if lead < 128 {
            return lead as u32;
        }

        let mut result = (lead & 127) as u32;
        let mut shift = 7;
        for _ in 0..4 {
            let group = self.read_byte();
            result |= ((group & 127) as u32) << shift;
            shift += 7;
            if group < 128 {
                break;
            }
        }
        result
    }

    /// Reads a zig-zag delta and adds it to `last`.
    fn decode_index(&mut self, last: u32) -> u32 {
        let zigzag = self.decode_vbyte();
        let delta = (zigzag >> 1) ^ 0u32.wrapping_sub(zigzag & 1);
        last.wrapping_add(delta)
    }
}

/// A 16-entry ring of recently seen directed edges, used to find a triangle that
/// continues from an already-coded edge.
struct EdgeFifo {
    data: [[u32; 2]; 16],
    offset: usize,
}

impl EdgeFifo {
    /// A ring with every edge slot vacant.
    fn new() -> Self {
        EdgeFifo {
            data: [[u32::MAX; 2]; 16],
            offset: 0,
        }
    }

    /// Returns how to reuse a recent edge for triangle `(a, b, c)`: the ring
    /// distance in the high bits and which rotation aligns the shared edge in
    /// the low two bits, or -1 if no edge matches.
    fn find(&self, a: u32, b: u32, c: u32) -> i32 {
        for i in 0..16 {
            let slot = (self.offset.wrapping_sub(1).wrapping_sub(i)) & 15;
            let e0 = self.data[slot][0];
            let e1 = self.data[slot][1];
            if e0 == a && e1 == b {
                return (i as i32) << 2;
            }
            if e0 == b && e1 == c {
                return ((i as i32) << 2) | 1;
            }
            if e0 == c && e1 == a {
                return ((i as i32) << 2) | 2;
            }
        }
        -1
    }

    /// Pushes directed edge `(a, b)` into the ring.
    fn push(&mut self, a: u32, b: u32) {
        self.data[self.offset] = [a, b];
        self.offset = (self.offset + 1) & 15;
    }
}

/// A 16-entry ring of recently seen vertices, used to code a vertex as a small
/// back-reference instead of a full index.
struct VertexFifo {
    data: [u32; 16],
    offset: usize,
}

impl VertexFifo {
    /// A ring with every vertex slot vacant.
    fn new() -> Self {
        VertexFifo {
            data: [u32::MAX; 16],
            offset: 0,
        }
    }

    /// Clears the ring entries without moving the write position, matching the
    /// encoder's reset behavior.
    fn reset(&mut self) {
        self.data = [u32::MAX; 16];
    }

    /// Returns how far back `v` sits in the ring, or -1 if it is absent.
    fn find(&self, v: u32) -> i32 {
        for i in 0..16 {
            let slot = (self.offset.wrapping_sub(1).wrapping_sub(i)) & 15;
            if self.data[slot] == v {
                return i as i32;
            }
        }
        -1
    }

    /// Pushes `v` and advances the write position.
    fn push(&mut self, v: u32) {
        self.data[self.offset] = v;
        self.offset = (self.offset + 1) & 15;
    }

    /// Pushes `v` but advances only when `advance` is 1, so the ring stays in
    /// lock step between encoder and decoder for vertices that are not new.
    fn push_conditional(&mut self, v: u32, advance: usize) {
        self.data[self.offset] = v;
        self.offset = (self.offset + advance) & 15;
    }
}

/// Chooses the rotation that puts `next` in the first corner when possible.
fn rotate_triangle(_a: u32, b: u32, c: u32, next: u32) -> usize {
    if b == next {
        1
    } else if c == next {
        2
    } else {
        0
    }
}

/// Returns the table slot whose entry equals `value`, or -1.
fn code_aux_index(value: u8) -> i32 {
    for (slot, &entry) in CODE_AUX_ENCODING_TABLE.iter().enumerate() {
        if entry == value {
            return slot as i32;
        }
    }
    -1
}

/// Worst-case encoded size in bytes for [`encode_index_buffer`].
///
/// `index_count` must be a multiple of 3; `vertex_count` bounds the index range
/// and so the per-index byte cost.
pub fn encode_index_buffer_bound(index_count: usize, vertex_count: usize) -> usize {
    debug_assert!(index_count.is_multiple_of(3));

    let mut vertex_bits = 1u32;
    while vertex_bits < 32 && vertex_count > (1usize << vertex_bits) {
        vertex_bits += 1;
    }

    let vertex_groups = (vertex_bits + 1).div_ceil(7);
    1 + (index_count / 3) * (2 + 3 * vertex_groups as usize) + 16
}

/// Compresses a triangle index buffer.
///
/// `indices` is the triangle list (length a multiple of 3). The encoded stream
/// is written to `buffer`, which should be at least [`encode_index_buffer_bound`]
/// large. Returns the number of bytes written, or 0 if `buffer` was too small.
pub fn encode_index_buffer(buffer: &mut [u8], indices: &[u32]) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));

    let triangle_count = indices.len() / 3;

    // header, one code byte per triangle, and a 16-byte table is the minimum
    if buffer.len() < 1 + triangle_count + 16 {
        return 0;
    }

    let version = ENCODE_INDEX_VERSION.load(Ordering::Relaxed);
    buffer[0] = INDEX_HEADER | version as u8;

    // the code region holds exactly one byte per triangle; everything else goes
    // in the data region, which keeps them in disjoint slices
    let (code, data_region) = buffer[1..].split_at_mut(triangle_count);
    let data_safe_end = data_region.len() - 16;
    let mut data = ByteWriter {
        buffer: data_region,
        pos: 0,
    };

    let mut edges = EdgeFifo::new();
    let mut vertices = VertexFifo::new();
    let mut next = 0u32;
    let mut last = 0u32;

    let fec_max = if version >= 1 { 13 } else { 15 };

    for (code_byte, corners) in code.iter_mut().zip(indices.chunks_exact(3)) {
        // every triangle writes at most 16 data bytes, so this single check
        // before processing keeps the inner writes bounds-check free
        if data.pos > data_safe_end {
            return 0;
        }

        let edge = edges.find(corners[0], corners[1], corners[2]);

        if edge >= 0 && (edge >> 2) < 15 {
            // the matched edge fixes the rotation; c is the only new vertex
            let order = &ROTATIONS[(edge & 3) as usize..];
            let a = corners[order[0]];
            let b = corners[order[1]];
            let c = corners[order[2]];

            let edge_index = edge >> 2;
            let c_fifo = vertices.find(c);

            let mut c_code = if (1..fec_max).contains(&c_fifo) {
                c_fifo
            } else if c == next {
                next = next.wrapping_add(1);
                0
            } else {
                15
            };

            if c_code == 15 && version >= 1 {
                // code c as one step off the last free index to favor triangle strips
                if c.wrapping_add(1) == last {
                    c_code = 13;
                    last = c;
                }
                if c == last.wrapping_add(1) {
                    c_code = 14;
                    last = c;
                }
            }

            *code_byte = ((edge_index << 4) | c_code) as u8;

            if c_code == 15 {
                data.encode_index(c, last);
                last = c;
            }
            if c_code == 0 || c_code >= fec_max {
                vertices.push(c);
            }

            edges.push(c, b);
            edges.push(a, c);
        } else {
            let rotation = rotate_triangle(corners[0], corners[1], corners[2], next);
            let order = &ROTATIONS[rotation..];
            let a = corners[order[0]];
            let b = corners[order[1]];
            let c = corners[order[2]];

            // a 0/1/2 triangle once vertices have advanced is a restart marker
            let mut reset = false;
            if a == 0 && b == 1 && c == 2 && next > 0 && version >= 1 {
                reset = true;
                next = 0;
                vertices.reset();
            }

            let b_fifo = vertices.find(b);
            let c_fifo = vertices.find(c);

            let a_code = if a == next {
                next = next.wrapping_add(1);
                0
            } else {
                15
            };
            let b_code = if (0..14).contains(&b_fifo) {
                b_fifo + 1
            } else if b == next {
                next = next.wrapping_add(1);
                0
            } else {
                15
            };
            let c_code = if (0..14).contains(&c_fifo) {
                c_fifo + 1
            } else if c == next {
                next = next.wrapping_add(1);
                0
            } else {
                15
            };

            let codeaux = ((b_code << 4) | c_code) as u8;
            let codeaux_index = code_aux_index(codeaux);

            if a_code == 0 && (0..14).contains(&codeaux_index) && !reset {
                *code_byte = ((15 << 4) | codeaux_index) as u8;
            } else {
                *code_byte = ((15 << 4) | 14 | a_code) as u8;
                data.push(codeaux);
            }

            if a_code == 15 {
                data.encode_index(a, last);
                last = a;
            }
            if b_code == 15 {
                data.encode_index(b, last);
                last = b;
            }
            if c_code == 15 {
                data.encode_index(c, last);
                last = c;
            }

            if a_code == 0 || a_code == 15 {
                vertices.push(a);
            }
            if b_code == 0 || b_code == 15 {
                vertices.push(b);
            }
            if c_code == 0 || c_code == 15 {
                vertices.push(c);
            }

            edges.push(b, a);
            edges.push(c, b);
            edges.push(a, c);
        }
    }

    if data.pos > data_safe_end {
        return 0;
    }

    // the table both lets the decoder resolve codeaux bytes and pads the stream
    // so each triangle's reads stay in bounds
    for &entry in &CODE_AUX_ENCODING_TABLE {
        data.push(entry);
    }

    1 + triangle_count + data.pos
}

/// Writes triangle `(a, b, c)` to the output at triangle index `triangle`.
fn write_triangle<T: IndexWrite>(destination: &mut [T], triangle: usize, a: u32, b: u32, c: u32) {
    destination[triangle * 3] = T::from_u32(a);
    destination[triangle * 3 + 1] = T::from_u32(b);
    destination[triangle * 3 + 2] = T::from_u32(c);
}

/// Reads the format version of an encoded index stream.
///
/// Returns the version for either a triangle-buffer or sequence stream, or
/// `None` if the header is absent or names an unsupported version.
pub fn decode_index_version(buffer: &[u8]) -> Option<u32> {
    let &header = buffer.first()?;
    if (header & 0xf0) != INDEX_HEADER && (header & 0xf0) != SEQUENCE_HEADER {
        return None;
    }
    let version = (header & 0x0f) as u32;
    if version > DECODE_INDEX_VERSION {
        return None;
    }
    Some(version)
}

/// Decompresses a triangle index buffer produced by [`encode_index_buffer`].
///
/// `destination` receives `destination.len()` indices (a multiple of 3) of type
/// `u16` or `u32`. `buffer` is the encoded stream.
pub fn decode_index_buffer<T: IndexWrite>(
    destination: &mut [T],
    buffer: &[u8],
) -> Result<(), DecodeError> {
    let index_count = destination.len();
    debug_assert!(index_count.is_multiple_of(3));

    let triangle_count = index_count / 3;
    if buffer.len() < 1 + triangle_count + 16 {
        return Err(DecodeError::BufferSize);
    }
    if (buffer[0] & 0xf0) != INDEX_HEADER {
        return Err(DecodeError::Header);
    }
    let version = (buffer[0] & 0x0f) as u32;
    if version > DECODE_INDEX_VERSION {
        return Err(DecodeError::Header);
    }

    let code = &buffer[1..1 + triangle_count];
    let mut data = ByteReader {
        data: &buffer[1 + triangle_count..],
        pos: 0,
    };
    // the codeaux table sits in the final 16 bytes, which also pad the data
    let data_safe_end = data.data.len() - 16;
    let codeaux_table = data.data.len() - 16;

    let mut edges = EdgeFifo::new();
    let mut vertices = VertexFifo::new();
    let mut next = 0u32;
    let mut last = 0u32;

    let fec_max = if version >= 1 { 13 } else { 15 };

    for (triangle, &code_triangle) in code.iter().enumerate() {
        if data.pos > data_safe_end {
            return Err(DecodeError::BufferSize);
        }

        if code_triangle < 0xf0 {
            let edge_index = (code_triangle >> 4) as usize;
            let edge_slot = (edges.offset.wrapping_sub(1).wrapping_sub(edge_index)) & 15;
            let a = edges.data[edge_slot][0];
            let b = edges.data[edge_slot][1];
            let c;

            let fec = (code_triangle & 15) as i32;
            if fec < fec_max {
                let vertex_slot = (vertices.offset.wrapping_sub(1).wrapping_sub(fec as usize)) & 15;
                let cached = vertices.data[vertex_slot];
                c = if fec == 0 { next } else { cached };
                let is_new = (fec == 0) as u32;
                next = next.wrapping_add(is_new);
                vertices.push_conditional(c, is_new as usize);
            } else if fec != 15 {
                // 13 and 14 code a -1 / +1 step from the last free index
                let step = (fec - (fec ^ 3)) as u32;
                c = last.wrapping_add(step);
                last = c;
                vertices.push(c);
            } else {
                c = data.decode_index(last);
                last = c;
                vertices.push(c);
            }

            edges.push(c, b);
            edges.push(a, c);
            write_triangle(destination, triangle, a, b, c);
        } else if code_triangle < 0xfe {
            // common case: both extra vertices come from a packed table byte
            let codeaux = data.data[codeaux_table + (code_triangle & 15) as usize];
            let feb = (codeaux >> 4) as i32;
            let fec = (codeaux & 15) as i32;

            let a = next;
            next = next.wrapping_add(1);

            let b_slot = vertices.offset.wrapping_sub(feb as usize) & 15;
            let b = if feb == 0 {
                next
            } else {
                vertices.data[b_slot]
            };
            let b_new = (feb == 0) as u32;
            next = next.wrapping_add(b_new);

            let c_slot = vertices.offset.wrapping_sub(fec as usize) & 15;
            let c = if fec == 0 {
                next
            } else {
                vertices.data[c_slot]
            };
            let c_new = (fec == 0) as u32;
            next = next.wrapping_add(c_new);

            write_triangle(destination, triangle, a, b, c);

            vertices.push(a);
            vertices.push_conditional(b, b_new as usize);
            vertices.push_conditional(c, c_new as usize);
            edges.push(b, a);
            edges.push(c, b);
            edges.push(a, c);
        } else {
            // rare case: read a full codeaux byte and possibly free indices
            let codeaux = data.read_byte();
            let fea = if code_triangle == 0xfe { 0 } else { 15 };
            let feb = (codeaux >> 4) as i32;
            let fec = (codeaux & 15) as i32;

            if codeaux == 0 {
                next = 0;
            }

            let mut a = if fea == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                0
            };
            let mut b = if feb == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertices.data[vertices.offset.wrapping_sub(feb as usize) & 15]
            };
            let mut c = if fec == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertices.data[vertices.offset.wrapping_sub(fec as usize) & 15]
            };

            if fea == 15 {
                a = data.decode_index(last);
                last = a;
            }
            if feb == 15 {
                b = data.decode_index(last);
                last = b;
            }
            if fec == 15 {
                c = data.decode_index(last);
                last = c;
            }

            write_triangle(destination, triangle, a, b, c);

            vertices.push(a);
            vertices.push_conditional(b, ((feb == 0) || (feb == 15)) as usize);
            vertices.push_conditional(c, ((fec == 0) || (fec == 15)) as usize);
            edges.push(b, a);
            edges.push(c, b);
            edges.push(a, c);
        }
    }

    if data.pos != data_safe_end {
        return Err(DecodeError::ExtraData);
    }

    Ok(())
}

/// Worst-case encoded size in bytes for [`encode_index_sequence`].
pub fn encode_index_sequence_bound(index_count: usize, vertex_count: usize) -> usize {
    let mut vertex_bits = 1u32;
    while vertex_bits < 32 && vertex_count > (1usize << vertex_bits) {
        vertex_bits += 1;
    }

    let vertex_groups = (vertex_bits + 2).div_ceil(7);
    1 + index_count * vertex_groups as usize + 4
}

/// Compresses an arbitrary sequence of indices (not necessarily triangles).
///
/// Each index is coded as a zig-zag delta from one of two sliding baselines,
/// switching baseline when the delta grows large. Returns the number of bytes
/// written, or 0 if `buffer` was too small (see [`encode_index_sequence_bound`]).
pub fn encode_index_sequence(buffer: &mut [u8], indices: &[u32]) -> usize {
    if buffer.len() < 1 + indices.len() + 4 {
        return 0;
    }

    let version = ENCODE_INDEX_VERSION.load(Ordering::Relaxed);
    buffer[0] = SEQUENCE_HEADER | version as u8;

    let mut last = [0u32; 2];
    let mut current = 0usize;

    let mut data = ByteWriter {
        buffer: &mut buffer[1..],
        pos: 0,
    };
    let data_safe_end = data.buffer.len() - 4;

    for &index in indices {
        if data.pos >= data_safe_end {
            return 0;
        }

        // switch baseline when the delta no longer fits the one-byte budget
        let delta = index.wrapping_sub(last[current]) as i32;
        current ^= (delta.unsigned_abs() >= 30) as usize;

        let signed_delta = index.wrapping_sub(last[current]);
        let zigzag = (signed_delta << 1) ^ (((signed_delta as i32) >> 31) as u32);

        // the low bit records which baseline was used
        data.encode_vbyte((zigzag << 1) | current as u32);
        last[current] = index;
    }

    if data.pos > data_safe_end {
        return 0;
    }
    for _ in 0..4 {
        data.push(0);
    }

    1 + data.pos
}

/// Decompresses an index sequence produced by [`encode_index_sequence`].
///
/// `destination` receives `destination.len()` indices of type `u16` or `u32`.
pub fn decode_index_sequence<T: IndexWrite>(
    destination: &mut [T],
    buffer: &[u8],
) -> Result<(), DecodeError> {
    let index_count = destination.len();
    if buffer.len() < 1 + index_count + 4 {
        return Err(DecodeError::BufferSize);
    }
    if (buffer[0] & 0xf0) != SEQUENCE_HEADER {
        return Err(DecodeError::Header);
    }
    let version = (buffer[0] & 0x0f) as u32;
    if version > DECODE_INDEX_VERSION {
        return Err(DecodeError::Header);
    }

    let mut data = ByteReader {
        data: &buffer[1..],
        pos: 0,
    };
    let data_safe_end = data.data.len() - 4;
    let mut last = [0u32; 2];

    for slot in destination.iter_mut() {
        if data.pos >= data_safe_end {
            return Err(DecodeError::BufferSize);
        }

        let value = data.decode_vbyte();
        let current = (value & 1) as usize;
        let zigzag = value >> 1;
        let delta = (zigzag >> 1) ^ 0u32.wrapping_sub(zigzag & 1);
        let index = last[current].wrapping_add(delta);
        last[current] = index;
        *slot = T::from_u32(index);
    }

    if data.pos != data_safe_end {
        return Err(DecodeError::ExtraData);
    }

    Ok(())
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_encodeIndexBuffer(
            buffer: *mut u8,
            buffer_size: usize,
            indices: *const u32,
            index_count: usize,
        ) -> usize;
        fn meshopt_encodeIndexBufferBound(index_count: usize, vertex_count: usize) -> usize;
        fn meshopt_encodeIndexVersion(version: i32);
        fn meshopt_decodeIndexVersion(buffer: *const u8, buffer_size: usize) -> i32;
        fn meshopt_decodeIndexBuffer(
            destination: *mut u8,
            index_count: usize,
            index_size: usize,
            buffer: *const u8,
            buffer_size: usize,
        ) -> i32;
        fn meshopt_encodeIndexSequence(
            buffer: *mut u8,
            buffer_size: usize,
            indices: *const u32,
            index_count: usize,
        ) -> usize;
        fn meshopt_encodeIndexSequenceBound(index_count: usize, vertex_count: usize) -> usize;
        fn meshopt_decodeIndexSequence(
            destination: *mut u8,
            index_count: usize,
            index_size: usize,
            buffer: *const u8,
            buffer_size: usize,
        ) -> i32;
    }

    /// Builds a connected-ish triangle mesh so the codec exercises real edge and
    /// vertex cache reuse rather than only the free-index path.
    fn random_mesh(rng: &mut ChaCha8Rng, vertex_cap: u32) -> Vec<u32> {
        let vertex_count = rng.gen_range(3..=vertex_cap);
        let triangle_count = rng.gen_range(0usize..=300);
        let mut indices = Vec::with_capacity(triangle_count * 3);
        let mut next = 0u32;
        for _ in 0..triangle_count {
            for _ in 0..3 {
                let index = if next < vertex_count && rng.gen_bool(0.5) {
                    let v = next;
                    next += 1;
                    v
                } else {
                    rng.gen_range(0..vertex_count)
                };
                indices.push(index);
            }
        }
        indices
    }

    /// The triangle index encoder produces byte-identical output and an equal
    /// size bound to the reference, for both stream versions (0 and 1).
    #[test]
    fn encode_index_buffer_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(90);
        for version in [0i32, 1] {
            set_encode_index_version(version);
            unsafe { meshopt_encodeIndexVersion(version) };

            for _ in 0..4000 {
                let indices = random_mesh(&mut rng, 1000);
                let vertex_count = indices.iter().copied().max().map_or(0, |m| m as usize + 1);

                let bound = encode_index_buffer_bound(indices.len(), vertex_count);
                assert_eq!(bound, unsafe {
                    meshopt_encodeIndexBufferBound(indices.len(), vertex_count)
                });

                let mut got = vec![0u8; bound];
                let got_len = encode_index_buffer(&mut got, &indices);

                let mut want = vec![0u8; bound];
                let want_len = unsafe {
                    meshopt_encodeIndexBuffer(
                        want.as_mut_ptr(),
                        want.len(),
                        indices.as_ptr(),
                        indices.len(),
                    )
                };

                assert_eq!(got_len, want_len);
                assert_eq!(got[..got_len], want[..want_len]);
            }
        }
        set_encode_index_version(1);
        unsafe { meshopt_encodeIndexVersion(1) };
    }

    /// Decoding the reference encoder's buffer reconstructs the same 32-bit
    /// and 16-bit indices as the reference decoder, and the version probe
    /// agrees.
    #[test]
    fn decode_index_buffer_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(91);
        unsafe { meshopt_encodeIndexVersion(1) };
        set_encode_index_version(1);

        for _ in 0..4000 {
            let indices = random_mesh(&mut rng, 60000);
            if indices.is_empty() {
                continue;
            }
            let vertex_count = indices.iter().copied().max().unwrap() as usize + 1;
            let bound = encode_index_buffer_bound(indices.len(), vertex_count);

            let mut encoded = vec![0u8; bound];
            let encoded_len = unsafe {
                meshopt_encodeIndexBuffer(
                    encoded.as_mut_ptr(),
                    encoded.len(),
                    indices.as_ptr(),
                    indices.len(),
                )
            };
            if encoded_len == 0 {
                continue;
            }
            let encoded = &encoded[..encoded_len];

            assert_eq!(decode_index_version(encoded), Some(1));
            assert_eq!(
                unsafe { meshopt_decodeIndexVersion(encoded.as_ptr(), encoded.len()) },
                1
            );

            // the C decoder is the reference: our decode must match it bit for
            // bit on the same buffer (both may rotate triangles identically)
            let mut decoded32 = vec![0u32; indices.len()];
            decode_index_buffer(&mut decoded32, encoded).unwrap();

            let mut oracle32 = vec![0u32; indices.len()];
            let code = unsafe {
                meshopt_decodeIndexBuffer(
                    oracle32.as_mut_ptr() as *mut u8,
                    indices.len(),
                    4,
                    encoded.as_ptr(),
                    encoded.len(),
                )
            };
            assert_eq!(code, 0);
            assert_eq!(oracle32, decoded32);

            // 16-bit output must match the C decoder's 16-bit output too
            let mut decoded16 = vec![0u16; indices.len()];
            decode_index_buffer(&mut decoded16, encoded).unwrap();
            let mut oracle16 = vec![0u16; indices.len()];
            unsafe {
                meshopt_decodeIndexBuffer(
                    oracle16.as_mut_ptr() as *mut u8,
                    indices.len(),
                    2,
                    encoded.as_ptr(),
                    encoded.len(),
                )
            };
            assert_eq!(decoded16, oracle16);
        }
    }

    /// The index sequence encoder is byte-identical to the reference for both
    /// versions with a matching bound, and the encoded stream round-trips
    /// losslessly and decodes identically under the reference decoder.
    #[test]
    fn encode_index_sequence_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(92);
        for version in [0i32, 1] {
            set_encode_index_version(version);
            unsafe { meshopt_encodeIndexVersion(version) };

            for _ in 0..6000 {
                let count = rng.gen_range(0usize..=400);
                let indices: Vec<u32> = (0..count).map(|_| rng.gen_range(0..50000u32)).collect();
                let vertex_count = indices.iter().copied().max().map_or(0, |m| m as usize + 1);

                let bound = encode_index_sequence_bound(indices.len(), vertex_count);
                assert_eq!(bound, unsafe {
                    meshopt_encodeIndexSequenceBound(indices.len(), vertex_count)
                });

                let mut got = vec![0u8; bound];
                let got_len = encode_index_sequence(&mut got, &indices);

                let mut want = vec![0u8; bound];
                let want_len = unsafe {
                    meshopt_encodeIndexSequence(
                        want.as_mut_ptr(),
                        want.len(),
                        indices.as_ptr(),
                        indices.len(),
                    )
                };

                assert_eq!(got_len, want_len);
                assert_eq!(got[..got_len], want[..want_len]);

                if got_len > 0 {
                    let mut decoded = vec![0u32; indices.len()];
                    decode_index_sequence(&mut decoded, &got[..got_len]).unwrap();
                    assert_eq!(decoded, indices);

                    let mut oracle = vec![0u32; indices.len()];
                    let code = unsafe {
                        meshopt_decodeIndexSequence(
                            oracle.as_mut_ptr() as *mut u8,
                            indices.len(),
                            4,
                            got.as_ptr(),
                            got_len,
                        )
                    };
                    assert_eq!(code, 0);
                    assert_eq!(oracle, decoded);
                }
            }
        }
        set_encode_index_version(1);
        unsafe { meshopt_encodeIndexVersion(1) };
    }
}
