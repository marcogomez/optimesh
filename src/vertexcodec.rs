//! Lossless compression of interleaved vertex buffers.
//!
//! Vertices are split into fixed blocks, each component byte is delta-coded
//! against the previous vertex, the resulting bytes are transposed into planes,
//! and each plane is packed at the smallest bit width that fits with a sentinel
//! escape for outliers. Version 1 additionally chooses, per 4-byte group, a
//! delta width (8/16/32 bit) and an optional rotation, and a per-group control
//! mode (bit-packed, zero, or literal).
//!
//! The scalar packing here is bit-exact and fully defines the encoded byte
//! stream, so any other implementation of the format must reproduce it exactly.

use std::sync::atomic::{AtomicI32, Ordering};

/// High nibble marking a vertex buffer stream.
const VERTEX_HEADER: u8 = 0xa0;
/// Highest stream format version this code can decode.
const DECODE_VERTEX_VERSION: i32 = 1;
/// Target block size in bytes; the per-format block vertex count derives from it.
const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
/// Largest number of vertices in a block.
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
/// Number of values packed together in one byte group.
const BYTE_GROUP_SIZE: usize = 16;
/// Largest number of bytes one decoded byte group can consume.
const BYTE_GROUP_DECODE_LIMIT: usize = 24;
/// Minimum trailing padding for version 0 streams.
const TAIL_MIN_SIZE_V0: usize = 32;
/// Minimum trailing padding for version 1 streams.
const TAIL_MIN_SIZE_V1: usize = 24;
/// Bit widths a version 0 group header can select.
const BITS_V0: [i32; 4] = [0, 2, 4, 8];
/// Bit widths a version 1 group header can select, offset by the control mode.
const BITS_V1: [i32; 5] = [0, 1, 2, 4, 8];
/// Default encoding effort.
const ENCODE_DEFAULT_LEVEL: i32 = 2;

/// Process-global format version the encoder writes when none is given explicitly.
static ENCODE_VERTEX_VERSION: AtomicI32 = AtomicI32::new(1);

/// Sets the format version the encoder produces (0 or 1).
pub fn set_encode_vertex_version(version: i32) {
    debug_assert!((0..=DECODE_VERTEX_VERSION).contains(&version));
    ENCODE_VERTEX_VERSION.store(version, Ordering::Relaxed);
}

/// Why decoding a vertex stream failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The header is missing or names an unsupported format or version.
    Header,
    /// The buffer is too small, ran out mid-stream, or named an invalid channel.
    BufferSize,
    /// Decoding did not consume the stream exactly, so it is corrupt.
    ExtraData,
}

/// Number of vertices packed into one block for a given vertex size.
///
/// The block must fit the scratch buffer and align to the byte group size. This
/// value is part of the format and cannot change without breaking compatibility.
fn vertex_block_size(vertex_size: usize) -> usize {
    let result = (VERTEX_BLOCK_SIZE_BYTES / vertex_size) & !(BYTE_GROUP_SIZE - 1);
    result.min(VERTEX_BLOCK_MAX_SIZE)
}

/// Rotates a 32-bit value left by `r` bits.
fn rotate(v: u32, r: u32) -> u32 {
    (v << r) | (v >> ((32 - r) & 31))
}

/// Reverses the eight bits of a byte with the classic multiply-and-mask trick.
fn reverse_byte_bits(byte: u8) -> u8 {
    (((byte as u64 * 0x8020_0802) & 0x0884422110).wrapping_mul(0x0101010101) >> 32) as u8
}

/// How a component byte stream is transformed before packing: a zig-zag delta,
/// or a 32-bit xor against the previous vertex rotated left by a fixed amount.
#[derive(Clone, Copy)]
enum Delta {
    Zigzag,
    XorRotate(u32),
}

/// One delta width for the transpose codec: a value loaded little-endian from
/// component bytes, with zig-zag or rotation transforms.
trait DeltaInt: Copy {
    /// Number of bytes the value spans.
    const BYTES: usize;
    /// Loads the value from little-endian bytes.
    fn from_le(bytes: &[u8]) -> Self;
    /// Extracts byte `j` of the value.
    fn byte(self, j: usize) -> u8;
    /// Folds the sign into the low bit so deltas pack as small magnitudes.
    fn zigzag(self) -> Self;
    /// Inverse of [`DeltaInt::zigzag`].
    fn unzigzag(self) -> Self;
    /// Rotates the value left by `r` bits (only meaningful for the 32-bit case).
    fn rotate(self, r: u32) -> Self;
    /// Wrapping difference.
    fn wrapping_sub(self, other: Self) -> Self;
    /// Wrapping sum.
    fn wrapping_add(self, other: Self) -> Self;
    /// Bitwise exclusive or.
    fn xor(self, other: Self) -> Self;
    /// Extracts the byte at bit offset `shift`.
    fn shifted_byte(self, shift: u32) -> u8;
}

impl DeltaInt for u8 {
    const BYTES: usize = 1;
    fn from_le(bytes: &[u8]) -> Self {
        bytes[0]
    }
    fn byte(self, _j: usize) -> u8 {
        self
    }
    fn zigzag(self) -> Self {
        0u8.wrapping_sub(self >> 7) ^ (self << 1)
    }
    fn unzigzag(self) -> Self {
        0u8.wrapping_sub(self & 1) ^ (self >> 1)
    }
    fn rotate(self, _r: u32) -> Self {
        self
    }
    fn wrapping_sub(self, other: Self) -> Self {
        u8::wrapping_sub(self, other)
    }
    fn wrapping_add(self, other: Self) -> Self {
        u8::wrapping_add(self, other)
    }
    fn xor(self, other: Self) -> Self {
        self ^ other
    }
    fn shifted_byte(self, shift: u32) -> u8 {
        self >> shift
    }
}

impl DeltaInt for u16 {
    const BYTES: usize = 2;
    fn from_le(bytes: &[u8]) -> Self {
        u16::from_le_bytes([bytes[0], bytes[1]])
    }
    fn byte(self, j: usize) -> u8 {
        (self >> (8 * j)) as u8
    }
    fn zigzag(self) -> Self {
        0u16.wrapping_sub(self >> 15) ^ (self << 1)
    }
    fn unzigzag(self) -> Self {
        0u16.wrapping_sub(self & 1) ^ (self >> 1)
    }
    fn rotate(self, _r: u32) -> Self {
        self
    }
    fn wrapping_sub(self, other: Self) -> Self {
        u16::wrapping_sub(self, other)
    }
    fn wrapping_add(self, other: Self) -> Self {
        u16::wrapping_add(self, other)
    }
    fn xor(self, other: Self) -> Self {
        self ^ other
    }
    fn shifted_byte(self, shift: u32) -> u8 {
        (self >> shift) as u8
    }
}

impl DeltaInt for u32 {
    const BYTES: usize = 4;
    fn from_le(bytes: &[u8]) -> Self {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
    fn byte(self, j: usize) -> u8 {
        (self >> (8 * j)) as u8
    }
    fn zigzag(self) -> Self {
        0u32.wrapping_sub(self >> 31) ^ (self << 1)
    }
    fn unzigzag(self) -> Self {
        0u32.wrapping_sub(self & 1) ^ (self >> 1)
    }
    fn rotate(self, r: u32) -> Self {
        rotate(self, r)
    }
    fn wrapping_sub(self, other: Self) -> Self {
        u32::wrapping_sub(self, other)
    }
    fn wrapping_add(self, other: Self) -> Self {
        u32::wrapping_add(self, other)
    }
    fn xor(self, other: Self) -> Self {
        self ^ other
    }
    fn shifted_byte(self, shift: u32) -> u8 {
        (self >> shift) as u8
    }
}

/// Reports whether all 16 bytes of a group are zero.
fn group_is_zero(group: &[u8]) -> bool {
    group[..BYTE_GROUP_SIZE].iter().all(|&b| b == 0)
}

/// Bytes a group would take when packed at `bits` bits per value.
///
/// A bit width of 0 only fits an all-zero group; 8 is a verbatim copy; otherwise
/// each value takes `bits` bits plus a full byte for any value that hits the
/// all-ones sentinel.
fn measure_group(group: &[u8], bits: i32) -> usize {
    if bits == 0 {
        return if group_is_zero(group) { 0 } else { usize::MAX };
    }
    if bits == 8 {
        return BYTE_GROUP_SIZE;
    }
    let sentinel = ((1 << bits) - 1) as u8;
    let mut result = BYTE_GROUP_SIZE * bits as usize / 8;
    for &value in &group[..BYTE_GROUP_SIZE] {
        result += (value >= sentinel) as usize;
    }
    result
}

/// Packs one byte group at `bits` bits per value into `out` at `pos`, returning
/// the new position. The caller guarantees room for [`BYTE_GROUP_DECODE_LIMIT`].
fn encode_group(out: &mut [u8], mut pos: usize, group: &[u8], bits: i32) -> usize {
    if bits == 0 {
        return pos;
    }
    if bits == 8 {
        out[pos..pos + BYTE_GROUP_SIZE].copy_from_slice(&group[..BYTE_GROUP_SIZE]);
        return pos + BYTE_GROUP_SIZE;
    }

    let values_per_byte = 8 / bits as usize;
    let sentinel = ((1 << bits) - 1) as u8;

    // fixed portion: the low bits of each value, clamped to the sentinel
    let mut i = 0;
    while i < BYTE_GROUP_SIZE {
        let mut packed = 0u8;
        for k in 0..values_per_byte {
            let clamped = if group[i + k] >= sentinel {
                sentinel
            } else {
                group[i + k]
            };
            packed = (packed << bits) | clamped;
        }
        // 1-bit groups are stored bit-reversed so they decode alongside others
        if bits == 1 {
            packed = reverse_byte_bits(packed);
        }
        out[pos] = packed;
        pos += 1;
        i += values_per_byte;
    }

    // variable portion: a full byte for each out-of-range value
    for &value in &group[..BYTE_GROUP_SIZE] {
        out[pos] = value;
        pos += (value >= sentinel) as usize;
    }

    pos
}

/// Packs a transposed plane group by group, writing a 2-bit width selector per
/// group into a header. Returns the new position, or `None` if `out` is full.
fn encode_bytes(
    out: &mut [u8],
    mut pos: usize,
    plane: &[u8],
    plane_size: usize,
    bits: &[i32],
) -> Option<usize> {
    let data_end = out.len();
    let header = pos;
    let header_size = (plane_size / BYTE_GROUP_SIZE).div_ceil(4);
    if data_end - pos < header_size {
        return None;
    }
    pos += header_size;
    out[header..header + header_size].fill(0);

    let mut last_bits = -1i32;
    let mut i = 0;
    while i < plane_size {
        if data_end - pos < BYTE_GROUP_DECODE_LIMIT {
            return None;
        }

        let mut best_index = 3;
        let mut best_size = measure_group(&plane[i..], bits[best_index]);
        for index in 0..3 {
            let size = measure_group(&plane[i..], bits[index]);
            // favor reusing the previous width on ties, but never over a literal
            if size < best_size
                || (size == best_size && bits[index] == last_bits && bits[best_index] != 8)
            {
                best_index = index;
                best_size = size;
            }
        }

        let group = i / BYTE_GROUP_SIZE;
        out[header + group / 4] |= (best_index as u8) << ((group % 4) * 2);

        let next = encode_group(out, pos, &plane[i..], bits[best_index]);
        debug_assert_eq!(pos + best_size, next);
        pos = next;
        last_bits = bits[best_index];
        i += BYTE_GROUP_SIZE;
    }

    Some(pos)
}

/// Delta-codes byte `k` of every vertex into `buffer`, one byte per vertex.
///
/// The `channel` low bits pick the delta width (8/16/32 bit); width 32 also
/// rotates by the high bits before extracting byte `k`.
fn encode_deltas(
    buffer: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    k: usize,
    channel: i32,
) {
    match channel & 3 {
        0 => encode_deltas_typed::<u8>(
            buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            Delta::Zigzag,
        ),
        1 => encode_deltas_typed::<u16>(
            buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            Delta::Zigzag,
        ),
        2 => encode_deltas_typed::<u32>(
            buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            Delta::XorRotate((channel >> 4) as u32),
        ),
        _ => unreachable!("unsupported channel encoding"),
    }
}

/// Width-specific delta extraction for [`encode_deltas`].
fn encode_deltas_typed<T: DeltaInt>(
    buffer: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    k: usize,
    delta: Delta,
) {
    let aligned_k = k & !(T::BYTES - 1);
    let shift = ((k & (T::BYTES - 1)) * 8) as u32;

    let mut previous = T::from_le(&last_vertex[aligned_k..aligned_k + T::BYTES]);
    for (i, slot) in buffer[..vertex_count].iter_mut().enumerate() {
        let base = i * vertex_size + aligned_k;
        let value = T::from_le(&vertex_data[base..base + T::BYTES]);
        let encoded = match delta {
            Delta::Zigzag => value.wrapping_sub(previous).zigzag(),
            Delta::XorRotate(rot) => value.xor(previous).rotate(rot),
        };
        *slot = encoded.shifted_byte(shift);
        previous = value;
    }
}

/// Estimated packed size of a byte, by its top set bit, for cheap heuristics.
fn estimate_bits(v: u8) -> i32 {
    if v <= 15 {
        if v <= 3 {
            if v == 0 {
                0
            } else {
                2
            }
        } else {
            4
        }
    } else {
        8
    }
}

/// Picks the rotation (0..8) that minimizes the estimated packed size of the
/// 32-bit xor deltas for the group starting at byte `k`.
fn estimate_rotate(
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    k: usize,
    group_size: usize,
) -> i32 {
    let load = |offset: usize| -> u32 {
        u32::from_le_bytes([
            vertex_data[offset],
            vertex_data[offset + 1],
            vertex_data[offset + 2],
            vertex_data[offset + 3],
        ])
    };

    let mut sizes = [0usize; 8];
    let mut offset = k;
    let mut last = load(offset);

    let mut i = 0;
    while i < vertex_count {
        let mut consistency = 0u32;
        let mut j = 0;
        while j < group_size && i + j < vertex_count {
            let v = load(offset);
            consistency |= v ^ last;
            last = v;
            offset += vertex_size;
            j += 1;
        }

        for (rot, size) in sizes.iter_mut().enumerate() {
            let rotated = rotate(consistency, rot as u32);
            *size += (estimate_bits(rotated as u8) + estimate_bits((rotated >> 8) as u8)) as usize;
            *size += (estimate_bits((rotated >> 16) as u8) + estimate_bits((rotated >> 24) as u8))
                as usize;
        }

        i += group_size;
    }

    let mut best = 0;
    for rot in 1..8 {
        if sizes[rot] < sizes[best] {
            best = rot;
        }
    }
    best as i32
}

/// Tuning for [`estimate_channel`]: which blocks to sample and what to try.
struct ChannelSampling {
    block_vertices: usize,
    block_skip: usize,
    max_channel: i32,
    xor_rot: i32,
}

/// Picks the delta width (and rotation flag) that compresses byte group `k`
/// best, sampling every `block_skip`-th block.
fn estimate_channel(
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    k: usize,
    sampling: &ChannelSampling,
) -> i32 {
    let mut block = [0u8; VERTEX_BLOCK_MAX_SIZE];
    let mut last_vertex = [0u8; 256];
    let mut sizes = [0usize; 3];

    let mut i = 0;
    while i < vertex_count {
        let block_size = if i + sampling.block_vertices < vertex_count {
            sampling.block_vertices
        } else {
            vertex_count - i
        };
        let block_size_aligned = (block_size + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

        let src = if i == 0 { 0 } else { (i - 1) * vertex_size };
        last_vertex[..vertex_size].copy_from_slice(&vertex_data[src..src + vertex_size]);

        if block_size < block_size_aligned {
            block[block_size..block_size_aligned].fill(0);
        }

        for channel in 0..sampling.max_channel {
            for j in 0..4 {
                encode_deltas(
                    &mut block,
                    &vertex_data[i * vertex_size..],
                    block_size,
                    vertex_size,
                    &last_vertex,
                    k + j,
                    channel | (sampling.xor_rot << 4),
                );

                let mut ig = 0;
                while ig < block_size {
                    let best = measure_group(&block[ig..], 1)
                        .min(measure_group(&block[ig..], 2))
                        .min(measure_group(&block[ig..], 4))
                        .min(measure_group(&block[ig..], 8));
                    sizes[channel as usize] += best;
                    ig += BYTE_GROUP_SIZE;
                }
            }
        }

        i += sampling.block_vertices * sampling.block_skip;
    }

    let mut best = 0;
    for channel in 1..sampling.max_channel {
        if sizes[channel as usize] < sizes[best as usize] {
            best = channel;
        }
    }

    if best == 2 {
        best | (sampling.xor_rot << 4)
    } else {
        best
    }
}

/// Reports whether every group of a plane is all-zero.
fn control_is_zero(plane: &[u8], plane_size: usize) -> bool {
    let mut i = 0;
    while i < plane_size {
        if !group_is_zero(&plane[i..]) {
            return false;
        }
        i += BYTE_GROUP_SIZE;
    }
    true
}

/// Chooses a version 1 control mode for a plane: 2 (zero), 3 (literal), or 0/1
/// (bit-packed with that control's bit-width table).
fn estimate_control(plane: &[u8], vertex_count: usize, plane_size: usize, level: i32) -> i32 {
    if control_is_zero(plane, plane_size) {
        return 2;
    }
    if level == 0 {
        return 1;
    }

    let header_size = (plane_size / BYTE_GROUP_SIZE).div_ceil(4);
    let mut estimate_0 = header_size;
    let mut estimate_1 = header_size;

    let mut i = 0;
    while i < plane_size {
        let size0 = measure_group(&plane[i..], 0);
        let size1 = measure_group(&plane[i..], 1);
        let size2 = measure_group(&plane[i..], 2);
        let size4 = measure_group(&plane[i..], 4);
        let size8 = measure_group(&plane[i..], 8);

        // both control modes can use 1/2/4 bit; they differ on the 0/8 option
        let size_124 = size1.min(size2).min(size4);
        estimate_0 += size_124.min(size0);
        estimate_1 += size_124.min(size8);
        i += BYTE_GROUP_SIZE;
    }

    if estimate_0 < vertex_count || estimate_1 < vertex_count {
        if estimate_0 < estimate_1 {
            0
        } else {
            1
        }
    } else {
        3
    }
}

/// Constant format selectors for an encode pass: vertex layout, stream version,
/// effort level, and the per-group channel table.
struct EncodeBlock<'a> {
    vertex_size: usize,
    version: i32,
    level: i32,
    channels: &'a [u8],
}

/// Encodes one block of vertices into `out` at `pos`, returning the new position
/// or `None` if `out` is full. Updates `last_vertex` to this block's last vertex.
fn encode_vertex_block(
    out: &mut [u8],
    mut pos: usize,
    vertex_data: &[u8],
    vertex_count: usize,
    last_vertex: &mut [u8],
    format: &EncodeBlock,
) -> Option<usize> {
    let data_end = out.len();
    let vertex_size = format.vertex_size;
    let mut buffer = [0u8; VERTEX_BLOCK_MAX_SIZE];
    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if format.version == 0 {
        0
    } else {
        vertex_size / 4
    };
    if data_end - pos < control_size {
        return None;
    }
    let control = pos;
    pos += control_size;
    out[control..control + control_size].fill(0);

    for k in 0..vertex_size {
        let channel = if format.version == 0 {
            0
        } else {
            format.channels[k / 4] as i32
        };
        encode_deltas(
            &mut buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            channel,
        );

        let mut ctrl = 0;
        if format.version != 0 {
            ctrl = estimate_control(&buffer, vertex_count, vertex_count_aligned, format.level);
            out[control + k / 4] |= (ctrl as u8) << ((k % 4) * 2);
        }

        if ctrl == 3 {
            if data_end - pos < vertex_count {
                return None;
            }
            out[pos..pos + vertex_count].copy_from_slice(&buffer[..vertex_count]);
            pos += vertex_count;
        } else if ctrl != 2 {
            let bits: &[i32] = if format.version == 0 {
                &BITS_V0
            } else {
                &BITS_V1[ctrl as usize..]
            };
            pos = encode_bytes(out, pos, &buffer, vertex_count_aligned, bits)?;
        }
    }

    let last = vertex_size * (vertex_count - 1);
    last_vertex[..vertex_size].copy_from_slice(&vertex_data[last..last + vertex_size]);
    Some(pos)
}

/// Worst-case encoded size in bytes for [`encode_vertex_buffer`].
pub fn encode_vertex_buffer_bound(vertex_count: usize, vertex_size: usize) -> usize {
    debug_assert!(vertex_size > 0 && vertex_size <= 256 && vertex_size.is_multiple_of(4));

    let block_vertices = vertex_block_size(vertex_size);
    let block_count = vertex_count.div_ceil(block_vertices);

    let control_size = vertex_size / 4;
    let header_size = (block_vertices / BYTE_GROUP_SIZE).div_ceil(4);
    let data_size = block_vertices;

    let tail_size = vertex_size + vertex_size / 4;
    let tail_size_min = TAIL_MIN_SIZE_V0.max(TAIL_MIN_SIZE_V1);
    let tail_size_pad = tail_size.max(tail_size_min);

    1 + block_count * vertex_size * (control_size + header_size + data_size) + tail_size_pad
}

/// Compresses a vertex buffer at the default effort and the global version.
///
/// `vertices` holds `vertex_count` vertices of `vertex_size` bytes (a multiple
/// of 4). The stream is written to `buffer` (at least
/// [`encode_vertex_buffer_bound`] large). Returns the byte count, or 0 if the
/// buffer was too small.
pub fn encode_vertex_buffer(
    buffer: &mut [u8],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> usize {
    encode_vertex_buffer_level(
        buffer,
        vertices,
        vertex_count,
        vertex_size,
        ENCODE_DEFAULT_LEVEL,
        ENCODE_VERTEX_VERSION.load(Ordering::Relaxed),
    )
}

/// Compresses a vertex buffer with an explicit effort `level` (0..=9) and format
/// `version` (a negative value uses the global). Otherwise matches
/// [`encode_vertex_buffer`].
pub fn encode_vertex_buffer_level(
    buffer: &mut [u8],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    level: i32,
    version: i32,
) -> usize {
    debug_assert!(vertex_size > 0 && vertex_size <= 256 && vertex_size.is_multiple_of(4));
    debug_assert!((0..=9).contains(&level));

    let version = if version < 0 {
        ENCODE_VERTEX_VERSION.load(Ordering::Relaxed)
    } else {
        version
    };

    let data_end = buffer.len();
    if data_end < 1 {
        return 0;
    }
    buffer[0] = VERTEX_HEADER | version as u8;
    let mut pos = 1;

    let mut first_vertex = [0u8; 256];
    if vertex_count > 0 {
        first_vertex[..vertex_size].copy_from_slice(&vertices[..vertex_size]);
    }
    let mut last_vertex = [0u8; 256];
    last_vertex[..vertex_size].copy_from_slice(&first_vertex[..vertex_size]);

    let block_vertices = vertex_block_size(vertex_size);

    let mut channels = [0u8; 64];
    if version != 0 && level > 1 && vertex_count > 1 {
        let mut k = 0;
        while k < vertex_size {
            let rot = if level >= 3 {
                estimate_rotate(vertices, vertex_count, vertex_size, k, 16)
            } else {
                0
            };
            let sampling = ChannelSampling {
                block_vertices,
                block_skip: 3,
                max_channel: if level >= 3 { 3 } else { 2 },
                xor_rot: rot,
            };
            channels[k / 4] =
                estimate_channel(vertices, vertex_count, vertex_size, k, &sampling) as u8;
            k += 4;
        }
    }

    let format = EncodeBlock {
        vertex_size,
        version,
        level,
        channels: &channels,
    };
    let mut vertex_offset = 0;
    while vertex_offset < vertex_count {
        let block_size = if vertex_offset + block_vertices < vertex_count {
            block_vertices
        } else {
            vertex_count - vertex_offset
        };
        pos = match encode_vertex_block(
            buffer,
            pos,
            &vertices[vertex_offset * vertex_size..],
            block_size,
            &mut last_vertex,
            &format,
        ) {
            Some(p) => p,
            None => return 0,
        };
        vertex_offset += block_size;
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);

    if data_end - pos < tail_size_pad {
        return 0;
    }
    if tail_size < tail_size_pad {
        let padding = tail_size_pad - tail_size;
        buffer[pos..pos + padding].fill(0);
        pos += padding;
    }

    buffer[pos..pos + vertex_size].copy_from_slice(&first_vertex[..vertex_size]);
    pos += vertex_size;

    if version != 0 {
        buffer[pos..pos + vertex_size / 4].copy_from_slice(&channels[..vertex_size / 4]);
        pos += vertex_size / 4;
    }

    pos
}

/// For every 8-bit sentinel mask, the byte-gather shuffle that pulls each
/// escaped lane's replacement from the compact run of overflow bytes.
///
/// Lane `i` holds the running count of set bits below it (its index into the
/// run) when bit `i` is set, and `0x80` (a zeroing shuffle index) when it is
/// clear.
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
const DECODE_BYTES_GROUP_SHUFFLE: [[u8; 8]; 256] = {
    let mut table = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut count = 0u8;
        let mut i = 0usize;
        while i < 8 {
            let set = ((mask >> i) & 1) as u8;
            table[mask][i] = if set != 0 { count } else { 0x80 };
            count += set;
            i += 1;
        }
        mask += 1;
    }
    table
};

/// Per-width control vectors for the vectorized group decoder: the sentinel
/// mask, the byte-replicating shuffle, and the even/odd multipliers that stand
/// in for a variable multi-shift.
///
/// Indexed by [`config_index`]. The 0-bit and 8-bit rows multiply by zero, which
/// is what makes their sentinel compare resolve to all-clear and all-set.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const DECODE_BYTES_GROUP_CONFIG: [[[u8; 16]; 4]; 5] = [
    // 0-bit: sentinel 1 never matches a zero product, so every lane stays zero
    [[1; 16], [128; 16], [0; 16], [0; 16]],
    // 1-bit
    [
        [1; 16],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 64, 0, 16, 0, 4, 0, 0, 1, 64, 0, 16, 0, 4, 0],
        [128, 0, 32, 0, 8, 0, 2, 0, 128, 0, 32, 0, 8, 0, 2, 0],
    ],
    // 2-bit
    [
        [3; 16],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        [4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0],
        [16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1],
    ],
    // 4-bit
    [
        [15; 16],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        [16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    ],
    // 8-bit: sentinel 0 always matches, so every lane comes from the raw bytes
    [[0; 16], [128; 16], [0; 16], [0; 16]],
];

/// Maps a group's bit width to its [`DECODE_BYTES_GROUP_CONFIG`] row and to the
/// byte offset the raw values start at.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn config_index(bits: i32) -> (usize, usize) {
    // the offset is (2 << n) & 15 for n = 0,1,2,3 (1/2/4/8-bit) and n = 4 (0-bit),
    // which wraps to zero for both 0-bit and 8-bit groups
    match bits {
        0 => (0, 0),
        1 => (1, 2),
        2 => (2, 4),
        4 => (3, 8),
        8 => (4, 0),
        _ => unreachable!(),
    }
}

/// The SSSE3 packed-group decoder.
///
/// Unpacks all 16 values at once: the multipliers shift each field into a lane's
/// low byte, a compare against the sentinel finds the escaped values, and a
/// shuffle built from [`DECODE_BYTES_GROUP_SHUFFLE`] gathers their replacements
/// from the overflow bytes.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3,popcnt")]
fn decode_group_ssse3(data: &[u8], pos: usize, out: &mut [u8], out_off: usize, bits: i32) -> usize {
    use crate::simd::x86::{load_u8x16, load_u8x8_low, store_u8x16};
    use core::arch::x86_64::*;

    let (cfg, skip_off) = config_index(bits);
    let config = &DECODE_BYTES_GROUP_CONFIG[cfg];

    // the caller guarantees BYTE_GROUP_DECODE_LIMIT bytes, which covers both
    let head: &[u8; 8] = data[pos..pos + 8].try_into().expect("eight readable");
    let tail: &[u8; 16] = data[pos + skip_off..pos + skip_off + 16]
        .try_into()
        .expect("sixteen readable");

    let selb = load_u8x8_low(head);
    let rest = load_u8x16(tail);

    // replicate each source byte into both halves of a 16-bit lane, then use the
    // high half of a multiply to slide each field down into the low byte
    let selw = _mm_shuffle_epi8(selb, load_u8x16(&config[1]));
    let sel0 = _mm_mulhi_epu16(selw, load_u8x16(&config[2]));
    let sel1 = _mm_mulhi_epu16(selw, load_u8x16(&config[3]));
    let seli = _mm_or_si128(sel0, _mm_slli_epi16::<8>(sel1));

    let sent = load_u8x16(&config[0]);
    let sel = _mm_and_si128(seli, sent);

    let mask = _mm_cmpeq_epi8(sel, sent);
    let mask16 = _mm_movemask_epi8(mask);
    let mask0 = (mask16 & 255) as usize;
    let mask1 = ((mask16 >> 8) & 255) as usize;

    let sm0 = load_u8x8_low(&DECODE_BYTES_GROUP_SHUFFLE[mask0]);
    let sm1 = load_u8x8_low(&DECODE_BYTES_GROUP_SHUFFLE[mask1]);

    // each mask lane is 0x00 or 0xff, so the sum is 255*popcount, whose low byte
    // is -popcount; subtracting it shifts the second half's indices up
    let npops = _mm_sad_epu8(mask, _mm_setzero_si128());
    let sm1r = _mm_sub_epi8(sm1, _mm_shuffle_epi8(npops, _mm_setzero_si128()));
    let shuf = _mm_unpacklo_epi64(sm0, sm1r);

    // the shuffle zeroes the lanes that sel supplies, so oring the two takes
    // each lane from exactly one side
    let result = _mm_or_si128(_mm_shuffle_epi8(rest, shuf), _mm_andnot_si128(mask, sel));

    let dst: &mut [u8; 16] = (&mut out[out_off..out_off + 16])
        .try_into()
        .expect("sixteen writable");
    store_u8x16(dst, result);

    pos + skip_off + (mask16 as u32).count_ones() as usize
}

/// Builds the byte-gather shuffle for a 16-lane sentinel mask split into halves.
///
/// The second half's indices are lifted past however many values the first half
/// already consumed.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_shuffle_mask(mask0: u8, mask1: u8) -> core::arch::wasm32::v128 {
    use crate::simd::wasm::load_u64x1_zero;
    use core::arch::wasm32::*;

    // both indices are u8, so each table lookup is in range
    let sm0 = load_u64x1_zero(&DECODE_BYTES_GROUP_SHUFFLE[mask0 as usize]);
    let sm1 = load_u64x1_zero(&DECODE_BYTES_GROUP_SHUFFLE[mask1 as usize]);
    let sm1r = i8x16_add(sm1, i8x16_splat(mask0.count_ones() as i8));
    i64x2_shuffle::<0, 2>(sm0, sm1r)
}

/// Extracts one bit per lane from a mask whose lanes are all 0x00 or 0xff.
///
/// wasm has no move-mask instruction, so a single multiply gathers the eight
/// high bits of each half into one byte.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_move_mask(mask: core::arch::wasm32::v128) -> (u8, u8) {
    use core::arch::wasm32::*;

    const MAGIC: u64 = 0x0001_0307_0f1f_3f80;
    let lo = (i64x2_extract_lane::<0>(mask) as u64).wrapping_mul(MAGIC) >> 56;
    let hi = (i64x2_extract_lane::<1>(mask) as u64).wrapping_mul(MAGIC) >> 56;
    (lo as u8, hi as u8)
}

/// The wasm SIMD packed-group decoder.
///
/// Each bit width gets its own path: 0-bit and 8-bit are a store and a copy,
/// while 1/2/4-bit unpack the values, compare against the sentinel, and gather
/// the escaped bytes with a swizzle.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_group_simd128(
    data: &[u8],
    pos: usize,
    out: &mut [u8],
    out_off: usize,
    bits: i32,
) -> usize {
    use crate::simd::wasm::{load_u8x16, store_u8x16};
    use core::arch::wasm32::*;

    // the caller guarantees BYTE_GROUP_DECODE_LIMIT readable bytes at pos
    let at = |off: usize| -> &[u8; 16] {
        data[pos + off..pos + off + 16]
            .try_into()
            .expect("sixteen readable")
    };
    let dst: &mut [u8; 16] = (&mut out[out_off..out_off + 16])
        .try_into()
        .expect("sixteen writable");

    match bits {
        0 => {
            store_u8x16(dst, i8x16_splat(0));
            pos
        }
        8 => {
            store_u8x16(dst, load_u8x16(at(0)));
            pos + 16
        }
        1 => {
            // for 1-bit values the packed bytes are themselves the sentinel mask
            let rest = load_u8x16(at(2));
            let (mask0, mask1) = (data[pos], data[pos + 1]);
            let shuf = decode_shuffle_mask(mask0, mask1);
            store_u8x16(dst, i8x16_swizzle(rest, shuf));
            pos + 2 + mask0.count_ones() as usize + mask1.count_ones() as usize
        }
        2 => {
            let sel2 = load_u8x16(at(0));
            let rest = load_u8x16(at(4));

            // spread each packed byte across lanes, two bits at a time
            let sel22 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                i16x8_shr(sel2, 4),
                sel2,
            );
            let sel2222 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                i16x8_shr(sel22, 2),
                sel22,
            );
            let sel = v128_and(sel2222, i8x16_splat(3));

            let mask = i8x16_eq(sel, i8x16_splat(3));
            let (mask0, mask1) = wasm_move_mask(mask);
            let shuf = decode_shuffle_mask(mask0, mask1);
            store_u8x16(dst, v128_bitselect(i8x16_swizzle(rest, shuf), sel, mask));
            pos + 4 + mask0.count_ones() as usize + mask1.count_ones() as usize
        }
        4 => {
            let sel4 = load_u8x16(at(0));
            let rest = load_u8x16(at(8));

            let sel44 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                i16x8_shr(sel4, 4),
                sel4,
            );
            let sel = v128_and(sel44, i8x16_splat(15));

            let mask = i8x16_eq(sel, i8x16_splat(15));
            let (mask0, mask1) = wasm_move_mask(mask);
            let shuf = decode_shuffle_mask(mask0, mask1);
            store_u8x16(dst, v128_bitselect(i8x16_swizzle(rest, shuf), sel, mask));
            pos + 8 + mask0.count_ones() as usize + mask1.count_ones() as usize
        }
        _ => unreachable!(),
    }
}

/// Decodes one packed byte group into `out` at `out_off`, returning the new
/// read position. `pos` indexes the bit-packed bytes; the sentinel-overflow
/// bytes follow them.
fn decode_group(data: &[u8], pos: usize, out: &mut [u8], out_off: usize, bits: i32) -> usize {
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        return decode_group_simd128(data, pos, out, out_off, bits);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if has_ssse3_popcnt() {
            // SAFETY: the feature check above holds.
            #[allow(unsafe_code)]
            return unsafe { decode_group_ssse3(data, pos, out, out_off, bits) };
        }
    }

    #[allow(unreachable_code)]
    decode_group_scalar(data, pos, out, out_off, bits)
}

/// Whether this CPU has the instructions [`decode_group_ssse3`] needs.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn has_ssse3_popcnt() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED
        .get_or_init(|| is_x86_feature_detected!("ssse3") && is_x86_feature_detected!("popcnt"))
}

/// The scalar packed-group decoder.
fn decode_group_scalar(
    data: &[u8],
    mut pos: usize,
    out: &mut [u8],
    out_off: usize,
    bits: i32,
) -> usize {
    match bits {
        0 => {
            out[out_off..out_off + BYTE_GROUP_SIZE].fill(0);
            pos
        }
        8 => {
            out[out_off..out_off + BYTE_GROUP_SIZE]
                .copy_from_slice(&data[pos..pos + BYTE_GROUP_SIZE]);
            pos + BYTE_GROUP_SIZE
        }
        _ => {
            let values_per_byte = 8 / bits as usize;
            let header_bytes = BYTE_GROUP_SIZE / values_per_byte;
            let sentinel = ((1 << bits) - 1) as u8;
            let mut overflow = pos + header_bytes;
            let mut out_index = out_off;

            for _ in 0..header_bytes {
                let mut packed = data[pos];
                pos += 1;
                if bits == 1 {
                    packed = reverse_byte_bits(packed);
                }
                for _ in 0..values_per_byte {
                    let value = packed >> (8 - bits);
                    packed <<= bits;
                    let escaped = data[overflow];
                    out[out_index] = if value == sentinel { escaped } else { value };
                    out_index += 1;
                    overflow += (value == sentinel) as usize;
                }
            }

            overflow
        }
    }
}

/// Decodes a transposed plane from group headers and packed groups, returning
/// the new read position or `None` if the stream runs out.
fn decode_bytes(
    data: &[u8],
    mut pos: usize,
    out: &mut [u8],
    plane_size: usize,
    bits: &[i32],
) -> Option<usize> {
    let data_end = data.len();
    let header_size = (plane_size / BYTE_GROUP_SIZE).div_ceil(4);
    if data_end - pos < header_size {
        return None;
    }
    let header = pos;
    pos += header_size;

    let mut i = 0;

    // Four groups share one bounds check: each consumes at most
    // BYTE_GROUP_DECODE_LIMIT bytes, so the quadruple limit covers all of them.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if has_ssse3_popcnt() {
        while i + BYTE_GROUP_SIZE * 4 <= plane_size && data_end - pos >= BYTE_GROUP_DECODE_LIMIT * 4
        {
            let header_byte = data[header + i / BYTE_GROUP_SIZE / 4];

            // when all four groups are zero-width or all four are literal, a
            // branch plus a bulk move beats running the branchless decoder
            if bits[0] == 0 && header_byte == 0 {
                out[i..i + BYTE_GROUP_SIZE * 4].fill(0);
                i += BYTE_GROUP_SIZE * 4;
                continue;
            }
            if bits[3] == 8 && header_byte == 255 {
                out[i..i + BYTE_GROUP_SIZE * 4]
                    .copy_from_slice(&data[pos..pos + BYTE_GROUP_SIZE * 4]);
                pos += BYTE_GROUP_SIZE * 4;
                i += BYTE_GROUP_SIZE * 4;
                continue;
            }

            for g in 0..4 {
                let selector = ((header_byte >> (g * 2)) & 3) as usize;
                // SAFETY: has_ssse3_popcnt() holds.
                #[allow(unsafe_code)]
                unsafe {
                    pos =
                        decode_group_ssse3(data, pos, out, i + BYTE_GROUP_SIZE * g, bits[selector]);
                }
            }
            i += BYTE_GROUP_SIZE * 4;
        }
    }

    while i < plane_size {
        if data_end - pos < BYTE_GROUP_DECODE_LIMIT {
            return None;
        }
        let group = i / BYTE_GROUP_SIZE;
        let selector = (data[header + group / 4] >> ((group % 4) * 2)) & 3;
        pos = decode_group(data, pos, out, i, bits[selector as usize]);
        i += BYTE_GROUP_SIZE;
    }

    Some(pos)
}

/// Transposes four 16-byte plane rows into vertex-major order.
///
/// After this, lane `n` of `x0..x3` holds the four plane bytes of one vertex.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn transpose8(
    x0: &mut core::arch::x86_64::__m128i,
    x1: &mut core::arch::x86_64::__m128i,
    x2: &mut core::arch::x86_64::__m128i,
    x3: &mut core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::*;

    let t0 = _mm_unpacklo_epi8(*x0, *x1);
    let t1 = _mm_unpackhi_epi8(*x0, *x1);
    let t2 = _mm_unpacklo_epi8(*x2, *x3);
    let t3 = _mm_unpackhi_epi8(*x2, *x3);

    *x0 = _mm_unpacklo_epi16(t0, t2);
    *x1 = _mm_unpackhi_epi16(t0, t2);
    *x2 = _mm_unpacklo_epi16(t1, t3);
    *x3 = _mm_unpackhi_epi16(t1, t3);
}

/// Channel selector for [`decode_deltas4_sse`]: 8-bit zigzag, 16-bit zigzag, or
/// 32-bit rotate-and-xor.
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod chan {
    pub const ZIGZAG8: u8 = 0;
    pub const ZIGZAG16: u8 = 1;
    pub const XOR_ROTATE32: u8 = 2;
}

/// The SSE2 transposed-plane delta decoder.
///
/// Handles 16 vertices per iteration: transposes four plane rows into
/// vertex-major lanes, undoes the channel's transform, then walks the four
/// 32-bit lanes accumulating each vertex against the previous one and writing
/// the result out at the vertex stride.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_deltas4_sse<const CHANNEL: u8>(
    planes: &[u8],
    transposed: &mut [u8],
    vertex_count: usize,
    vertex_count_aligned: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    rot: u32,
) {
    use crate::simd::x86::load_u8x16;
    use core::arch::x86_64::*;

    let mut pi = _mm_cvtsi32_si128(i32::from_le_bytes([
        last_vertex[0],
        last_vertex[1],
        last_vertex[2],
        last_vertex[3],
    ]));

    let shift_l = _mm_cvtsi32_si128(rot as i32);
    let shift_r = _mm_cvtsi32_si128(((32 - rot) & 31) as i32);

    let row = |off: usize| -> __m128i {
        let chunk: &[u8; 16] = planes[off..off + 16].try_into().expect("sixteen readable");
        load_u8x16(chunk)
    };

    let mut savep = 0usize;
    let mut j = 0usize;

    while j < vertex_count_aligned {
        let mut r0 = row(j);
        let mut r1 = row(j + vertex_count);
        let mut r2 = row(j + vertex_count * 2);
        let mut r3 = row(j + vertex_count * 3);

        transpose8(&mut r0, &mut r1, &mut r2, &mut r3);

        for r in [r0, r1, r2, r3] {
            let ru = match CHANNEL {
                chan::ZIGZAG8 => {
                    let xl = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(r, _mm_set1_epi8(1)));
                    let xr = _mm_and_si128(_mm_srli_epi16::<1>(r), _mm_set1_epi8(127));
                    _mm_xor_si128(xl, xr)
                }
                chan::ZIGZAG16 => {
                    let xl =
                        _mm_sub_epi16(_mm_setzero_si128(), _mm_and_si128(r, _mm_set1_epi16(1)));
                    let xr = _mm_srli_epi16::<1>(r);
                    _mm_xor_si128(xl, xr)
                }
                _ => _mm_or_si128(_mm_sll_epi32(r, shift_l), _mm_srl_epi32(r, shift_r)),
            };

            // each 32-bit lane is one vertex's 4 plane bytes
            let lanes = [
                ru,
                _mm_shuffle_epi32::<1>(ru),
                _mm_shuffle_epi32::<2>(ru),
                _mm_shuffle_epi32::<3>(ru),
            ];

            for &t in &lanes {
                pi = match CHANNEL {
                    chan::ZIGZAG8 => _mm_add_epi8(pi, t),
                    chan::ZIGZAG16 => _mm_add_epi16(pi, t),
                    _ => _mm_xor_si128(pi, t),
                };
                let word = _mm_cvtsi128_si32(pi).to_le_bytes();
                transposed[savep..savep + 4].copy_from_slice(&word);
                savep += vertex_size;
            }
        }

        j += 16;
    }
}

/// Transposes four 16-byte plane rows into vertex-major order.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn transpose8_wasm(
    x0: &mut core::arch::wasm32::v128,
    x1: &mut core::arch::wasm32::v128,
    x2: &mut core::arch::wasm32::v128,
    x3: &mut core::arch::wasm32::v128,
) {
    use core::arch::wasm32::*;

    let t0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(*x0, *x1);
    let t1 =
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(*x0, *x1);
    let t2 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(*x2, *x3);
    let t3 =
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(*x2, *x3);

    *x0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(t0, t2);
    *x1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(t0, t2);
    *x2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(t1, t3);
    *x3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(t1, t3);
}

/// The wasm SIMD transposed-plane delta decoder.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_deltas4_wasm<const CHANNEL: u8>(
    planes: &[u8],
    transposed: &mut [u8],
    vertex_count: usize,
    vertex_count_aligned: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    rot: u32,
) {
    use crate::simd::wasm::load_u8x16;
    use core::arch::wasm32::*;

    let mut pi = u32x4_splat(u32::from_le_bytes([
        last_vertex[0],
        last_vertex[1],
        last_vertex[2],
        last_vertex[3],
    ]));

    let row = |off: usize| -> v128 {
        let chunk: &[u8; 16] = planes[off..off + 16].try_into().expect("sixteen readable");
        load_u8x16(chunk)
    };

    let mut savep = 0usize;
    let mut j = 0usize;

    while j < vertex_count_aligned {
        let mut r0 = row(j);
        let mut r1 = row(j + vertex_count);
        let mut r2 = row(j + vertex_count * 2);
        let mut r3 = row(j + vertex_count * 3);

        transpose8_wasm(&mut r0, &mut r1, &mut r2, &mut r3);

        for r in [r0, r1, r2, r3] {
            let ru = match CHANNEL {
                chan::ZIGZAG8 => v128_xor(i8x16_neg(v128_and(r, i8x16_splat(1))), u8x16_shr(r, 1)),
                chan::ZIGZAG16 => v128_xor(i16x8_neg(v128_and(r, i16x8_splat(1))), u16x8_shr(r, 1)),
                _ => v128_or(i32x4_shl(r, rot), u32x4_shr(r, (32 - rot) & 31)),
            };

            // each 32-bit lane is one vertex's 4 plane bytes
            let lanes = [
                ru,
                i32x4_shuffle::<1, 1, 1, 1>(ru, ru),
                i32x4_shuffle::<2, 2, 2, 2>(ru, ru),
                i32x4_shuffle::<3, 3, 3, 3>(ru, ru),
            ];

            for &t in &lanes {
                pi = match CHANNEL {
                    chan::ZIGZAG8 => i8x16_add(pi, t),
                    chan::ZIGZAG16 => i16x8_add(pi, t),
                    _ => v128_xor(pi, t),
                };
                let word = u32x4_extract_lane::<0>(pi).to_le_bytes();
                transposed[savep..savep + 4].copy_from_slice(&word);
                savep += vertex_size;
            }
        }

        j += 16;
    }
}

/// Reconstructs values from transposed byte planes and writes them back as
/// interleaved vertex bytes for one 4-byte group.
#[cfg_attr(
    all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ),
    allow(dead_code)
)]
fn decode_deltas_typed<T: DeltaInt>(
    planes: &[u8],
    transposed: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    delta: Delta,
) {
    let mut plane_off = 0;
    let mut k = 0;
    while k < 4 {
        let mut vertex_offset = k;
        let mut previous = T::from_le(&last_vertex[k..k + T::BYTES]);

        for i in 0..vertex_count {
            let mut bytes = [0u8; 4];
            for (j, slot) in bytes[..T::BYTES].iter_mut().enumerate() {
                *slot = planes[plane_off + i + vertex_count * j];
            }
            let raw = T::from_le(&bytes[..T::BYTES]);
            let value = match delta {
                Delta::Zigzag => raw.unzigzag().wrapping_add(previous),
                Delta::XorRotate(rot) => raw.rotate(rot).xor(previous),
            };
            for j in 0..T::BYTES {
                transposed[vertex_offset + j] = value.byte(j);
            }
            previous = value;
            vertex_offset += vertex_size;
        }

        plane_off += vertex_count * T::BYTES;
        k += T::BYTES;
    }
}

/// Constant format selectors for a decode pass: vertex layout, stream version,
/// and the per-group channel table (absent for version 0).
struct DecodeBlock<'a> {
    vertex_size: usize,
    version: i32,
    channels: Option<&'a [u8]>,
}

/// Decodes one block of vertices into `vertex_data` at `vd_off`, returning the
/// new read position or `None` on a malformed stream. Updates `last_vertex`.
fn decode_vertex_block(
    data: &[u8],
    mut pos: usize,
    vertex_data: &mut [u8],
    vd_off: usize,
    vertex_count: usize,
    last_vertex: &mut [u8],
    format: &DecodeBlock,
) -> Option<usize> {
    let data_end = data.len();
    let vertex_size = format.vertex_size;
    let mut planes = [0u8; VERTEX_BLOCK_MAX_SIZE * 4];
    let mut transposed = [0u8; VERTEX_BLOCK_SIZE_BYTES];
    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if format.version == 0 {
        0
    } else {
        vertex_size / 4
    };
    if data_end - pos < control_size {
        return None;
    }
    let control = pos;
    pos += control_size;

    let mut k = 0;
    while k < vertex_size {
        let control_byte = if format.version == 0 {
            0
        } else {
            data[control + k / 4]
        };

        for j in 0..4 {
            let ctrl = (control_byte >> (j * 2)) & 3;
            let plane = j * vertex_count;

            if ctrl == 3 {
                if data_end - pos < vertex_count {
                    return None;
                }
                planes[plane..plane + vertex_count].copy_from_slice(&data[pos..pos + vertex_count]);
                pos += vertex_count;
            } else if ctrl == 2 {
                planes[plane..plane + vertex_count].fill(0);
            } else {
                let bits: &[i32] = if format.version == 0 {
                    &BITS_V0
                } else {
                    &BITS_V1[ctrl as usize..]
                };
                pos = decode_bytes(data, pos, &mut planes[plane..], vertex_count_aligned, bits)?;
            }
        }

        let channel = if format.version == 0 {
            0
        } else {
            format.channels.expect("version 1 needs channels")[k / 4] as i32
        };
        if !(0..=2).contains(&(channel & 3)) {
            return None;
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            let rot = ((32 - (channel >> 4)) & 31) as u32;
            // SAFETY: SSE2 is part of the x86_64 baseline, so entering the vector
            // path is always sound here.
            #[allow(unsafe_code)]
            unsafe {
                match channel & 3 {
                    0 => decode_deltas4_sse::<{ chan::ZIGZAG8 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                    1 => decode_deltas4_sse::<{ chan::ZIGZAG16 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                    _ => decode_deltas4_sse::<{ chan::XOR_ROTATE32 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                }
            }
        }

        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        {
            let rot = ((32 - (channel >> 4)) & 31) as u32;
            {
                match channel & 3 {
                    0 => decode_deltas4_wasm::<{ chan::ZIGZAG8 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                    1 => decode_deltas4_wasm::<{ chan::ZIGZAG16 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                    _ => decode_deltas4_wasm::<{ chan::XOR_ROTATE32 }>(
                        &planes,
                        &mut transposed[k..],
                        vertex_count,
                        vertex_count_aligned,
                        vertex_size,
                        &last_vertex[k..],
                        rot,
                    ),
                }
            }
        }

        #[cfg(not(all(
            feature = "simd",
            any(
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        match channel & 3 {
            0 => decode_deltas_typed::<u8>(
                &planes,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                Delta::Zigzag,
            ),
            1 => decode_deltas_typed::<u16>(
                &planes,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                Delta::Zigzag,
            ),
            _ => decode_deltas_typed::<u32>(
                &planes,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                Delta::XorRotate(((32 - (channel >> 4)) & 31) as u32),
            ),
        }

        k += 4;
    }

    let span = vertex_count * vertex_size;
    vertex_data[vd_off..vd_off + span].copy_from_slice(&transposed[..span]);

    let last = vertex_size * (vertex_count - 1);
    last_vertex[..vertex_size].copy_from_slice(&transposed[last..last + vertex_size]);

    Some(pos)
}

/// Reads the format version of an encoded vertex stream, or `None` if the header
/// is absent or names an unsupported version.
pub fn decode_vertex_version(buffer: &[u8]) -> Option<i32> {
    let &header = buffer.first()?;
    if (header & 0xf0) != VERTEX_HEADER {
        return None;
    }
    let version = (header & 0x0f) as i32;
    if version > DECODE_VERTEX_VERSION {
        return None;
    }
    Some(version)
}

/// Decompresses a vertex buffer produced by [`encode_vertex_buffer`].
///
/// `destination` receives `vertex_count` vertices of `vertex_size` bytes.
/// `buffer` is the encoded stream.
pub fn decode_vertex_buffer(
    destination: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    buffer: &[u8],
) -> Result<(), DecodeError> {
    debug_assert!(vertex_size > 0 && vertex_size <= 256 && vertex_size.is_multiple_of(4));

    let data_end = buffer.len();
    if data_end < 1 {
        return Err(DecodeError::BufferSize);
    }
    let header = buffer[0];
    let mut pos = 1;
    if (header & 0xf0) != VERTEX_HEADER {
        return Err(DecodeError::Header);
    }
    let version = (header & 0x0f) as i32;
    if version > DECODE_VERTEX_VERSION {
        return Err(DecodeError::Header);
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);
    if data_end - pos < tail_size_pad {
        return Err(DecodeError::BufferSize);
    }

    let tail = data_end - tail_size;
    let mut last_vertex = [0u8; 256];
    last_vertex[..vertex_size].copy_from_slice(&buffer[tail..tail + vertex_size]);
    let channels: Option<&[u8]> = if version == 0 {
        None
    } else {
        Some(&buffer[tail + vertex_size..])
    };

    let block_vertices = vertex_block_size(vertex_size);
    let format = DecodeBlock {
        vertex_size,
        version,
        channels,
    };
    let mut vertex_offset = 0;
    while vertex_offset < vertex_count {
        let block_size = if vertex_offset + block_vertices < vertex_count {
            block_vertices
        } else {
            vertex_count - vertex_offset
        };
        pos = decode_vertex_block(
            buffer,
            pos,
            destination,
            vertex_offset * vertex_size,
            block_size,
            &mut last_vertex,
            &format,
        )
        .ok_or(DecodeError::BufferSize)?;
        vertex_offset += block_size;
    }

    if data_end - pos != tail_size_pad {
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
        fn meshopt_encodeVertexBufferLevel(
            buffer: *mut u8,
            buffer_size: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
            level: i32,
            version: i32,
        ) -> usize;
        fn meshopt_encodeVertexBufferBound(vertex_count: usize, vertex_size: usize) -> usize;
        fn meshopt_decodeVertexVersion(buffer: *const u8, buffer_size: usize) -> i32;
        fn meshopt_decodeVertexBuffer(
            destination: *mut u8,
            vertex_count: usize,
            vertex_size: usize,
            buffer: *const u8,
            buffer_size: usize,
        ) -> i32;
    }

    /// Builds vertices whose consecutive deltas are small, so the codec exercises
    /// its narrow bit widths, rotations, and channels rather than only literals.
    fn random_vertices(rng: &mut ChaCha8Rng, vertex_count: usize, vertex_size: usize) -> Vec<u8> {
        let mut data = vec![0u8; vertex_count * vertex_size];
        let mut current = vec![0u8; vertex_size];
        for b in current.iter_mut() {
            *b = rng.gen();
        }
        for vertex in 0..vertex_count {
            for k in 0..vertex_size {
                if rng.gen_bool(0.3) {
                    current[k] = current[k].wrapping_add(rng.gen_range(0u8..4).wrapping_sub(2));
                }
                data[vertex * vertex_size + k] = current[k];
            }
        }
        data
    }

    /// The vertex encoder is byte-identical to the reference across every
    /// compression level (0 to 3) and both versions, the round-trip is exactly
    /// lossless, and the decoder agrees with the reference decoder.
    #[test]
    fn encode_decode_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(120);
        for _ in 0..1500 {
            let vertex_size = rng.gen_range(1usize..=16) * 4;
            let vertex_count = rng.gen_range(0usize..=600);
            let vertices = random_vertices(&mut rng, vertex_count, vertex_size);
            let version = rng.gen_range(0i32..=1);
            let level = rng.gen_range(0i32..=3);

            let bound = encode_vertex_buffer_bound(vertex_count, vertex_size);
            assert_eq!(bound, unsafe {
                meshopt_encodeVertexBufferBound(vertex_count, vertex_size)
            });

            let mut got = vec![0u8; bound];
            let got_len = encode_vertex_buffer_level(
                &mut got,
                &vertices,
                vertex_count,
                vertex_size,
                level,
                version,
            );

            let mut want = vec![0u8; bound];
            let want_len = unsafe {
                meshopt_encodeVertexBufferLevel(
                    want.as_mut_ptr(),
                    want.len(),
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                    level,
                    version,
                )
            };

            assert_eq!(
                got_len, want_len,
                "vs={vertex_size} vc={vertex_count} level={level} version={version}"
            );
            assert_eq!(
                got[..got_len],
                want[..want_len],
                "vs={vertex_size} vc={vertex_count} level={level} version={version}"
            );

            if got_len == 0 {
                continue;
            }
            let encoded = &got[..got_len];

            assert_eq!(decode_vertex_version(encoded), Some(version));
            assert_eq!(
                unsafe { meshopt_decodeVertexVersion(encoded.as_ptr(), encoded.len()) },
                version
            );

            // the vertex codec is exactly lossless, so a decode reproduces input
            let mut decoded = vec![0u8; vertex_count * vertex_size];
            decode_vertex_buffer(&mut decoded, vertex_count, vertex_size, encoded).unwrap();
            assert_eq!(decoded, vertices);

            // and our decode agrees with the C decoder on the same buffer
            let mut oracle_decoded = vec![0u8; vertex_count * vertex_size];
            let code = unsafe {
                meshopt_decodeVertexBuffer(
                    oracle_decoded.as_mut_ptr(),
                    vertex_count,
                    vertex_size,
                    encoded.as_ptr(),
                    encoded.len(),
                )
            };
            assert_eq!(code, 0);
            assert_eq!(oracle_decoded, decoded);
        }
    }
}
