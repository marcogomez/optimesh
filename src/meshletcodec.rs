//! Compression of a single meshlet: its local triangle index buffer and its
//! vertex indirection table.
//!
//! Triangles are coded against a small rolling edge cache as 4-bit codes plus a
//! few escape bytes, and the vertex table is delta-coded with a grouped varint.
//! The layout places the variable data first and the fixed-size codes and
//! control bytes at the end, with a small gap so a decoder may safely over-read.

/// Enters the vectorized vertex decoder, or returns `None` when this CPU has no
/// path for it and the caller must fall back to the scalar decoder.
///
/// This is the only place the vertex kernels are entered, so it is the only
/// place their target-feature obligation has to be discharged.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn decode_vertices_u32_dispatch(
    out: &mut [u32],
    ctrl: &[u8],
    data: &[u8],
    data_pos: usize,
    bound: usize,
    vertex_count: usize,
) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_sse41() {
            return None;
        }
        // SAFETY: the feature check above holds.
        #[allow(unsafe_code)]
        return Some(unsafe {
            decode_vertices_u32_sse41(out, ctrl, data, data_pos, bound, vertex_count)
        });
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        #[allow(unsafe_code)]
        Some(unsafe { decode_vertices_u32_neon(out, ctrl, data, data_pos, bound, vertex_count) })
    }
}

/// Enters the vectorized triangle decoder, or returns `None` when this CPU has
/// no path for it and the caller must fall back to the scalar decoder.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn decode_triangles_u32_dispatch(
    out: &mut [u32],
    codes: &[u8],
    extra: &[u8],
    extra_pos: usize,
    bound: usize,
    triangle_count: usize,
) -> Option<Option<usize>> {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_sse41() {
            return None;
        }
        // SAFETY: the feature check above holds.
        #[allow(unsafe_code)]
        return Some(unsafe {
            decode_triangles_u32_sse41(out, codes, extra, extra_pos, bound, triangle_count)
        });
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        #[allow(unsafe_code)]
        Some(unsafe {
            decode_triangles_u32_neon(out, codes, extra, extra_pos, bound, triangle_count)
        })
    }
}

/// Output index type for a decoded vertex indirection table.
pub trait MeshletVertex: Copy {
    /// Narrows a decoded 32-bit index to the output type.
    fn from_index(value: u32) -> Self;

    /// Runs the vectorized decoder for this output type, or returns `None` when
    /// the caller must fall back to the scalar path.
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[doc(hidden)]
    fn decode_simd(
        _out: &mut [Self],
        _ctrl: &[u8],
        _data: &[u8],
        _data_pos: usize,
        _bound: usize,
        _vertex_count: usize,
    ) -> Option<Option<usize>> {
        None
    }
}

impl MeshletVertex for u32 {
    fn from_index(value: u32) -> Self {
        value
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn decode_simd(
        out: &mut [u32],
        ctrl: &[u8],
        data: &[u8],
        data_pos: usize,
        bound: usize,
        vertex_count: usize,
    ) -> Option<Option<usize>> {
        decode_vertices_u32_dispatch(out, ctrl, data, data_pos, bound, vertex_count)
    }
}

impl MeshletVertex for u16 {
    fn from_index(value: u32) -> Self {
        value as u16
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn decode_simd(
        out: &mut [u16],
        ctrl: &[u8],
        data: &[u8],
        data_pos: usize,
        bound: usize,
        vertex_count: usize,
    ) -> Option<Option<usize>> {
        // the kernel writes 32-bit lanes, so decode through a word scratch and
        // narrow rather than storing out of range
        let mut words = [0u32; 256];
        let result = decode_vertices_u32_dispatch(
            &mut words[..vertex_count],
            ctrl,
            data,
            data_pos,
            bound,
            vertex_count,
        )?;

        if result.is_some() {
            for (slot, &word) in out[..vertex_count].iter_mut().zip(&words[..vertex_count]) {
                *slot = word as u16;
            }
        }
        Some(result)
    }
}

/// Output type for a decoded triangle: either one packed 32-bit word
/// (`a | b<<8 | c<<16`, written per triangle) or three bytes per triangle.
pub trait MeshletTriangle: Copy {
    /// Writes triangle `index` from its internal packed word (bytes `c a b c`
    /// from low to high); the decoded triangle is the top three bytes `a b c`.
    fn write_packed(out: &mut [Self], index: usize, packed: u32);

    /// Runs the vectorized decoder for this output type, or returns `None` when
    /// the caller must fall back to the scalar path.
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[doc(hidden)]
    fn decode_simd(
        _out: &mut [Self],
        _codes: &[u8],
        _extra: &[u8],
        _extra_pos: usize,
        _bound: usize,
        _triangle_count: usize,
    ) -> Option<Option<usize>> {
        None
    }
}

impl MeshletTriangle for u32 {
    fn write_packed(out: &mut [u32], index: usize, packed: u32) {
        out[index] = packed >> 8;
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn decode_simd(
        out: &mut [u32],
        codes: &[u8],
        extra: &[u8],
        extra_pos: usize,
        bound: usize,
        triangle_count: usize,
    ) -> Option<Option<usize>> {
        decode_triangles_u32_dispatch(out, codes, extra, extra_pos, bound, triangle_count)
    }
}

impl MeshletTriangle for u8 {
    fn write_packed(out: &mut [u8], index: usize, packed: u32) {
        out[index * 3] = (packed >> 8) as u8;
        out[index * 3 + 1] = (packed >> 16) as u8;
        out[index * 3 + 2] = (packed >> 24) as u8;
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn decode_simd(
        out: &mut [u8],
        codes: &[u8],
        extra: &[u8],
        extra_pos: usize,
        bound: usize,
        triangle_count: usize,
    ) -> Option<Option<usize>> {
        // the kernel writes 32-bit lanes, so decode through a word scratch and
        // narrow to three bytes per triangle rather than writing out of range
        let mut words = [0u32; 256];
        let result = decode_triangles_u32_dispatch(
            &mut words[..triangle_count],
            codes,
            extra,
            extra_pos,
            bound,
            triangle_count,
        )?;

        if result.is_some() {
            for (i, &word) in words[..triangle_count].iter().enumerate() {
                out[i * 3] = word as u8;
                out[i * 3 + 1] = (word >> 8) as u8;
                out[i * 3 + 2] = (word >> 16) as u8;
            }
        }
        Some(result)
    }
}

/// Why decoding a meshlet failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The buffer is too small or ran out mid-stream.
    BufferSize,
    /// Decoding did not consume the stream exactly, so it is corrupt.
    ExtraData,
}

/// Per code byte (two triangle codes), the shuffle that rolls the decoder state
/// forward, and how many escape bytes the pair consumes.
///
/// Each entry packs two things into 16 bytes: bytes 0 to 5 are the `next`
/// increments for state lanes 10 to 15, and bytes 6 to 15 are the shuffle
/// indices for state lanes 6 to 15. Lanes 0 to 5 are refilled from the escape
/// bytes every step, so their shuffle indices are never needed and that space
/// carries the increments instead.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
const DECODE_TABLE_MASKS: ([[u8; 16]; 256], [u8; 256]) = {
    let mut masks = [[0u8; 16]; 256];
    let mut extras = [0u8; 256];

    let mut code = 0usize;
    while code < 256 {
        let mut shuf = [0u8; 16];
        let mut next = [0u8; 16];
        let mut extra = 0i32;
        let mut nextoff = 0i32;

        // lanes 6 to 8 always hold the previously decoded triangle, and lane 15
        // carries the running `next` index
        shuf[6] = 12;
        shuf[7] = 13;
        shuf[8] = 14;
        shuf[15] = 15;

        let mut k = 0usize;
        while k < 2 {
            let tri = (code >> (k * 4)) & 0xf;

            if tri < 12 {
                if k == 1 && tri / 4 == 0 {
                    // the edge comes from the triangle decoded a moment ago, so
                    // copy its shuffle/increment rather than reaching into history
                    let s0 = if tri & 2 != 0 { 2 } else { 0 };
                    let s1 = if tri & 2 != 0 { 1 } else { 2 };
                    shuf[9 + k * 3] = shuf[9 + s0];
                    next[9 + k * 3] = next[9 + s0];
                    shuf[10 + k * 3] = shuf[9 + s1];
                    next[10 + k * 3] = next[9 + s1];
                } else {
                    // reuse from history, offset because tri0 consumed the last entry
                    let trioff = 6 + k * 3 + (2 - tri / 4) * 3;
                    shuf[9 + k * 3] = (trioff + if tri & 2 != 0 { 2 } else { 0 }) as u8;
                    shuf[10 + k * 3] = (trioff + if tri & 2 != 0 { 1 } else { 2 }) as u8;
                }

                // third vertex is either the running next or an escape byte
                let ec = (tri & 1) as i32;
                shuf[11 + k * 3] = if ec != 0 { extra as u8 } else { 15 };
                next[11 + k * 3] = if ec != 0 { 0 } else { nextoff as u8 };
                extra += ec;
                nextoff += 1 - ec;
            } else {
                // restart: each of the three vertices is next or an escape byte
                let mut j = 0usize;
                while j < 3 {
                    let ec = (tri > 12 + j) as i32;
                    shuf[9 + k * 3 + j] = if ec != 0 { extra as u8 } else { 15 };
                    next[9 + k * 3 + j] = if ec != 0 { 0 } else { nextoff as u8 };
                    extra += ec;
                    nextoff += 1 - ec;
                    j += 1;
                }
            }
            k += 1;
        }

        next[15] = nextoff as u8;

        let mut j = 0usize;
        while j < 6 {
            masks[code][j] = next[10 + j];
            j += 1;
        }
        let mut j = 0usize;
        while j < 10 {
            masks[code][6 + j] = shuf[6 + j];
            j += 1;
        }
        extras[code] = extra as u8;
        code += 1;
    }

    (masks, extras)
};

/// Per control byte, the shuffle that expands four 0-to-4 byte varints into four
/// 32-bit lanes, and how many bytes the group consumed.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
const DECODE_TABLE_VERTS: ([[u8; 16]; 256], [u8; 256]) = {
    let mut verts = [[0u8; 16]; 256];
    let mut lengths = [0u8; 256];

    let mut i = 0usize;
    while i < 256 {
        let mut shuf = [0u8; 16];
        let mut offset = 0usize;

        let mut k = 0usize;
        while k < 4 {
            let code = ((i >> k) & 1) | ((i >> (k + 3)) & 2);
            // the all-ones control is the escape that stores four full bytes
            let length = if i == 0xff { 4 } else { code };

            let mut b = 0usize;
            while b < 4 {
                // 0x80 zeroes the lane instead of selecting a byte
                shuf[k * 4 + b] = if length > b { (offset + b) as u8 } else { 0x80 };
                b += 1;
            }
            offset += length;
            k += 1;
        }

        verts[i] = shuf;
        lengths[i] = offset as u8;
        i += 1;
    }

    (verts, lengths)
};

/// Triangle corner rotations, indexed as `ROTATIONS[r..r + 3]`.
const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];

/// An 8-entry ring of recently emitted directed edges.
struct EdgeFifo {
    data: [[u32; 2]; 8],
    offset: usize,
}

impl EdgeFifo {
    /// A ring with every slot marked empty.
    fn new() -> Self {
        EdgeFifo {
            data: [[u32::MAX; 2]; 8],
            offset: 0,
        }
    }

    /// Returns the packed (distance, rotation) of a reusable edge for triangle
    /// `(a, b, c)`, or -1 if none of the ring edges match.
    fn find(&self, a: u32, b: u32, c: u32) -> i32 {
        for i in 0..8 {
            let slot = (self.offset.wrapping_sub(1).wrapping_sub(i)) & 7;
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

    /// Records directed edge `a->b` as the newest entry, overwriting the oldest
    /// slot once the ring is full.
    fn push(&mut self, a: u32, b: u32) {
        self.data[self.offset] = [a, b];
        self.offset = (self.offset + 1) & 7;
    }
}

/// Chooses the rotation that puts the largest vertex index last, to line it up
/// with the implicit "next vertex" sequence.
fn rotate_triangle(a: u32, b: u32, c: u32) -> usize {
    if a > b && a > c {
        1
    } else if b > c {
        2
    } else {
        0
    }
}

/// Encodes the triangle index buffer into 4-bit `codes` plus escape `extra`
/// bytes, returning the number of extra bytes written.
fn encode_triangles(
    codes: &mut [u8],
    extra: &mut [u8],
    triangles: &[u8],
    triangle_count: usize,
) -> usize {
    let mut fifo = EdgeFifo::new();
    let mut next = 0u32;
    codes[..triangle_count.div_ceil(2)].fill(0);

    let mut extra_pos = 0;
    for i in 0..triangle_count {
        let t = [
            triangles[i * 3] as u32,
            triangles[i * 3 + 1] as u32,
            triangles[i * 3 + 2] as u32,
        ];

        let edge = fifo.find(t[0], t[1], t[2]);
        if edge >= 0 && (edge >> 2) < 6 {
            let order = &ROTATIONS[(edge & 3) as usize..];
            let a = t[order[0]];
            let b = t[order[1]];
            let c = t[order[2]];

            let new_c = if c == next {
                next += 1;
                0
            } else {
                1
            };
            let code = (edge >> 2) * 2 + new_c;
            codes[i / 2] |= (code << ((i & 1) * 4)) as u8;

            if new_c != 0 {
                extra[extra_pos] = c as u8;
                extra_pos += 1;
            }
            fifo.push(c, b);
            fifo.push(a, c);
        } else {
            let order = &ROTATIONS[rotate_triangle(t[0], t[1], t[2])..];
            let a = t[order[0]];
            let b = t[order[1]];
            let c = t[order[2]];

            // the implicit next indices form a suffix: once a corner takes the
            // running `next`, the rest of the triangle does too, so the explicit
            // corners are a prefix
            let new_a = if a == next && b == next + 1 && c == next + 2 {
                next += 1;
                0
            } else {
                1
            };
            let new_b = if b == next && c == next + 1 {
                next += 1;
                0
            } else {
                1
            };
            let new_c = if c == next {
                next += 1;
                0
            } else {
                1
            };
            debug_assert!(new_a == 1 || new_b == 0);
            debug_assert!(new_b == 1 || new_c == 0);

            let code = 12 + (new_a + new_b + new_c);
            codes[i / 2] |= (code << ((i & 1) * 4)) as u8;

            if new_a != 0 {
                extra[extra_pos] = a as u8;
                extra_pos += 1;
            }
            if new_b != 0 {
                extra[extra_pos] = b as u8;
                extra_pos += 1;
            }
            if new_c != 0 {
                extra[extra_pos] = c as u8;
                extra_pos += 1;
            }
            fifo.push(c, b);
            fifo.push(a, c);
        }
    }

    extra_pos
}

/// Encodes the vertex indirection table as a grouped varint with a 2-bit length
/// per value in `ctrl`, returning the number of data bytes written.
fn encode_vertices(
    ctrl: &mut [u8],
    data: &mut [u8],
    vertices: &[u32],
    vertex_count: usize,
) -> usize {
    ctrl[..vertex_count.div_ceil(4)].fill(0);

    let mut data_pos = 0;
    let mut last = u32::MAX;

    let mut i = 0;
    while i < vertex_count {
        let mut group = [0u32; 4];
        let mut k = 0;
        while k < 4 && i + k < vertex_count {
            // bias the delta by -1 so a +1 step (the common case) becomes 0, then
            // zigzag so small negative deltas stay small
            let delta = vertices[i + k].wrapping_sub(last).wrapping_sub(1);
            group[k] = (delta << 1) ^ (((delta as i32) >> 31) as u32);
            last = vertices[i + k];
            k += 1;
        }

        // four bytes for every value when any needs four, or when all four need
        // three: an all-threes group sets the control byte to 0xff, which is the
        // escape reserved for four full 4-byte values
        let use_four = (group[0] | group[1] | group[2] | group[3]) > 0xffffff
            || (group[0] > 0xffff && group[1] > 0xffff && group[2] > 0xffff && group[3] > 0xffff);

        for (k, &value) in group.iter().enumerate() {
            let code = if use_four {
                3
            } else if value == 0 {
                0
            } else if value < 256 {
                1
            } else if value < 65536 {
                2
            } else {
                3
            };

            if code > 0 {
                data[data_pos] = value as u8;
                data_pos += 1;
            }
            if code > 1 {
                data[data_pos] = (value >> 8) as u8;
                data_pos += 1;
            }
            if code > 2 {
                data[data_pos] = (value >> 16) as u8;
                data_pos += 1;
            }
            if use_four {
                data[data_pos] = (value >> 24) as u8;
                data_pos += 1;
            }

            // split the 2-bit length into two nibbles for denser packing
            ctrl[i / 4] |= ((code & 1) << k) as u8 | ((code >> 1) << (k + 4)) as u8;
        }

        i += 4;
    }

    data_pos
}

/// Rolls the triangle decoder state forward by one code byte on NEON.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_triangle_group_neon(
    state: core::arch::aarch64::uint8x16_t,
    code: u8,
    extra: &[u8],
    extra_pos: &mut usize,
) -> core::arch::aarch64::uint8x16_t {
    use crate::simd::neon::{load_u8x16, load_u8x8};
    use core::arch::aarch64::*;

    let shuf = load_u8x16(&DECODE_TABLE_MASKS.0[code as usize]);
    // the increments live in bytes 0..5, so slide them up to lanes 10..15
    let next = vextq_u8::<6>(vdupq_n_u8(0), shuf);

    // only the low 6 bytes are consumed, but the load takes 8; pad rather than
    // rely on the stream's trailing gap
    let mut window = [0u8; 8];
    let avail = (extra.len() - *extra_pos).min(8);
    window[..avail].copy_from_slice(&extra[*extra_pos..*extra_pos + avail]);
    let ext = vcombine_u8(load_u8x8(&window), vdup_n_u8(0));

    // refill lanes 0..5 from the escape bytes
    let sel = vcombine_u8(vcreate_u8(0xffff_ffff_ffff), vdup_n_u8(0));
    let state = vbslq_u8(sel, ext, state);
    let state = vaddq_u8(vqtbl1q_u8(state, shuf), next);

    *extra_pos += DECODE_TABLE_MASKS.1[code as usize] as usize;
    state
}

/// The NEON triangle decoder, writing one packed 32-bit index word per triangle.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_triangles_u32_neon(
    triangles: &mut [u32],
    codes: &[u8],
    extra: &[u8],
    mut extra_pos: usize,
    bound: usize,
    triangle_count: usize,
) -> Option<usize> {
    use crate::simd::neon::{load_u8x16, store_u32x2};
    use core::arch::aarch64::*;

    // gathers tri0 from lanes 9..11 and tri1 from lanes 12..14, zero padded
    const REPACK: [u8; 16] = [9, 10, 11, 0xff, 12, 13, 14, 0xff, 0, 0, 0, 0, 0, 0, 0, 0];
    let repack = load_u8x16(&REPACK);
    let mut state = vdupq_n_u8(0);

    let groups = triangle_count / 2;
    for (i, &code) in codes.iter().take(groups).enumerate() {
        if extra_pos > bound {
            return None;
        }
        state = decode_triangle_group_neon(state, code, extra, &mut extra_pos);
        let r = vreinterpretq_u32_u8(vqtbl1q_u8(state, repack));
        let slot: &mut [u32; 2] = (&mut triangles[i * 2..i * 2 + 2])
            .try_into()
            .expect("two writable");
        store_u32x2(slot, vget_low_u32(r));
    }

    if triangle_count & 1 != 0 {
        if extra_pos > bound {
            return None;
        }
        state = decode_triangle_group_neon(state, codes[groups], extra, &mut extra_pos);
        let r = vreinterpretq_u32_u8(vqtbl1q_u8(state, repack));
        triangles[triangle_count & !1] = vgetq_lane_u32::<0>(r);
    }

    Some(extra_pos)
}

/// Decodes four vertex indices from one control byte on NEON.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_vertex_group_neon(
    last: core::arch::aarch64::uint32x4_t,
    code: u8,
    data: &[u8],
    data_pos: &mut usize,
) -> core::arch::aarch64::uint32x4_t {
    use crate::simd::neon::load_u8x16;
    use core::arch::aarch64::*;

    // the group reads at most 16 bytes, but the stream may end sooner
    let mut window = [0u8; 16];
    let avail = (data.len() - *data_pos).min(16);
    window[..avail].copy_from_slice(&data[*data_pos..*data_pos + avail]);

    let word = load_u8x16(&window);
    let shuf = load_u8x16(&DECODE_TABLE_VERTS.0[code as usize]);
    let v = vreinterpretq_u32_u8(vqtbl1q_u8(word, shuf));

    // unzigzag, then bias by one: a delta of zero is not representable
    let xl = vsubq_u32(vdupq_n_u32(0), vandq_u32(v, vdupq_n_u32(1)));
    let xr = vshrq_n_u32::<1>(v);
    let mut x = vaddq_u32(veorq_u32(xl, xr), vdupq_n_u32(1));

    // prefix sum across the four lanes
    x = vaddq_u32(x, vextq_u32::<2>(vdupq_n_u32(0), x));
    x = vaddq_u32(x, vextq_u32::<3>(vdupq_n_u32(0), x));
    x = vaddq_u32(x, vdupq_n_u32(vgetq_lane_u32::<3>(last)));

    *data_pos += DECODE_TABLE_VERTS.1[code as usize] as usize;
    x
}

/// The NEON vertex indirection decoder.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_vertices_u32_neon(
    vertices: &mut [u32],
    ctrl: &[u8],
    data: &[u8],
    mut data_pos: usize,
    bound: usize,
    vertex_count: usize,
) -> Option<usize> {
    use crate::simd::neon::store_u32x4;
    use core::arch::aarch64::*;

    // the first delta is relative to -1, so the first index starts at 0
    let mut last = vdupq_n_u32(u32::MAX);

    let groups = vertex_count / 4;
    for (i, &code) in ctrl.iter().take(groups).enumerate() {
        if data_pos > bound {
            return None;
        }
        last = decode_vertex_group_neon(last, code, data, &mut data_pos);
        let slot: &mut [u32; 4] = (&mut vertices[i * 4..i * 4 + 4])
            .try_into()
            .expect("four writable");
        store_u32x4(slot, last);
    }

    if vertex_count & 3 != 0 {
        if data_pos > bound {
            return None;
        }
        last = decode_vertex_group_neon(last, ctrl[groups], data, &mut data_pos);

        let tail = vertex_count & !3;
        vertices[tail] = vgetq_lane_u32::<0>(last);
        if vertex_count & 3 > 1 {
            vertices[tail + 1] = vgetq_lane_u32::<1>(last);
        }
        if vertex_count & 3 > 2 {
            vertices[tail + 2] = vgetq_lane_u32::<2>(last);
        }
    }

    Some(data_pos)
}

/// Whether this CPU has the instructions the meshlet kernels need.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn has_sse41() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| is_x86_feature_detected!("sse4.1"))
}

/// Decodes four vertex indices from one control byte.
///
/// A single shuffle expands the four 0-to-4 byte varints into 32-bit lanes, then
/// an unzigzag, a two-step prefix sum, and a broadcast of the previous group's
/// last index turn the deltas back into absolute indices.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn decode_vertex_group(
    last: core::arch::x86_64::__m128i,
    code: u8,
    data: &[u8],
    data_pos: &mut usize,
) -> core::arch::x86_64::__m128i {
    use crate::simd::x86::load_u8x16;
    use core::arch::x86_64::*;

    // the group reads at most 16 bytes, but the stream may end sooner
    let mut window = [0u8; 16];
    let avail = (data.len() - *data_pos).min(16);
    window[..avail].copy_from_slice(&data[*data_pos..*data_pos + avail]);

    let word = load_u8x16(&window);
    let shuf = load_u8x16(&DECODE_TABLE_VERTS.0[code as usize]);
    let v = _mm_shuffle_epi8(word, shuf);

    // unzigzag, then bias by one: a delta of zero is not representable
    let xl = _mm_sub_epi32(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi32(1)));
    let xr = _mm_srli_epi32::<1>(v);
    let mut x = _mm_add_epi32(_mm_xor_si128(xl, xr), _mm_set1_epi32(1));

    // prefix sum across the four lanes
    x = _mm_add_epi32(x, _mm_slli_si128::<8>(x));
    x = _mm_add_epi32(x, _mm_slli_si128::<4>(x));
    x = _mm_add_epi32(x, _mm_shuffle_epi32::<0xff>(last));

    *data_pos += DECODE_TABLE_VERTS.1[code as usize] as usize;
    x
}

/// The SSE4.1 vertex indirection decoder.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn decode_vertices_u32_sse41(
    vertices: &mut [u32],
    ctrl: &[u8],
    data: &[u8],
    mut data_pos: usize,
    bound: usize,
    vertex_count: usize,
) -> Option<usize> {
    use crate::simd::x86::store_u32x4;
    use core::arch::x86_64::*;

    // the first delta is relative to -1, so the first index starts at 0
    let mut last = _mm_set1_epi32(-1);

    let groups = vertex_count / 4;
    for (i, &code) in ctrl.iter().take(groups).enumerate() {
        if data_pos > bound {
            return None;
        }
        last = decode_vertex_group(last, code, data, &mut data_pos);
        let slot: &mut [u32; 4] = (&mut vertices[i * 4..i * 4 + 4])
            .try_into()
            .expect("four writable");
        store_u32x4(slot, last);
    }

    if vertex_count & 3 != 0 {
        if data_pos > bound {
            return None;
        }
        last = decode_vertex_group(last, ctrl[groups], data, &mut data_pos);

        let tail = vertex_count & !3;
        vertices[tail] = _mm_cvtsi128_si32(last) as u32;
        if vertex_count & 3 > 1 {
            vertices[tail + 1] = _mm_extract_epi32::<1>(last) as u32;
        }
        if vertex_count & 3 > 2 {
            vertices[tail + 2] = _mm_extract_epi32::<2>(last) as u32;
        }
    }

    Some(data_pos)
}

/// Rolls the triangle decoder state forward by one code byte, decoding both of
/// its triangles at once.
///
/// State lanes 0 to 5 are refilled from the escape bytes, then a single shuffle
/// moves the reused edges and the new vertices into place while `next` adds the
/// running index increments.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn decode_triangle_group(
    state: core::arch::x86_64::__m128i,
    code: u8,
    extra: &[u8],
    extra_pos: &mut usize,
) -> core::arch::x86_64::__m128i {
    use crate::simd::x86::{load_u8x16, load_u8x8_low};
    use core::arch::x86_64::*;

    let shuf = load_u8x16(&DECODE_TABLE_MASKS.0[code as usize]);
    // the increments live in bytes 0..5, so slide them up to lanes 10..15
    let next = _mm_slli_si128::<10>(shuf);

    // only the low 6 bytes are consumed, but the load takes 8; pad rather than
    // rely on the stream's trailing gap
    let mut window = [0u8; 8];
    let avail = (extra.len() - *extra_pos).min(8);
    window[..avail].copy_from_slice(&extra[*extra_pos..*extra_pos + avail]);
    let ext = load_u8x8_low(&window);

    let state = _mm_blend_epi16::<7>(state, ext);
    let state = _mm_add_epi8(_mm_shuffle_epi8(state, shuf), next);

    *extra_pos += DECODE_TABLE_MASKS.1[code as usize] as usize;
    state
}

/// The SSE4.1 triangle decoder, writing one packed 32-bit index word per
/// triangle.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
fn decode_triangles_u32_sse41(
    triangles: &mut [u32],
    codes: &[u8],
    extra: &[u8],
    mut extra_pos: usize,
    bound: usize,
    triangle_count: usize,
) -> Option<usize> {
    use crate::simd::x86::store_u32x2_low;
    use core::arch::x86_64::*;

    // gathers tri0 from lanes 9..11 and tri1 from lanes 12..14, zero padded
    let repack = _mm_setr_epi8(9, 10, 11, -1, 12, 13, 14, -1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut state = _mm_setzero_si128();

    let groups = triangle_count / 2;
    for (i, &code) in codes.iter().take(groups).enumerate() {
        if extra_pos > bound {
            return None;
        }
        state = decode_triangle_group(state, code, extra, &mut extra_pos);
        let r = _mm_shuffle_epi8(state, repack);
        let slot: &mut [u32; 2] = (&mut triangles[i * 2..i * 2 + 2])
            .try_into()
            .expect("two writable");
        store_u32x2_low(slot, r);
    }

    if triangle_count & 1 != 0 {
        if extra_pos > bound {
            return None;
        }
        state = decode_triangle_group(state, codes[groups], extra, &mut extra_pos);
        let r = _mm_shuffle_epi8(state, repack);
        triangles[triangle_count & !1] = _mm_cvtsi128_si32(r) as u32;
    }

    Some(extra_pos)
}

/// Decodes the triangle index buffer, returning the new read position into the
/// escape bytes or `None` if it overran `bound`.
fn decode_triangles<Tr: MeshletTriangle>(
    triangles: &mut [Tr],
    codes: &[u8],
    extra: &[u8],
    mut extra_pos: usize,
    bound: usize,
    triangle_count: usize,
) -> Option<usize> {
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some(result) = Tr::decode_simd(triangles, codes, extra, extra_pos, bound, triangle_count)
    {
        return result;
    }

    let mut next = 0u32;
    // each word packs the triangle as bytes `c a b c` (low to high); its low
    // and high 16-bit halves are the two reusable edges
    let mut fifo = [0u32; 3];

    for i in 0..triangle_count {
        if extra_pos > bound {
            return None;
        }

        let code = ((codes[i / 2] >> ((i & 1) * 4)) & 0xF) as u32;
        let packed;

        if code < 12 {
            let mut edge = fifo[(code / 4) as usize];
            edge >>= (code << 3) & 16; // shift by 16 to pick the odd edge

            let explicit = code & 1;
            let value = if explicit != 0 {
                extra[extra_pos] as u32
            } else {
                next
            };
            extra_pos += explicit as usize;
            next = next.wrapping_add(1 - explicit);

            packed = ((edge & 0xff) << 16) | (edge & 0xff00) | value | (value << 24);
        } else {
            let new_a = (code > 12) as u32;
            let new_b = (code > 13) as u32;
            let new_c = (code > 14) as u32;

            let a = if new_a != 0 {
                extra[extra_pos] as u32
            } else {
                next
            };
            extra_pos += new_a as usize;
            next = next.wrapping_add(1 - new_a);
            let b = if new_b != 0 {
                extra[extra_pos] as u32
            } else {
                next
            };
            extra_pos += new_b as usize;
            next = next.wrapping_add(1 - new_b);
            let c = if new_c != 0 {
                extra[extra_pos] as u32
            } else {
                next
            };
            extra_pos += new_c as usize;
            next = next.wrapping_add(1 - new_c);

            packed = c | (a << 8) | (b << 16) | (c << 24);
        }

        Tr::write_packed(triangles, i, packed);

        fifo[2] = fifo[1];
        fifo[1] = fifo[0];
        fifo[0] = packed;
    }

    Some(extra_pos)
}

/// Decodes the vertex indirection table, returning the new read position into
/// the data bytes or `None` if it overran `bound`.
fn decode_vertices<V: MeshletVertex>(
    vertices: &mut [V],
    ctrl: &[u8],
    data: &[u8],
    mut data_pos: usize,
    bound: usize,
    vertex_count: usize,
) -> Option<usize> {
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some(result) = V::decode_simd(vertices, ctrl, data, data_pos, bound, vertex_count) {
        return result;
    }

    let mut last = u32::MAX;

    let mut i = 0;
    while i < vertex_count {
        if data_pos > bound {
            return None;
        }

        let control = ctrl[i / 4];
        for k in 0..4 {
            let code = ((control >> k) & 1) | ((control >> (k + 3)) & 2);
            let length = if control == 0xff { 4 } else { code as u32 };

            // read four bytes unconditionally (the gap makes this safe) and keep
            // only the encoded length
            let mask = if length == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * length)) - 1
            };
            let word = data[data_pos] as u32
                | ((data[data_pos + 1] as u32) << 8)
                | ((data[data_pos + 2] as u32) << 16)
                | ((data[data_pos + 3] as u32) << 24);
            let value = word & mask;

            let delta = (value >> 1) ^ 0u32.wrapping_sub(value & 1);
            let index = last.wrapping_add(delta).wrapping_add(1);

            if i + k < vertex_count {
                vertices[i + k] = V::from_index(index);
            }

            data_pos += length as usize;
            last = index;
        }

        i += 4;
    }

    Some(data_pos)
}

/// Worst-case encoded size in bytes for a meshlet of the given dimensions.
pub fn encode_meshlet_bound(max_vertices: usize, max_triangles: usize) -> usize {
    let codes_size = max_triangles.div_ceil(2);
    let extra_size = max_triangles * 3;
    let ctrl_size = max_vertices.div_ceil(4);
    let data_size = max_vertices.div_ceil(4) * 16;
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    codes_size + extra_size + ctrl_size + data_size + gap_size
}

/// Compresses one meshlet.
///
/// `vertices` is the `vertex_count`-entry indirection table (global indices) and
/// `triangles` is `triangle_count * 3` local indices. The stream is written to
/// `buffer` (at least [`encode_meshlet_bound`] large); returns the byte count,
/// or 0 if the buffer was too small. `vertex_count` and `triangle_count` are at
/// most 256.
pub fn encode_meshlet(
    buffer: &mut [u8],
    vertices: &[u32],
    vertex_count: usize,
    triangles: &[u8],
    triangle_count: usize,
) -> usize {
    debug_assert!(vertex_count <= 256 && triangle_count <= 256);

    let mut codes = [0u8; 256 / 2];
    let mut extra = [0u8; 256 * 3];
    let codes_size = triangle_count.div_ceil(2);
    let extra_size = encode_triangles(&mut codes, &mut extra, triangles, triangle_count);

    let mut ctrl = [0u8; 256 / 4];
    let mut data = [0u8; 256 * 4];
    let ctrl_size = vertex_count.div_ceil(4);
    let data_size = encode_vertices(&mut ctrl, &mut data, vertices, vertex_count);

    // a small gap separates the variable and fixed regions so SIMD decoders may
    // over-read past the end of the variable data
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);
    let result = codes_size + extra_size + ctrl_size + data_size + gap_size;
    if result > buffer.len() {
        return 0;
    }

    let mut pos = 0;
    buffer[pos..pos + data_size].copy_from_slice(&data[..data_size]);
    pos += data_size;
    buffer[pos..pos + extra_size].copy_from_slice(&extra[..extra_size]);
    pos += extra_size;
    buffer[pos..pos + gap_size].fill(0);
    pos += gap_size;
    buffer[pos..pos + ctrl_size].copy_from_slice(&ctrl[..ctrl_size]);
    pos += ctrl_size;
    buffer[pos..pos + codes_size].copy_from_slice(&codes[..codes_size]);

    result
}

/// Decompresses one meshlet into a vertex table and triangle buffer.
///
/// `vertices` receives `vertex_count` indices of type `u16` or `u32`.
/// `triangles` receives the triangles either as one packed `u32` per triangle
/// or as three `u8` per triangle (so its length is `triangle_count` or
/// `triangle_count * 3`). `buffer` is the encoded stream.
pub fn decode_meshlet<V: MeshletVertex, Tr: MeshletTriangle>(
    vertices: &mut [V],
    triangles: &mut [Tr],
    vertex_count: usize,
    triangle_count: usize,
    buffer: &[u8],
) -> Result<(), DecodeError> {
    debug_assert!(vertex_count <= 256 && triangle_count <= 256);

    let codes_size = triangle_count.div_ceil(2);
    let ctrl_size = vertex_count.div_ceil(4);
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    if buffer.len() < codes_size + ctrl_size + gap_size {
        return Err(DecodeError::BufferSize);
    }

    let end = buffer.len();
    let codes_off = end - codes_size;
    let ctrl_off = codes_off - ctrl_size;
    let bound = ctrl_off - gap_size;

    let data_pos = decode_vertices(
        vertices,
        &buffer[ctrl_off..],
        buffer,
        0,
        bound,
        vertex_count,
    )
    .ok_or(DecodeError::BufferSize)?;
    let extra_pos = decode_triangles(
        triangles,
        &buffer[codes_off..],
        buffer,
        data_pos,
        bound,
        triangle_count,
    )
    .ok_or(DecodeError::BufferSize)?;

    if extra_pos == bound {
        Ok(())
    } else {
        Err(DecodeError::ExtraData)
    }
}

/// Decompresses one meshlet into 32-bit vertex indices and packed 32-bit
/// triangles. A convenience for the common `u32`/`u32` case of [`decode_meshlet`].
pub fn decode_meshlet_raw(
    vertices: &mut [u32],
    triangles: &mut [u32],
    vertex_count: usize,
    triangle_count: usize,
    buffer: &[u8],
) -> Result<(), DecodeError> {
    decode_meshlet(vertices, triangles, vertex_count, triangle_count, buffer)
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_encodeMeshletBound(max_vertices: usize, max_triangles: usize) -> usize;
        fn meshopt_encodeMeshlet(
            buffer: *mut u8,
            buffer_size: usize,
            vertices: *const u32,
            vertex_count: usize,
            triangles: *const u8,
            triangle_count: usize,
        ) -> usize;
        fn meshopt_decodeMeshlet(
            vertices: *mut u8,
            vertex_count: usize,
            vertex_size: usize,
            triangles: *mut u8,
            triangle_count: usize,
            triangle_size: usize,
            buffer: *const u8,
            buffer_size: usize,
        ) -> i32;
    }

    /// Builds a random meshlet, alternating between increasing small-delta
    /// vertices (the common cache-optimized case) and fully random ones.
    fn random_meshlet(rng: &mut ChaCha8Rng) -> (Vec<u32>, Vec<u8>) {
        let vertex_count = rng.gen_range(1usize..=256);
        let triangle_count = rng.gen_range(0usize..=256);
        let vertices: Vec<u32> = if rng.gen_bool(0.5) {
            // increasing, small deltas: the common cache-optimized case
            let mut v = Vec::with_capacity(vertex_count);
            let mut acc = rng.gen_range(0u32..1000);
            for _ in 0..vertex_count {
                v.push(acc);
                acc = acc.wrapping_add(rng.gen_range(0u32..2000));
            }
            v
        } else {
            (0..vertex_count).map(|_| rng.gen()).collect()
        };
        let triangles: Vec<u8> = (0..triangle_count * 3)
            .map(|_| rng.gen_range(0..vertex_count) as u8)
            .collect();
        (vertices, triangles)
    }

    /// Encoding matches the oracle byte for byte, and every vertex and triangle
    /// width roundtrips through both the typed and raw decoders.
    #[test]
    fn encode_decode_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(130);
        for _ in 0..6000 {
            let (vertices, triangles) = random_meshlet(&mut rng);
            let vertex_count = vertices.len();
            let triangle_count = triangles.len() / 3;

            let bound = encode_meshlet_bound(vertex_count, triangle_count);
            assert_eq!(bound, unsafe {
                meshopt_encodeMeshletBound(vertex_count, triangle_count)
            });

            let mut got = vec![0u8; bound];
            let got_len = encode_meshlet(
                &mut got,
                &vertices,
                vertex_count,
                &triangles,
                triangle_count,
            );
            let mut want = vec![0u8; bound];
            let want_len = unsafe {
                meshopt_encodeMeshlet(
                    want.as_mut_ptr(),
                    want.len(),
                    vertices.as_ptr(),
                    vertex_count,
                    triangles.as_ptr(),
                    triangle_count,
                )
            };
            assert_eq!(got_len, want_len);
            assert_eq!(got[..got_len], want[..want_len]);

            let encoded = &got[..got_len];

            // 32-bit vertices recover exactly (they are not reordered)
            let mut dv32 = vec![0u32; vertex_count];
            let mut dt8 = vec![0u8; triangle_count * 3];
            decode_meshlet(&mut dv32, &mut dt8, vertex_count, triangle_count, encoded).unwrap();
            assert_eq!(dv32, vertices);

            // every (vertex width, triangle width) combination matches the C decoder
            let mut ov32 = vec![0u32; vertex_count];
            let mut ot8 = vec![0u8; triangle_count * 3];
            assert_eq!(0, unsafe {
                meshopt_decodeMeshlet(
                    ov32.as_mut_ptr() as *mut u8,
                    vertex_count,
                    4,
                    ot8.as_mut_ptr(),
                    triangle_count,
                    3,
                    encoded.as_ptr(),
                    encoded.len(),
                )
            });
            assert_eq!(dv32, ov32);
            assert_eq!(dt8, ot8);

            let mut dv16 = vec![0u16; vertex_count];
            let mut dt32 = vec![0u32; triangle_count];
            decode_meshlet(&mut dv16, &mut dt32, vertex_count, triangle_count, encoded).unwrap();
            let mut ov16 = vec![0u16; vertex_count];
            let mut ot32 = vec![0u32; triangle_count];
            assert_eq!(0, unsafe {
                meshopt_decodeMeshlet(
                    ov16.as_mut_ptr() as *mut u8,
                    vertex_count,
                    2,
                    ot32.as_mut_ptr() as *mut u8,
                    triangle_count,
                    4,
                    encoded.as_ptr(),
                    encoded.len(),
                )
            });
            assert_eq!(dv16, ov16);
            assert_eq!(dt32, ot32);

            // the raw helper agrees with the generic u32/u32 decode
            let mut rv = vec![0u32; vertex_count];
            let mut rt = vec![0u32; triangle_count];
            decode_meshlet_raw(&mut rv, &mut rt, vertex_count, triangle_count, encoded).unwrap();
            assert_eq!(rt, dt32);
            assert_eq!(rv, dv32);
        }
    }
}
