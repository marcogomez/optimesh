//! Reversible filters that pack vertex attributes into a more compressible form
//! and unpack them back: octahedral normals, quaternion tangent frames,
//! shared-exponent floats, and YCoCg colors.
//!
//! The scalar decoders use exact arithmetic (true division and square root) and
//! are fully deterministic. The SIMD kernels can round slightly differently, and
//! on the 8-bit octahedral and color paths the SSE and NEON versions scale by a
//! hardware rsqrt or reciprocal estimate, so their output is not guaranteed to
//! match the scalar path bit for bit.

use crate::quantization::{quantize_snorm, quantize_unorm};

/// A signed fixed-point component used by the octahedral filter.
///
/// `MAX` and `to_f32` serve the scalar decoder only, so they go unused when a
/// vectorized decoder is compiled in.
trait SignedComponent: Copy {
    /// Largest representable magnitude on the component's signed grid.
    #[allow(dead_code)]
    const MAX: f32;
    /// Bit width used to quantize the auxiliary `w` value on encode.
    const W_BITS: u32;
    /// Reads the stored value as a float.
    #[allow(dead_code)]
    fn to_f32(self) -> f32;
    /// Truncates an integer to the component type.
    fn from_i32(value: i32) -> Self;
}

impl SignedComponent for i8 {
    const MAX: f32 = 127.0;
    const W_BITS: u32 = 8;
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn from_i32(value: i32) -> Self {
        value as i8
    }
}

impl SignedComponent for i16 {
    const MAX: f32 = 32767.0;
    const W_BITS: u32 = 16;
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn from_i32(value: i32) -> Self {
        value as i16
    }
}

/// An unsigned color component, with a matching signed type for the chroma
/// channels.
trait ColorComponent: Copy {
    /// Largest representable value on the component's unsigned grid.
    const MAX: f32;
    /// Reads the stored value as an unsigned integer.
    fn zero_extend(self) -> i32;
    /// Reinterprets the stored value as signed (for sign-extended chroma).
    fn sign_extend(self) -> i32;
    /// Truncates an integer to the component type.
    fn from_i32(value: i32) -> Self;
}

impl ColorComponent for u8 {
    const MAX: f32 = 255.0;
    fn zero_extend(self) -> i32 {
        self as i32
    }
    fn sign_extend(self) -> i32 {
        self as i8 as i32
    }
    fn from_i32(value: i32) -> Self {
        value as u8
    }
}

impl ColorComponent for u16 {
    const MAX: f32 = 65535.0;
    fn zero_extend(self) -> i32 {
        self as i32
    }
    fn sign_extend(self) -> i32 {
        self as i16 as i32
    }
    fn from_i32(value: i32) -> Self {
        value as u16
    }
}

/// Rounds a float to the nearest integer, away from zero on ties.
fn round_signed(value: f32) -> i32 {
    (value + if value >= 0.0 { 0.5 } else { -0.5 }) as i32
}

/// Decodes octahedrally-encoded normals back to signed fixed point in place.
///
/// Each group of four components holds an octahedral `(x, y)` and a folded `z`;
/// this reconstructs the full direction, renormalizes it onto the component
/// grid, and overwrites the first three components.
#[cfg_attr(
    all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ),
    allow(dead_code)
)]
fn decode_oct<T: SignedComponent>(data: &mut [T]) {
    let max = T::MAX;

    for vertex in data.chunks_exact_mut(4) {
        let mut x = vertex[0].to_f32();
        let mut y = vertex[1].to_f32();
        let z = vertex[2].to_f32() - x.abs() - y.abs();

        // fold the octahedron's lower hemisphere back out
        let t = if z >= 0.0 { 0.0 } else { z };
        x += if x >= 0.0 { t } else { -t };
        y += if y >= 0.0 { t } else { -t };

        let length = (x * x + y * y + z * z).sqrt();
        let scale = max / length;

        vertex[0] = T::from_i32(round_signed(x * scale));
        vertex[1] = T::from_i32(round_signed(y * scale));
        vertex[2] = T::from_i32(round_signed(z * scale));
    }
}

/// The SSE2 octahedral decoder for signed bytes.
///
/// Reconstructs four vertices per iteration. The normal length comes from
/// `rsqrtps`, a hardware reciprocal-square-root approximation, so its output can
/// round differently from the exact-arithmetic scalar path.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_oct8_sse(data: &mut [i8]) {
    use crate::simd::x86::{load_i8x16, store_i8x16};
    use core::arch::x86_64::*;

    let sign = _mm_set1_ps(-0.0);

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [i8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let n4 = load_i8x16(chunk);

        // sign-extend x and y out of each packed [x y z w] lane
        let xf = _mm_srai_epi32::<24>(_mm_slli_epi32::<24>(n4));
        let yf = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(n4));
        let zf = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(n4));

        let x = _mm_cvtepi32_ps(xf);
        let y = _mm_cvtepi32_ps(yf);
        let z = _mm_sub_ps(
            _mm_cvtepi32_ps(zf),
            _mm_add_ps(_mm_andnot_ps(sign, x), _mm_andnot_ps(sign, y)),
        );

        // fold the octahedron's lower hemisphere back out
        let t = _mm_min_ps(z, _mm_setzero_ps());
        let x = _mm_add_ps(x, _mm_xor_ps(t, _mm_and_ps(x, sign)));
        let y = _mm_add_ps(y, _mm_xor_ps(t, _mm_and_ps(y, sign)));

        let ll = _mm_add_ps(
            _mm_mul_ps(x, x),
            _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z)),
        );
        let s = _mm_mul_ps(_mm_set1_ps(127.0), _mm_rsqrt_ps(ll));

        let xr = _mm_cvtps_epi32(_mm_mul_ps(x, s));
        let yr = _mm_cvtps_epi32(_mm_mul_ps(y, s));
        let zr = _mm_cvtps_epi32(_mm_mul_ps(z, s));

        // keep w, replace x/y/z
        let mut res = _mm_and_si128(n4, _mm_set1_epi32(0xff00_0000u32 as i32));
        res = _mm_or_si128(res, _mm_and_si128(xr, _mm_set1_epi32(0xff)));
        res = _mm_or_si128(
            res,
            _mm_slli_epi32::<8>(_mm_and_si128(yr, _mm_set1_epi32(0xff))),
        );
        res = _mm_or_si128(
            res,
            _mm_slli_epi32::<16>(_mm_and_si128(zr, _mm_set1_epi32(0xff))),
        );

        store_i8x16(chunk, res);
    }
}

/// Runs the vectorized octahedral byte decoder over `data`.
///
/// The kernel consumes four vertices at a time, so any 1 to 3 trailing vertices
/// are copied into a zero-padded scratch buffer, decoded there, and copied back.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_oct8_dispatch(data: &mut [i8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct8_sse(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct8_sse(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The wasm SIMD octahedral decoder for signed bytes.
///
/// Reconstructs four vertices per iteration. Unlike the SSE kernel this divides
/// by an exact square root, and rounds by adding a large constant so the
/// mantissa lands on the integer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_oct8_simd128(data: &mut [i8]) {
    use crate::simd::wasm::{load_i8x16, store_i8x16};
    use core::arch::wasm32::*;

    let sign = f32x4_splat(-0.0);

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [i8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let n4 = load_i8x16(chunk);

        let xf = i32x4_shr(i32x4_shl(n4, 24), 24);
        let yf = i32x4_shr(i32x4_shl(n4, 16), 24);
        let zf = i32x4_shr(i32x4_shl(n4, 8), 24);

        let x = f32x4_convert_i32x4(xf);
        let y = f32x4_convert_i32x4(yf);
        let z = f32x4_sub(
            f32x4_convert_i32x4(zf),
            f32x4_add(f32x4_abs(x), f32x4_abs(y)),
        );

        // an integer min against 0 selects the same lanes as a float min here,
        // because a negative float has its sign bit set
        let t = i32x4_min(z, i32x4_splat(0));
        let x = f32x4_add(x, v128_xor(t, v128_and(x, sign)));
        let y = f32x4_add(y, v128_xor(t, v128_and(y, sign)));

        let ll = f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z)));
        let s = f32x4_div(f32x4_splat(127.0), f32x4_sqrt(ll));

        // adding 3<<22 renormalizes so the mantissa holds the rounded integer;
        // only the low 8 bits are read, so the constant never has to come back off
        let fsnap = f32x4_splat((3 << 22) as f32);
        let xr = f32x4_add(f32x4_mul(x, s), fsnap);
        let yr = f32x4_add(f32x4_mul(y, s), fsnap);
        let zr = f32x4_add(f32x4_mul(z, s), fsnap);

        let mut res = v128_and(n4, i32x4_splat(0xff00_0000u32 as i32));
        res = v128_or(res, v128_and(xr, i32x4_splat(0xff)));
        res = v128_or(res, i32x4_shl(v128_and(yr, i32x4_splat(0xff)), 8));
        res = v128_or(res, i32x4_shl(v128_and(zr, i32x4_splat(0xff)), 16));

        store_i8x16(chunk, res);
    }
}

/// Runs the wasm octahedral byte decoder, decoding any 1 to 3 trailing vertices
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_oct8_dispatch(data: &mut [i8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct8_simd128(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct8_simd128(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The NEON octahedral decoder for signed bytes.
///
/// Reconstructs four vertices per iteration. This path is the coarsest of the
/// three: the length comes from `vrsqrte`, a reciprocal-square-root estimate,
/// and the products are fused, so its output drifts furthest from the
/// exact-arithmetic scalar path.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_oct8_neon(data: &mut [i8]) {
    use crate::simd::neon_bytes::{load_i32x4_from_i8, store_i32x4_to_i8};
    use core::arch::aarch64::*;

    let sign = vdupq_n_s32(0x8000_0000u32 as i32);

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [i8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let n4 = load_i32x4_from_i8(chunk);

        let xf = vshrq_n_s32::<24>(vshlq_n_s32::<24>(n4));
        let yf = vshrq_n_s32::<24>(vshlq_n_s32::<16>(n4));
        let zf = vshrq_n_s32::<24>(vshlq_n_s32::<8>(n4));

        let x = vcvtq_f32_s32(xf);
        let y = vcvtq_f32_s32(yf);
        let z = vsubq_f32(vcvtq_f32_s32(zf), vaddq_f32(vabsq_f32(x), vabsq_f32(y)));

        let t = vminq_f32(z, vdupq_n_f32(0.0));

        let x = vaddq_f32(
            x,
            vreinterpretq_f32_s32(veorq_s32(
                vreinterpretq_s32_f32(t),
                vandq_s32(vreinterpretq_s32_f32(x), sign),
            )),
        );
        let y = vaddq_f32(
            y,
            vreinterpretq_f32_s32(veorq_s32(
                vreinterpretq_s32_f32(t),
                vandq_s32(vreinterpretq_s32_f32(y), sign),
            )),
        );

        let ll = vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z);
        let s = vmulq_f32(vdupq_n_f32(127.0), vrsqrteq_f32(ll));

        // adding 3<<22 renormalizes so the mantissa holds the rounded integer
        let fsnap = vdupq_n_f32((3 << 22) as f32);
        let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, s));
        let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, s));
        let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, s));

        // shift-left-and-insert stacks x, y, z into one lane a byte at a time
        let res = vsliq_n_s32::<8>(xr, vsliq_n_s32::<8>(yr, zr));
        // keep w from the source
        let res = vbslq_s32(vdupq_n_u32(0xff00_0000), n4, res);

        store_i32x4_to_i8(chunk, res);
    }
}

/// Runs the NEON octahedral byte decoder, decoding any 1 to 3 trailing vertices
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_oct8_dispatch(data: &mut [i8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct8_neon(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct8_neon(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// Decodes octahedral normals stored as four signed bytes per vertex.
pub fn decode_filter_oct8(data: &mut [i8]) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        // SAFETY: the vector path is gated to targets whose baseline includes the
        // features it declares, so entering it is always sound here. This call is
        // the only reason the kernels are reachable from safe code; the kernels
        // themselves, and every intrinsic in them, are safe. On wasm those
        // features are enabled for the whole module, which makes the block
        // redundant there and only there.
        #[allow(unsafe_code, unused_unsafe)]
        return unsafe { decode_oct8_dispatch(data) };
    }
    #[allow(unreachable_code)]
    decode_oct(data)
}

/// The SSE2 octahedral decoder for signed 16-bit components.
///
/// Reconstructs four vertices per iteration. Unlike the 8-bit kernel this uses
/// exact division and square root; a hardware rsqrt estimate is too coarse for
/// 16-bit precision.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_oct16_sse(data: &mut [i16]) {
    use crate::simd::x86::{load_i16x8, store_i16x8};
    use core::arch::x86_64::*;

    let sign = _mm_set1_ps(-0.0);

    // four vertices span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (c0, c1) = pair.split_at_mut(8);
        let c0: &mut [i16; 8] = c0.try_into().expect("split at 8");
        let c1: &mut [i16; 8] = c1.try_into().expect("split at 8");
        let n4_0 = _mm_castsi128_ps(load_i16x8(c0));
        let n4_1 = _mm_castsi128_ps(load_i16x8(c1));

        // gather both x/y 16-bit pairs into each 32-bit lane
        let n4 = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(n4_0, n4_1));

        let xf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(n4));
        let yf = _mm_srai_epi32::<16>(n4);

        // z is unsigned, so mask rather than sign-extend
        let z4 = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(n4_0, n4_1));
        let zf = _mm_and_si128(z4, _mm_set1_epi32(0x7fff));

        let x = _mm_cvtepi32_ps(xf);
        let y = _mm_cvtepi32_ps(yf);
        let z = _mm_sub_ps(
            _mm_cvtepi32_ps(zf),
            _mm_add_ps(_mm_andnot_ps(sign, x), _mm_andnot_ps(sign, y)),
        );

        let t = _mm_min_ps(z, _mm_setzero_ps());
        let x = _mm_add_ps(x, _mm_xor_ps(t, _mm_and_ps(x, sign)));
        let y = _mm_add_ps(y, _mm_xor_ps(t, _mm_and_ps(y, sign)));

        let ll = _mm_add_ps(
            _mm_mul_ps(x, x),
            _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z)),
        );
        let s = _mm_div_ps(_mm_set1_ps(32767.0), _mm_sqrt_ps(ll));

        let xr = _mm_cvtps_epi32(_mm_mul_ps(x, s));
        let yr = _mm_cvtps_epi32(_mm_mul_ps(y, s));
        let zr = _mm_cvtps_epi32(_mm_mul_ps(z, s));

        // interleave x/z and y/0 so the 16-bit unpacks land in order
        let xzr = _mm_or_si128(
            _mm_and_si128(xr, _mm_set1_epi32(0xffff)),
            _mm_slli_epi32::<16>(zr),
        );
        let y0r = _mm_and_si128(yr, _mm_set1_epi32(0xffff));

        let res_0 = _mm_unpacklo_epi16(xzr, y0r);
        let res_1 = _mm_unpackhi_epi16(xzr, y0r);

        // the unpacks leave 0 in the w slot; restore it from the source
        let maskw = _mm_set_epi32(0xffff_0000u32 as i32, 0, 0xffff_0000u32 as i32, 0);
        let res_0 = _mm_or_si128(res_0, _mm_and_si128(_mm_castps_si128(n4_0), maskw));
        let res_1 = _mm_or_si128(res_1, _mm_and_si128(_mm_castps_si128(n4_1), maskw));

        store_i16x8(c0, res_0);
        store_i16x8(c1, res_1);
    }
}

/// Runs the vectorized octahedral 16-bit decoder over `data`, decoding any 1 to
/// 3 trailing vertices through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_oct16_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct16_sse(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct16_sse(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The wasm SIMD octahedral decoder for signed 16-bit components.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_oct16_simd128(data: &mut [i16]) {
    use crate::simd::wasm::{load_i16x8, store_i16x8};
    use core::arch::wasm32::*;

    let sign = f32x4_splat(-0.0);
    let zmask = i32x4_splat(0x7fff);

    // four vertices span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (c0, c1) = pair.split_at_mut(8);
        let c0: &mut [i16; 8] = c0.try_into().expect("split at 8");
        let c1: &mut [i16; 8] = c1.try_into().expect("split at 8");
        let (n4_0, n4_1) = (load_i16x8(c0), load_i16x8(c1));

        // gather the x/y pairs into one lane each, and the z/w pairs into another
        let n4 = i32x4_shuffle::<0, 2, 4, 6>(n4_0, n4_1);
        let z4 = i32x4_shuffle::<1, 3, 5, 7>(n4_0, n4_1);

        let xf = i32x4_shr(i32x4_shl(n4, 16), 16);
        let yf = i32x4_shr(n4, 16);
        let zf = v128_and(z4, zmask);

        let x = f32x4_convert_i32x4(xf);
        let y = f32x4_convert_i32x4(yf);
        let z = f32x4_sub(
            f32x4_convert_i32x4(zf),
            f32x4_add(f32x4_abs(x), f32x4_abs(y)),
        );

        let t = i32x4_min(z, i32x4_splat(0));
        let x = f32x4_add(x, v128_xor(t, v128_and(x, sign)));
        let y = f32x4_add(y, v128_xor(t, v128_and(y, sign)));

        let ll = f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z)));
        let s = f32x4_div(f32x4_splat(32767.0), f32x4_sqrt(ll));

        let fsnap = f32x4_splat((3 << 22) as f32);
        let xr = f32x4_add(f32x4_mul(x, s), fsnap);
        let yr = f32x4_add(f32x4_mul(y, s), fsnap);
        let zr = f32x4_add(f32x4_mul(z, s), fsnap);

        let xzr = v128_or(v128_and(xr, i32x4_splat(0xffff)), i32x4_shl(zr, 16));
        let y0r = v128_and(yr, i32x4_splat(0xffff));

        // interleave to x y z 0 per vertex, then restore w from the source
        let res_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(xzr, y0r);
        let res_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(xzr, y0r);

        let wmask = i64x2_splat(0xffff_0000_0000_0000u64 as i64);
        let res_0 = v128_or(res_0, v128_and(n4_0, wmask));
        let res_1 = v128_or(res_1, v128_and(n4_1, wmask));

        store_i16x8(c0, res_0);
        store_i16x8(c1, res_1);
    }
}

/// Runs the wasm octahedral 16-bit decoder, decoding any 1 to 3 trailing
/// vertices through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_oct16_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct16_simd128(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct16_simd128(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The NEON octahedral decoder for signed 16-bit components.
///
/// Unlike the 8-bit kernel this divides by an exact square root; a
/// reciprocal-square-root estimate is too coarse for 16-bit precision.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_oct16_neon(data: &mut [i16]) {
    use crate::simd::neon_pairs::{load_i32x4_from_i16, store_i32x4_to_i16};
    use core::arch::aarch64::*;

    let sign = vdupq_n_s32(0x8000_0000u32 as i32);

    // four vertices span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (c0, c1) = pair.split_at_mut(8);
        let c0: &mut [i16; 8] = c0.try_into().expect("split at 8");
        let c1: &mut [i16; 8] = c1.try_into().expect("split at 8");
        let n4_0 = load_i32x4_from_i16(c0);
        let n4_1 = load_i32x4_from_i16(c1);

        // deinterleave the x/y pairs from the z/w pairs
        let n4 = vuzp1q_s32(n4_0, n4_1);
        let z4 = vuzp2q_s32(n4_0, n4_1);

        let xf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(n4));
        let yf = vshrq_n_s32::<16>(n4);
        let zf = vandq_s32(z4, vdupq_n_s32(0x7fff));

        let x = vcvtq_f32_s32(xf);
        let y = vcvtq_f32_s32(yf);
        let z = vsubq_f32(vcvtq_f32_s32(zf), vaddq_f32(vabsq_f32(x), vabsq_f32(y)));

        let t = vminq_f32(z, vdupq_n_f32(0.0));

        let x = vaddq_f32(
            x,
            vreinterpretq_f32_s32(veorq_s32(
                vreinterpretq_s32_f32(t),
                vandq_s32(vreinterpretq_s32_f32(x), sign),
            )),
        );
        let y = vaddq_f32(
            y,
            vreinterpretq_f32_s32(veorq_s32(
                vreinterpretq_s32_f32(t),
                vandq_s32(vreinterpretq_s32_f32(y), sign),
            )),
        );

        let ll = vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z);
        let s = vdivq_f32(vdupq_n_f32(32767.0), vsqrtq_f32(ll));

        let fsnap = vdupq_n_f32((3 << 22) as f32);
        let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, s));
        let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, s));
        let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, s));

        let xzr = vsliq_n_s32::<16>(xr, zr);
        let y0r = vandq_s32(yr, vdupq_n_s32(0xffff));

        let res_0 = vreinterpretq_s32_s16(vzip1q_s16(
            vreinterpretq_s16_s32(xzr),
            vreinterpretq_s16_s32(y0r),
        ));
        let res_1 = vreinterpretq_s32_s16(vzip2q_s16(
            vreinterpretq_s16_s32(xzr),
            vreinterpretq_s16_s32(y0r),
        ));

        // the zip leaves 0 in the w slot; restore it from the source
        let wmask = vreinterpretq_u32_u64(vdupq_n_u64(0xffff_0000_0000_0000));
        let res_0 = vbslq_s32(wmask, n4_0, res_0);
        let res_1 = vbslq_s32(wmask, n4_1, res_1);

        store_i32x4_to_i16(c0, res_0);
        store_i32x4_to_i16(c1, res_1);
    }
}

/// Runs the NEON octahedral 16-bit decoder, decoding any 1 to 3 trailing
/// vertices through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_oct16_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_oct16_neon(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_oct16_neon(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// Decodes octahedral normals stored as four signed 16-bit values per vertex.
pub fn decode_filter_oct16(data: &mut [i16]) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        // SAFETY: the vector path is gated to targets whose baseline includes the
        // features it declares, so entering it is always sound here. On wasm those
        // features are enabled for the whole module, which makes the block
        // redundant there and only there.
        #[allow(unsafe_code, unused_unsafe)]
        return unsafe { decode_oct16_dispatch(data) };
    }
    #[allow(unreachable_code)]
    decode_oct(data)
}

/// The SSE2 quaternion decoder.
///
/// Reconstructs four frames per iteration, rebuilding `w` from the unit-length
/// constraint and rotating each result into the component order named by the
/// two low bits of the stored `qc`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_quat_sse(data: &mut [i16]) {
    use crate::simd::x86::{load_i16x8, store_u64x2};
    use core::arch::x86_64::*;

    let scale = 32767.0 / 2.0f32.sqrt();

    let mut i = 0;
    while i + 16 <= data.len() {
        let (lead, trail) = data[i..i + 16].split_at(8);
        let q4_0 = _mm_castsi128_ps(load_i16x8(lead.try_into().expect("eight readable")));
        let q4_1 = _mm_castsi128_ps(load_i16x8(trail.try_into().expect("eight readable")));

        let q4_xy = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(q4_0, q4_1));
        let q4_zc = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(q4_0, q4_1));

        let xf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(q4_xy));
        let yf = _mm_srai_epi32::<16>(q4_xy);
        let zf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(q4_zc));
        let cf = _mm_srai_epi32::<16>(q4_zc);

        // setting the low 2 bits of qc yields the fixed-point scaler
        let sf = _mm_or_si128(cf, _mm_set1_epi32(3));
        let s = _mm_cvtepi32_ps(sf);

        let x = _mm_cvtepi32_ps(xf);
        let y = _mm_cvtepi32_ps(yf);
        let z = _mm_cvtepi32_ps(zf);

        // s*(s+s), not 2*(s*s): s+s doubles exactly, so the only rounding is the
        // final multiply, and the other order would round in a different place
        let ws = _mm_mul_ps(s, _mm_add_ps(s, s));
        let ww = _mm_sub_ps(
            ws,
            _mm_add_ps(
                _mm_mul_ps(x, x),
                _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z)),
            ),
        );
        // clamp before the root: precision loss can drive ww slightly negative
        let w = _mm_sqrt_ps(_mm_max_ps(ww, _mm_setzero_ps()));

        let ss = _mm_div_ps(_mm_set1_ps(scale), s);

        let xr = _mm_cvtps_epi32(_mm_mul_ps(x, ss));
        let yr = _mm_cvtps_epi32(_mm_mul_ps(y, ss));
        let zr = _mm_cvtps_epi32(_mm_mul_ps(z, ss));
        let wr = _mm_cvtps_epi32(_mm_mul_ps(w, ss));

        let xzr = _mm_or_si128(
            _mm_and_si128(xr, _mm_set1_epi32(0xffff)),
            _mm_slli_epi32::<16>(zr),
        );
        let wyr = _mm_or_si128(
            _mm_and_si128(wr, _mm_set1_epi32(0xffff)),
            _mm_slli_epi32::<16>(yr),
        );

        // packed as wxyz, the order for qc == 0
        let res_0 = _mm_unpacklo_epi16(wyr, xzr);
        let res_1 = _mm_unpackhi_epi16(wyr, xzr);

        let mut res = [0u64; 4];
        let (lo, hi) = res.split_at_mut(2);
        store_u64x2(lo.try_into().expect("two writable"), res_0);
        store_u64x2(hi.try_into().expect("two writable"), res_1);

        // qc names the component that was dropped, so rotate it back into place
        for (lane, &packed) in res.iter().enumerate() {
            let frame = &mut data[i + lane * 4..i + lane * 4 + 4];
            let rot = (((frame[3] as i32) << 4) & 63) as u32;
            let bytes = packed.rotate_left(rot).to_le_bytes();
            for (slot, pair) in frame.iter_mut().zip(bytes.chunks_exact(2)) {
                *slot = i16::from_le_bytes([pair[0], pair[1]]);
            }
        }
        i += 16;
    }
}

/// Runs the vectorized quaternion decoder over `data`, decoding any 1 to 3
/// trailing frames through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_quat_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_quat_sse(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_quat_sse(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// Decodes quaternion tangent frames back to signed 16-bit components in place.
///
/// Each group of four holds three components of the largest-magnitude
/// quaternion plus a code in the low two bits of the fourth giving which
/// component was dropped; the dropped component is recovered as a square root
/// and all four are written back in their original slots.
pub fn decode_filter_quat(data: &mut [i16]) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        // SAFETY: the vector path is gated to targets whose baseline includes the
        // features it declares, so entering it is always sound here. On wasm those
        // features are enabled for the whole module, which makes the block
        // redundant there and only there.
        #[allow(unsafe_code, unused_unsafe)]
        return unsafe { decode_quat_dispatch(data) };
    }
    #[allow(unreachable_code)]
    decode_quat_scalar(data)
}

/// The NEON quaternion decoder.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_quat_neon(data: &mut [i16]) {
    use crate::simd::neon::store_u64x2;
    use crate::simd::neon_pairs::load_i32x4_from_i16;
    use core::arch::aarch64::*;

    let scale = 32767.0 / 2.0f32.sqrt();

    let count = data.len() / 4;
    let mut i = 0;
    while i < count {
        let (c0, c1) = {
            let pair = &mut data[i * 4..i * 4 + 16];
            let (a, b) = pair.split_at_mut(8);
            let a: &mut [i16; 8] = a.try_into().expect("split at 8");
            let b: &mut [i16; 8] = b.try_into().expect("split at 8");
            (load_i32x4_from_i16(a), load_i32x4_from_i16(b))
        };
        let q4_0 = c0;
        let q4_1 = c1;

        let q4_xy = vuzp1q_s32(q4_0, q4_1);
        let q4_zc = vuzp2q_s32(q4_0, q4_1);

        let xf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(q4_xy));
        let yf = vshrq_n_s32::<16>(q4_xy);
        let zf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(q4_zc));
        let cf = vshrq_n_s32::<16>(q4_zc);

        // setting the low 2 bits of qc yields the fixed-point scaler
        let sf = vorrq_s32(cf, vdupq_n_s32(3));
        let s = vcvtq_f32_s32(sf);

        let x = vcvtq_f32_s32(xf);
        let y = vcvtq_f32_s32(yf);
        let z = vcvtq_f32_s32(zf);

        let ws = vmulq_f32(s, s);
        let ww = vsubq_f32(
            vaddq_f32(ws, ws),
            vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z),
        );
        // clamp before the root: precision loss can drive ww slightly negative
        let w = vsqrtq_f32(vmaxq_f32(ww, vdupq_n_f32(0.0)));

        let ss = vdivq_f32(vdupq_n_f32(scale), s);

        let fsnap = vdupq_n_f32((3 << 22) as f32);
        let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, ss));
        let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, ss));
        let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, ss));
        let wr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, w, ss));

        let xzr = vsliq_n_s32::<16>(xr, zr);
        let wyr = vsliq_n_s32::<16>(wr, yr);

        // packed as wxyz, the order for qc == 0
        let res_0 = vreinterpretq_u64_s16(vzip1q_s16(
            vreinterpretq_s16_s32(wyr),
            vreinterpretq_s16_s32(xzr),
        ));
        let res_1 = vreinterpretq_u64_s16(vzip2q_s16(
            vreinterpretq_s16_s32(wyr),
            vreinterpretq_s16_s32(xzr),
        ));

        let mut res = [0u64; 4];
        {
            let (lo, hi) = res.split_at_mut(2);
            store_u64x2(lo.try_into().expect("split at 2"), res_0);
            store_u64x2(hi.try_into().expect("split at 2"), res_1);
        }

        // qc names the dropped component, so rotate it back into place
        for (lane, &packed) in res.iter().enumerate() {
            let qc = data[(i + lane) * 4 + 3] as i32;
            let rot = ((qc << 4) & 63) as u32;
            let rotated = packed.rotate_left(rot).to_le_bytes();
            let slot = &mut data[(i + lane) * 4..(i + lane) * 4 + 4];
            for (k, out) in slot.iter_mut().enumerate() {
                *out = i16::from_le_bytes([rotated[k * 2], rotated[k * 2 + 1]]);
            }
        }
        i += 4;
    }
}

/// Runs the NEON quaternion decoder, decoding any 1 to 3 trailing frames
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_quat_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_quat_neon(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_quat_neon(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The wasm SIMD quaternion decoder.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_quat_simd128(data: &mut [i16]) {
    use crate::simd::wasm::load_i16x8;
    use core::arch::wasm32::*;

    let scale = 32767.0 / 2.0f32.sqrt();

    let count = data.len() / 4;
    let mut i = 0;
    while i < count {
        let (q4_0, q4_1) = {
            let pair = &mut data[i * 4..i * 4 + 16];
            let (a, b) = pair.split_at_mut(8);
            let a: &mut [i16; 8] = a.try_into().expect("split at 8");
            let b: &mut [i16; 8] = b.try_into().expect("split at 8");
            (load_i16x8(a), load_i16x8(b))
        };

        let q4_xy = i32x4_shuffle::<0, 2, 4, 6>(q4_0, q4_1);
        let q4_zc = i32x4_shuffle::<1, 3, 5, 7>(q4_0, q4_1);

        let xf = i32x4_shr(i32x4_shl(q4_xy, 16), 16);
        let yf = i32x4_shr(q4_xy, 16);
        let zf = i32x4_shr(i32x4_shl(q4_zc, 16), 16);
        let cf = i32x4_shr(q4_zc, 16);

        // setting the low 2 bits of qc yields the fixed-point scaler
        let sf = v128_or(cf, i32x4_splat(3));
        let s = f32x4_convert_i32x4(sf);

        let x = f32x4_convert_i32x4(xf);
        let y = f32x4_convert_i32x4(yf);
        let z = f32x4_convert_i32x4(zf);

        // an integer max against 0 clamps the same lanes as a float max here
        let ws = f32x4_mul(s, s);
        let ww = f32x4_sub(
            f32x4_add(ws, ws),
            f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z))),
        );
        let w = f32x4_sqrt(i32x4_max(ww, i32x4_splat(0)));

        let ss = f32x4_div(f32x4_splat(scale), s);

        let fsnap = f32x4_splat((3 << 22) as f32);
        let xr = f32x4_add(f32x4_mul(x, ss), fsnap);
        let yr = f32x4_add(f32x4_mul(y, ss), fsnap);
        let zr = f32x4_add(f32x4_mul(z, ss), fsnap);
        let wr = f32x4_add(f32x4_mul(w, ss), fsnap);

        let xzr = v128_or(v128_and(xr, i32x4_splat(0xffff)), i32x4_shl(zr, 16));
        let wyr = v128_or(v128_and(wr, i32x4_splat(0xffff)), i32x4_shl(yr, 16));

        // packed as wxyz, the order for qc == 0
        let res_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(wyr, xzr);
        let res_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(wyr, xzr);

        // qc names the dropped component, so rotate it back into place
        let cm = i32x4_shl(cf, 4);
        let rots = [
            i32x4_extract_lane::<0>(cm),
            i32x4_extract_lane::<1>(cm),
            i32x4_extract_lane::<2>(cm),
            i32x4_extract_lane::<3>(cm),
        ];
        let packed = [
            i64x2_extract_lane::<0>(res_0) as u64,
            i64x2_extract_lane::<1>(res_0) as u64,
            i64x2_extract_lane::<0>(res_1) as u64,
            i64x2_extract_lane::<1>(res_1) as u64,
        ];

        for (lane, (&value, &rot)) in packed.iter().zip(&rots).enumerate() {
            let rotated = value.rotate_left((rot & 63) as u32).to_le_bytes();
            let slot = &mut data[(i + lane) * 4..(i + lane) * 4 + 4];
            for (k, out) in slot.iter_mut().enumerate() {
                *out = i16::from_le_bytes([rotated[k * 2], rotated[k * 2 + 1]]);
            }
        }
        i += 4;
    }
}

/// Runs the wasm quaternion decoder, decoding any 1 to 3 trailing frames
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_quat_dispatch(data: &mut [i16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_quat_simd128(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0i16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_quat_simd128(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The exact-arithmetic quaternion decoder.
#[cfg_attr(
    all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ),
    allow(dead_code)
)]
fn decode_quat_scalar(data: &mut [i16]) {
    let scale = 32767.0 / 2.0f32.sqrt();

    for vertex in data.chunks_exact_mut(4) {
        // the low two bits carry the dropped-component index; forcing them on
        // recovers the encoded scale from the high bits
        let scale_code = vertex[3] as i32 | 3;
        let s = scale_code as f32;

        let x = vertex[0] as f32;
        let y = vertex[1] as f32;
        let z = vertex[2] as f32;

        // recover the dropped component, clamping to avoid a NaN from rounding
        let squared = s * s * 2.0 - x * x - y * y - z * z;
        let w = (if squared >= 0.0 { squared } else { 0.0 }).sqrt();

        let component_scale = scale / s;
        // the rounding bias is taken from the unscaled component's sign (not the
        // scaled value, which can differ in sign when the recovered scale is
        // negative); w is non-negative so it always rounds up
        let xf = (x * component_scale + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let yf = (y * component_scale + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let zf = (z * component_scale + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let wf = (w * component_scale + 0.5) as i32;

        let dropped = vertex[3] as i32 & 3;
        vertex[((dropped + 1) & 3) as usize] = xf as i16;
        vertex[((dropped + 2) & 3) as usize] = yf as i16;
        vertex[((dropped + 3) & 3) as usize] = zf as i16;
        vertex[(dropped & 3) as usize] = wf as i16;
    }
}

/// Decodes shared-exponent floats in place.
///
/// Each 32-bit word holds a 24-bit signed mantissa and an 8-bit exponent; this
/// rebuilds `mantissa * 2.pow(exponent)` and stores the resulting float's bits.
pub fn decode_filter_exp(data: &mut [u32]) {
    for word in data.iter_mut() {
        let value = *word;

        // sign-extend the 24-bit mantissa and the 8-bit exponent
        let mantissa = ((value << 8) as i32) >> 8;
        let exponent = (value as i32) >> 24;

        let scale = f32::from_bits(((exponent + 127) as u32) << 23);
        *word = (scale * mantissa as f32).to_bits();
    }
}

/// Decodes YCoCg colors back to the unsigned component grid in place.
///
/// On streams no encoder produced (a zero alpha byte, whose recovered scale is
/// zero), the scale factor becomes non-finite and the saturating float-to-int
/// conversion pins the affected components; the result is well-defined but
/// carries no color information.
fn decode_color<T: ColorComponent>(data: &mut [T]) {
    let max = T::MAX;

    for vertex in data.chunks_exact_mut(4) {
        // smear the alpha high bit down to recover the encoded scale
        let mut color_scale = vertex[3].zero_extend();
        color_scale |= color_scale >> 1;
        color_scale |= color_scale >> 2;
        color_scale |= color_scale >> 4;
        color_scale |= color_scale >> 8;

        let luma = vertex[0].zero_extend();
        let co = vertex[1].sign_extend();
        let cg = vertex[2].sign_extend();

        let r = luma + co - cg;
        let g = luma + cg;
        let b = luma - co - cg;

        // restore the alpha bit that encoding folded into the scale flag
        let alpha = vertex[3].zero_extend();
        let alpha = ((alpha << 1) & color_scale) | (alpha & 1);

        let scale = max / color_scale as f32;
        vertex[0] = T::from_i32(round_unsigned(r as f32 * scale));
        vertex[1] = T::from_i32(round_unsigned(g as f32 * scale));
        vertex[2] = T::from_i32(round_unsigned(b as f32 * scale));
        vertex[3] = T::from_i32(round_unsigned(alpha as f32 * scale));
    }
}

/// Rounds a non-negative float to the nearest integer.
fn round_unsigned(value: f32) -> i32 {
    (value + 0.5) as i32
}

/// The SSE2 YCoCg color decoder for 8-bit components.
///
/// Recovers four pixels per iteration. The scale comes from `rcpps`, a hardware
/// reciprocal approximation, so its output can round differently from the
/// exact-arithmetic scalar path.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_color8_sse(data: &mut [u8]) {
    use crate::simd::x86::{load_u8x16, store_u8x16};
    use core::arch::x86_64::*;

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [u8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let c4 = load_u8x16(chunk);

        let yf = _mm_and_si128(c4, _mm_set1_epi32(0xff));
        let cof = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(c4));
        let cgf = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(c4));
        let mut af = _mm_srli_epi32::<24>(c4);

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<1>(as_));
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<2>(as_));
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<4>(as_));

        // widen alpha by one bit so it shares the other components' range
        af = _mm_or_si128(
            _mm_and_si128(_mm_slli_epi32::<1>(af), as_),
            _mm_and_si128(af, _mm_set1_epi32(1)),
        );

        let ss = _mm_mul_ps(_mm_set1_ps(255.0), _mm_rcp_ps(_mm_cvtepi32_ps(as_)));

        let rf = _mm_add_epi32(yf, _mm_sub_epi32(cof, cgf));
        let gf = _mm_add_epi32(yf, cgf);
        let bf = _mm_sub_epi32(yf, _mm_add_epi32(cof, cgf));

        let rr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(rf), ss));
        let gr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(gf), ss));
        let br = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(bf), ss));
        let ar = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(af), ss));

        let mut res = rr;
        res = _mm_or_si128(res, _mm_slli_epi32::<8>(gr));
        res = _mm_or_si128(res, _mm_slli_epi32::<16>(br));
        res = _mm_or_si128(res, _mm_slli_epi32::<24>(ar));

        store_u8x16(chunk, res);
    }
}

/// Runs the vectorized 8-bit color decoder over `data`, decoding any 1 to 3
/// trailing pixels through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_color8_dispatch(data: &mut [u8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color8_sse(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color8_sse(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The wasm SIMD YCoCg color decoder for 8-bit components.
///
/// Unlike the SSE kernel this divides exactly rather than reciprocating, and
/// rounds with the add-a-large-constant trick.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_color8_simd128(data: &mut [u8]) {
    use crate::simd::wasm::{load_u8x16, store_u8x16};
    use core::arch::wasm32::*;

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [u8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let c4 = load_u8x16(chunk);

        let yf = v128_and(c4, i32x4_splat(0xff));
        let cof = i32x4_shr(i32x4_shl(c4, 16), 24);
        let cgf = i32x4_shr(i32x4_shl(c4, 8), 24);
        let mut af = u32x4_shr(c4, 24);

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = v128_or(as_, i32x4_shr(as_, 1));
        as_ = v128_or(as_, i32x4_shr(as_, 2));
        as_ = v128_or(as_, i32x4_shr(as_, 4));

        af = v128_or(
            v128_and(i32x4_shl(af, 1), as_),
            v128_and(af, i32x4_splat(1)),
        );

        let ss = f32x4_div(f32x4_splat(255.0), f32x4_convert_i32x4(as_));

        let rf = i32x4_add(yf, i32x4_sub(cof, cgf));
        let gf = i32x4_add(yf, cgf);
        let bf = i32x4_sub(yf, i32x4_add(cof, cgf));

        let fsnap = f32x4_splat((3 << 22) as f32);
        let rr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(rf), ss), fsnap);
        let gr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(gf), ss), fsnap);
        let br = f32x4_add(f32x4_mul(f32x4_convert_i32x4(bf), ss), fsnap);
        let ar = f32x4_add(f32x4_mul(f32x4_convert_i32x4(af), ss), fsnap);

        let mut res = v128_and(rr, i32x4_splat(0xff));
        res = v128_or(res, i32x4_shl(v128_and(gr, i32x4_splat(0xff)), 8));
        res = v128_or(res, i32x4_shl(v128_and(br, i32x4_splat(0xff)), 16));
        res = v128_or(res, i32x4_shl(ar, 24));

        store_u8x16(chunk, res);
    }
}

/// Runs the wasm 8-bit color decoder, decoding any 1 to 3 trailing pixels
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_color8_dispatch(data: &mut [u8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color8_simd128(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color8_simd128(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The NEON YCoCg color decoder for 8-bit components.
///
/// The scale comes from `vrecpe`, a reciprocal estimate, so its output drifts
/// furthest from the exact-arithmetic scalar path.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_color8_neon(data: &mut [u8]) {
    use crate::simd::neon_bytes::{load_i32x4_from_u8, store_i32x4_to_u8};
    use core::arch::aarch64::*;

    for chunk in data.chunks_exact_mut(16) {
        let chunk: &mut [u8; 16] = chunk.try_into().expect("chunks_exact_mut yields 16");
        let c4 = load_i32x4_from_u8(chunk);

        let yf = vandq_s32(c4, vdupq_n_s32(0xff));
        let cof = vshrq_n_s32::<24>(vshlq_n_s32::<16>(c4));
        let cgf = vshrq_n_s32::<24>(vshlq_n_s32::<8>(c4));
        let mut af = vreinterpretq_s32_u32(vshrq_n_u32::<24>(vreinterpretq_u32_s32(c4)));

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = vorrq_s32(as_, vshrq_n_s32::<1>(as_));
        as_ = vorrq_s32(as_, vshrq_n_s32::<2>(as_));
        as_ = vorrq_s32(as_, vshrq_n_s32::<4>(as_));

        // widen alpha by one bit so it shares the other components' range
        af = vorrq_s32(
            vandq_s32(vshlq_n_s32::<1>(af), as_),
            vandq_s32(af, vdupq_n_s32(1)),
        );

        let ss = vmulq_f32(vdupq_n_f32(255.0), vrecpeq_f32(vcvtq_f32_s32(as_)));

        let rf = vaddq_s32(yf, vsubq_s32(cof, cgf));
        let gf = vaddq_s32(yf, cgf);
        let bf = vsubq_s32(yf, vaddq_s32(cof, cgf));

        let fsnap = vdupq_n_f32((3 << 22) as f32);
        let rr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(rf), ss));
        let gr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(gf), ss));
        let br = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(bf), ss));
        let ar = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(af), ss));

        // stack r, g, b, a into one lane a byte at a time
        let res = vsliq_n_s32::<8>(rr, vsliq_n_s32::<8>(gr, vsliq_n_s32::<8>(br, ar)));

        store_i32x4_to_u8(chunk, res);
    }
}

/// Runs the NEON 8-bit color decoder, decoding any 1 to 3 trailing pixels
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_color8_dispatch(data: &mut [u8]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color8_neon(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u8; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color8_neon(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// Decodes YCoCg colors stored as four unsigned bytes per vertex.
pub fn decode_filter_color8(data: &mut [u8]) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        // SAFETY: the vector path is gated to targets whose baseline includes the
        // features it declares, so entering it is always sound here. On wasm those
        // features are enabled for the whole module, which makes the block
        // redundant there and only there.
        #[allow(unsafe_code, unused_unsafe)]
        return unsafe { decode_color8_dispatch(data) };
    }
    #[allow(unreachable_code)]
    decode_color(data);
}

/// The SSE2 YCoCg color decoder for 16-bit components.
///
/// Recovers four pixels per iteration. Unlike the 8-bit kernel this uses exact
/// division; a hardware reciprocal estimate is too coarse for 16-bit precision.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_color16_sse(data: &mut [u16]) {
    use crate::simd::x86::{load_u16x8, store_u16x8};
    use core::arch::x86_64::*;

    // four pixels span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (q0, q1) = pair.split_at_mut(8);
        let q0: &mut [u16; 8] = q0.try_into().expect("split at 8");
        let q1: &mut [u16; 8] = q1.try_into().expect("split at 8");
        let c4_0 = load_u16x8(q0);
        let c4_1 = load_u16x8(q1);

        let c4_yco = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
            _mm_castsi128_ps(c4_0),
            _mm_castsi128_ps(c4_1),
        ));
        let c4_cga = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(
            _mm_castsi128_ps(c4_0),
            _mm_castsi128_ps(c4_1),
        ));

        let yf = _mm_and_si128(c4_yco, _mm_set1_epi32(0xffff));
        let cof = _mm_srai_epi32::<16>(c4_yco);
        let cgf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(c4_cga));
        let mut af = _mm_srli_epi32::<16>(c4_cga);

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<1>(as_));
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<2>(as_));
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<4>(as_));
        as_ = _mm_or_si128(as_, _mm_srli_epi32::<8>(as_));

        af = _mm_or_si128(
            _mm_and_si128(_mm_slli_epi32::<1>(af), as_),
            _mm_and_si128(af, _mm_set1_epi32(1)),
        );

        let ss = _mm_div_ps(_mm_set1_ps(65535.0), _mm_cvtepi32_ps(as_));

        let rf = _mm_add_epi32(yf, _mm_sub_epi32(cof, cgf));
        let gf = _mm_add_epi32(yf, cgf);
        let bf = _mm_sub_epi32(yf, _mm_add_epi32(cof, cgf));

        let rr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(rf), ss));
        let gr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(gf), ss));
        let br = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(bf), ss));
        let ar = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(af), ss));

        let rbr = _mm_or_si128(
            _mm_and_si128(rr, _mm_set1_epi32(0xffff)),
            _mm_slli_epi32::<16>(br),
        );
        let gar = _mm_or_si128(
            _mm_and_si128(gr, _mm_set1_epi32(0xffff)),
            _mm_slli_epi32::<16>(ar),
        );

        store_u16x8(q0, _mm_unpacklo_epi16(rbr, gar));
        store_u16x8(q1, _mm_unpackhi_epi16(rbr, gar));
    }
}

/// Runs the vectorized 16-bit color decoder over `data`, decoding any 1 to 3
/// trailing pixels through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
fn decode_color16_dispatch(data: &mut [u16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color16_sse(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color16_sse(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The wasm SIMD YCoCg color decoder for 16-bit components.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_color16_simd128(data: &mut [u16]) {
    use crate::simd::wasm::{load_u16x8, store_u16x8};
    use core::arch::wasm32::*;

    // four pixels span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (q0, q1) = pair.split_at_mut(8);
        let q0: &mut [u16; 8] = q0.try_into().expect("split at 8");
        let q1: &mut [u16; 8] = q1.try_into().expect("split at 8");
        let (c4_0, c4_1) = (load_u16x8(q0), load_u16x8(q1));

        let c4_yco = i32x4_shuffle::<0, 2, 4, 6>(c4_0, c4_1);
        let c4_cga = i32x4_shuffle::<1, 3, 5, 7>(c4_0, c4_1);

        let yf = v128_and(c4_yco, i32x4_splat(0xffff));
        let cof = i32x4_shr(c4_yco, 16);
        let cgf = i32x4_shr(i32x4_shl(c4_cga, 16), 16);
        let mut af = u32x4_shr(c4_cga, 16);

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = v128_or(as_, i32x4_shr(as_, 1));
        as_ = v128_or(as_, i32x4_shr(as_, 2));
        as_ = v128_or(as_, i32x4_shr(as_, 4));
        as_ = v128_or(as_, i32x4_shr(as_, 8));

        af = v128_or(
            v128_and(i32x4_shl(af, 1), as_),
            v128_and(af, i32x4_splat(1)),
        );

        let ss = f32x4_div(f32x4_splat(65535.0), f32x4_convert_i32x4(as_));

        let rf = i32x4_add(yf, i32x4_sub(cof, cgf));
        let gf = i32x4_add(yf, cgf);
        let bf = i32x4_sub(yf, i32x4_add(cof, cgf));

        let fsnap = f32x4_splat((3 << 22) as f32);
        let rr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(rf), ss), fsnap);
        let gr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(gf), ss), fsnap);
        let br = f32x4_add(f32x4_mul(f32x4_convert_i32x4(bf), ss), fsnap);
        let ar = f32x4_add(f32x4_mul(f32x4_convert_i32x4(af), ss), fsnap);

        let rbr = v128_or(v128_and(rr, i32x4_splat(0xffff)), i32x4_shl(br, 16));
        let gar = v128_or(v128_and(gr, i32x4_splat(0xffff)), i32x4_shl(ar, 16));

        let res_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rbr, gar);
        let res_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rbr, gar);

        store_u16x8(q0, res_0);
        store_u16x8(q1, res_1);
    }
}

/// Runs the wasm 16-bit color decoder, decoding any 1 to 3 trailing pixels
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn decode_color16_dispatch(data: &mut [u16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color16_simd128(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color16_simd128(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// The NEON YCoCg color decoder for 16-bit components.
///
/// Unlike the 8-bit kernel this divides exactly rather than reciprocating; a
/// reciprocal estimate is too coarse for 16-bit precision.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_color16_neon(data: &mut [u16]) {
    use crate::simd::neon_pairs::{load_i32x4_from_u16, store_i32x4_to_u16};
    use core::arch::aarch64::*;

    // four pixels span two 8-lane chunks
    for pair in data.chunks_exact_mut(16) {
        let (q0, q1) = pair.split_at_mut(8);
        let q0: &mut [u16; 8] = q0.try_into().expect("split at 8");
        let q1: &mut [u16; 8] = q1.try_into().expect("split at 8");
        let c4_0 = load_i32x4_from_u16(q0);
        let c4_1 = load_i32x4_from_u16(q1);

        let c4_yco = vuzp1q_s32(c4_0, c4_1);
        let c4_cga = vuzp2q_s32(c4_0, c4_1);

        let yf = vandq_s32(c4_yco, vdupq_n_s32(0xffff));
        let cof = vshrq_n_s32::<16>(c4_yco);
        let cgf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(c4_cga));
        let mut af = vreinterpretq_s32_u32(vshrq_n_u32::<16>(vreinterpretq_u32_s32(c4_cga)));

        // smear the alpha high bit down to recover the encoded scale
        let mut as_ = af;
        as_ = vorrq_s32(as_, vshrq_n_s32::<1>(as_));
        as_ = vorrq_s32(as_, vshrq_n_s32::<2>(as_));
        as_ = vorrq_s32(as_, vshrq_n_s32::<4>(as_));
        as_ = vorrq_s32(as_, vshrq_n_s32::<8>(as_));

        af = vorrq_s32(
            vandq_s32(vshlq_n_s32::<1>(af), as_),
            vandq_s32(af, vdupq_n_s32(1)),
        );

        let ss = vdivq_f32(vdupq_n_f32(65535.0), vcvtq_f32_s32(as_));

        let rf = vaddq_s32(yf, vsubq_s32(cof, cgf));
        let gf = vaddq_s32(yf, cgf);
        let bf = vsubq_s32(yf, vaddq_s32(cof, cgf));

        let fsnap = vdupq_n_f32((3 << 22) as f32);
        let rr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(rf), ss));
        let gr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(gf), ss));
        let br = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(bf), ss));
        let ar = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(af), ss));

        let rbr = vsliq_n_s32::<16>(rr, br);
        let gar = vsliq_n_s32::<16>(gr, ar);

        let res_0 = vreinterpretq_s32_s16(vzip1q_s16(
            vreinterpretq_s16_s32(rbr),
            vreinterpretq_s16_s32(gar),
        ));
        let res_1 = vreinterpretq_s32_s16(vzip2q_s16(
            vreinterpretq_s16_s32(rbr),
            vreinterpretq_s16_s32(gar),
        ));

        store_i32x4_to_u16(q0, res_0);
        store_i32x4_to_u16(q1, res_1);
    }
}

/// Runs the NEON 16-bit color decoder, decoding any 1 to 3 trailing pixels
/// through a zero-padded scratch buffer.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
fn decode_color16_dispatch(data: &mut [u16]) {
    let count = data.len() / 4;
    let count4 = count & !3;

    decode_color16_neon(&mut data[..count4 * 4]);

    if count4 < count {
        let tail_len = (count - count4) * 4;
        let mut tail = [0u16; 16];
        tail[..tail_len].copy_from_slice(&data[count4 * 4..count4 * 4 + tail_len]);
        decode_color16_neon(&mut tail);
        data[count4 * 4..count4 * 4 + tail_len].copy_from_slice(&tail[..tail_len]);
    }
}

/// Decodes YCoCg colors stored as four unsigned 16-bit values per vertex.
pub fn decode_filter_color16(data: &mut [u16]) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        // SAFETY: the vector path is gated to targets whose baseline includes the
        // features it declares, so entering it is always sound here. On wasm those
        // features are enabled for the whole module, which makes the block
        // redundant there and only there.
        #[allow(unsafe_code, unused_unsafe)]
        return unsafe { decode_color16_dispatch(data) };
    }
    #[allow(unreachable_code)]
    decode_color(data);
}

/// Encodes unit normals as octahedral coordinates on a signed grid.
///
/// `data` holds four floats per vertex (the normal plus an extra value carried
/// into the fourth component); `destination` receives four signed components per
/// vertex. `bits` is the precision for the octahedral pair.
fn encode_oct<T: SignedComponent>(destination: &mut [T], bits: u32, data: &[f32]) {
    for (out, normal) in destination.chunks_exact_mut(4).zip(data.chunks_exact(4)) {
        let mut nx = normal[0];
        let mut ny = normal[1];
        let nz = normal[2];
        let nw = normal[3];

        let length = nx.abs() + ny.abs() + nz.abs();
        let inv_length = if length == 0.0 { 0.0 } else { 1.0 / length };
        nx *= inv_length;
        ny *= inv_length;

        // upper hemisphere keeps (x, y); lower hemisphere folds across the edges
        let u = if nz >= 0.0 {
            nx
        } else {
            (1.0 - ny.abs()) * if nx >= 0.0 { 1.0 } else { -1.0 }
        };
        let v = if nz >= 0.0 {
            ny
        } else {
            (1.0 - nx.abs()) * if ny >= 0.0 { 1.0 } else { -1.0 }
        };

        out[0] = T::from_i32(quantize_snorm(u, bits));
        out[1] = T::from_i32(quantize_snorm(v, bits));
        out[2] = T::from_i32(quantize_snorm(1.0, bits));
        out[3] = T::from_i32(quantize_snorm(nw, T::W_BITS));
    }
}

/// Encodes unit normals as octahedral signed bytes (`bits` in `2..=8`).
pub fn encode_filter_oct8(destination: &mut [i8], bits: u32, data: &[f32]) {
    debug_assert!((2..=8).contains(&bits));
    encode_oct(destination, bits, data);
}

/// Encodes unit normals as octahedral signed 16-bit values (`bits` in `2..=16`).
pub fn encode_filter_oct16(destination: &mut [i16], bits: u32, data: &[f32]) {
    debug_assert!((2..=16).contains(&bits));
    encode_oct(destination, bits, data);
}

/// Encodes unit quaternions by dropping the largest component.
///
/// `data` holds four floats per quaternion; `destination` receives four signed
/// 16-bit values per quaternion. `bits` is the per-component precision
/// (`4..=16`).
pub fn encode_filter_quat(destination: &mut [i16], bits: u32, data: &[f32]) {
    debug_assert!((4..=16).contains(&bits));

    let scaler = 2.0f32.sqrt();

    for (out, quat) in destination.chunks_exact_mut(4).zip(data.chunks_exact(4)) {
        // find the component with the largest magnitude to drop
        let mut largest = 0usize;
        if quat[1].abs() > quat[largest].abs() {
            largest = 1;
        }
        if quat[2].abs() > quat[largest].abs() {
            largest = 2;
        }
        if quat[3].abs() > quat[largest].abs() {
            largest = 3;
        }

        // double cover lets us fix the dropped component's sign to positive
        let sign = if quat[largest] < 0.0 { -1.0 } else { 1.0 };

        out[0] = quantize_snorm(quat[(largest + 1) & 3] * scaler * sign, bits) as i16;
        out[1] = quantize_snorm(quat[(largest + 2) & 3] * scaler * sign, bits) as i16;
        out[2] = quantize_snorm(quat[(largest + 3) & 3] * scaler * sign, bits) as i16;
        out[3] = ((quantize_snorm(1.0, bits) & !3) | largest as i32) as i16;
    }
}

/// How [`encode_filter_exp`] chooses the shared exponent for each value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExpMode {
    /// One exponent per component index, set independently each vertex.
    Separate,
    /// One exponent shared by all components of a vertex.
    SharedVector,
    /// One exponent per component index, shared across all vertices.
    SharedComponent,
    /// Like `Separate` but exponents are clamped to be non-negative.
    Clamped,
}

/// Extracts the base-2 exponent of a float, biased up by one so the implicit
/// mantissa leading bit is accounted for.
fn opt_log2(value: f32) -> i32 {
    ((value.to_bits() >> 23) & 0xff) as i32 - 127 + 1
}

/// Reconstructs `2.pow(exponent)` as a float by writing the exponent field.
fn opt_exp2(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// Encodes floats as shared-exponent fixed point.
///
/// `data` and `destination` hold `stride / 4` values per vertex. `bits` is the
/// mantissa precision (`1..=24`) and `mode` selects how exponents are shared.
pub fn encode_filter_exp(
    destination: &mut [u32],
    stride: usize,
    bits: u32,
    data: &[f32],
    mode: ExpMode,
) {
    debug_assert!(stride > 0 && stride.is_multiple_of(4) && stride <= 256);
    debug_assert!((1..=24).contains(&bits));

    let stride_float = stride / std::mem::size_of::<f32>();
    let count = destination.len() / stride_float;
    const MIN_EXP: i32 = -100;

    let mut component_exp = vec![0i32; stride_float];
    for slot in &mut component_exp {
        *slot = if mode == ExpMode::Separate {
            0
        } else {
            MIN_EXP
        };
    }

    // the shared-component mode needs a full pass to find the per-component max
    if mode == ExpMode::SharedComponent {
        for vertex in data.chunks_exact(stride_float) {
            for (slot, &value) in component_exp.iter_mut().zip(vertex) {
                *slot = (*slot).max(opt_log2(value));
            }
        }
    }

    for i in 0..count {
        let vertex = &data[i * stride_float..(i + 1) * stride_float];
        let out = &mut destination[i * stride_float..(i + 1) * stride_float];

        let mut vector_exp = MIN_EXP;
        match mode {
            ExpMode::SharedVector => {
                for &value in vertex {
                    vector_exp = vector_exp.max(opt_log2(value));
                }
            }
            ExpMode::Separate => {
                for (slot, &value) in component_exp.iter_mut().zip(vertex) {
                    // a zero keeps the previous exponent so runs stay compressible
                    if value != 0.0 {
                        *slot = MIN_EXP.max(opt_log2(value));
                    }
                }
            }
            ExpMode::Clamped => {
                for (slot, &value) in component_exp.iter_mut().zip(vertex) {
                    *slot = 0.max(opt_log2(value));
                }
            }
            ExpMode::SharedComponent => {}
        }

        for (j, (slot, &value)) in out.iter_mut().zip(vertex).enumerate() {
            let mut exp = if mode == ExpMode::SharedVector {
                vector_exp
            } else {
                component_exp[j]
            };
            // make room for a bits-wide signed mantissa
            exp -= (bits - 1) as i32;

            let mantissa_mask = (1i32 << 24) - 1;
            let mantissa = round_signed(value * opt_exp2(-exp));
            *slot = (mantissa & mantissa_mask) as u32 | ((exp as u32) << 24);
        }
    }
}

/// Encodes colors as YCoCg-R with a truncated chroma so decoding is exact.
fn encode_color<T: ColorComponent>(destination: &mut [T], bits: u32, data: &[f32]) {
    for (out, color) in destination.chunks_exact_mut(4).zip(data.chunks_exact(4)) {
        let r = quantize_unorm(color[0], bits);
        let g = quantize_unorm(color[1], bits);
        let b = quantize_unorm(color[2], bits);

        let co = (r - b) / 2;
        let tmp = b + co;
        let cg = (g - tmp) / 2;
        let luma = tmp + cg;

        debug_assert!(
            (((luma + co - cg) | (luma + cg) | (luma - co - cg)) as u32) < (1u32 << bits)
        );

        // alpha keeps bits-1 bits with the top bit set as the scale flag
        let alpha = (quantize_unorm(color[3], bits) >> 1) | (1 << (bits - 1));

        out[0] = T::from_i32(luma);
        out[1] = T::from_i32(co);
        out[2] = T::from_i32(cg);
        out[3] = T::from_i32(alpha);
    }
}

/// Encodes colors as YCoCg unsigned bytes (`bits` in `2..=8`).
pub fn encode_filter_color8(destination: &mut [u8], bits: u32, data: &[f32]) {
    debug_assert!((2..=8).contains(&bits));
    encode_color(destination, bits, data);
}

/// Encodes colors as YCoCg unsigned 16-bit values (`bits` in `2..=16`).
pub fn encode_filter_color16(destination: &mut [u16], bits: u32, data: &[f32]) {
    debug_assert!((2..=16).contains(&bits));
    encode_color(destination, bits, data);
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_decodeFilterOct(buffer: *mut u8, count: usize, stride: usize);
        fn meshopt_decodeFilterQuat(buffer: *mut u8, count: usize, stride: usize);
        fn meshopt_decodeFilterExp(buffer: *mut u8, count: usize, stride: usize);
        fn meshopt_decodeFilterColor(buffer: *mut u8, count: usize, stride: usize);
        fn meshopt_encodeFilterOct(
            destination: *mut u8,
            count: usize,
            stride: usize,
            bits: i32,
            data: *const f32,
        );
        fn meshopt_encodeFilterQuat(
            destination: *mut u8,
            count: usize,
            stride: usize,
            bits: i32,
            data: *const f32,
        );
        fn meshopt_encodeFilterExp(
            destination: *mut u8,
            count: usize,
            stride: usize,
            bits: i32,
            data: *const f32,
            mode: i32,
        );
        fn meshopt_encodeFilterColor(
            destination: *mut u8,
            count: usize,
            stride: usize,
            bits: i32,
            data: *const f32,
        );
    }

    /// Random floats drawn uniformly from `-range..range`.
    fn random_floats(rng: &mut ChaCha8Rng, n: usize, range: f32) -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-range..range)).collect()
    }

    /// The octahedral normal decoder matches the reference for both 8-bit and
    /// 16-bit components on random encoded input.
    #[test]
    fn decode_oct_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(110);
        for _ in 0..20000 {
            let count = rng.gen_range(1usize..=20);

            let mut got8: Vec<i8> = (0..count * 4).map(|_| rng.gen()).collect();
            let mut want8 = got8.clone();
            decode_filter_oct8(&mut got8);
            unsafe { meshopt_decodeFilterOct(want8.as_mut_ptr() as *mut u8, count, 4) };
            assert_eq!(got8, want8);

            let mut got16: Vec<i16> = (0..count * 4).map(|_| rng.gen()).collect();
            let mut want16 = got16.clone();
            decode_filter_oct16(&mut got16);
            unsafe { meshopt_decodeFilterOct(want16.as_mut_ptr() as *mut u8, count, 8) };
            assert_eq!(got16, want16);
        }
    }

    /// The quaternion tangent-frame decoder matches the reference on random
    /// 16-bit input.
    #[test]
    fn decode_quat_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(111);
        for _ in 0..20000 {
            let count = rng.gen_range(1usize..=20);
            let mut got: Vec<i16> = (0..count * 4).map(|_| rng.gen()).collect();
            let mut want = got.clone();
            decode_filter_quat(&mut got);
            unsafe { meshopt_decodeFilterQuat(want.as_mut_ptr() as *mut u8, count, 8) };
            assert_eq!(got, want);
        }
    }

    /// The shared-exponent float decoder matches the reference's decoded
    /// floats, compared by bit pattern, on random inputs and strides.
    #[test]
    fn decode_exp_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(112);
        for _ in 0..20000 {
            let count = rng.gen_range(1usize..=20);
            let stride = rng.gen_range(1usize..=8) * 4;
            let elements = count * (stride / 4);
            let mut got: Vec<u32> = (0..elements).map(|_| rng.gen()).collect();
            let mut want = got.clone();
            decode_filter_exp(&mut got);
            unsafe { meshopt_decodeFilterExp(want.as_mut_ptr() as *mut u8, count, stride) };
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(f32::from_bits(*g).to_bits(), f32::from_bits(*w).to_bits());
            }
        }
    }

    /// The YCoCg color decoder matches the reference for 8-bit and 16-bit
    /// components, checked on encoder-produced streams because the reference
    /// decode is undefined on bytes no encoder emits.
    #[test]
    fn decode_color_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(113);
        for _ in 0..20000 {
            let count = rng.gen_range(1usize..=20);

            // Only encoder-produced streams are compared. On bytes no encoder
            // emits (for example a zero alpha, whose recovered scale is zero)
            // the reference decoder's float-to-int cast overflows, which is
            // undefined in C and lands differently per CPU (x86 SSE yields
            // INT_MIN, ARM saturates), so there is no single oracle answer.
            // This decoder saturates instead; see decode_color. Colors beyond
            // [0, 1] exercise the encoder's clamping edges.
            let colors: Vec<f32> = (0..count * 4)
                .map(|_| rng.gen_range(-0.25f32..1.25))
                .collect();

            let bits8 = rng.gen_range(2u32..=8);
            let mut got8 = vec![0u8; count * 4];
            encode_filter_color8(&mut got8, bits8, &colors);
            let mut want8 = got8.clone();
            decode_filter_color8(&mut got8);
            unsafe { meshopt_decodeFilterColor(want8.as_mut_ptr(), count, 4) };
            assert_eq!(got8, want8);

            let bits16 = rng.gen_range(2u32..=16);
            let mut got16 = vec![0u16; count * 4];
            encode_filter_color16(&mut got16, bits16, &colors);
            let mut want16 = got16.clone();
            decode_filter_color16(&mut got16);
            unsafe { meshopt_decodeFilterColor(want16.as_mut_ptr() as *mut u8, count, 8) };
            assert_eq!(got16, want16);
        }
    }

    /// The octahedral normal encoder matches the reference for 8-bit and 16-bit
    /// outputs at random bit depths on random input vectors.
    #[test]
    fn encode_oct_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(114);
        for _ in 0..10000 {
            let count = rng.gen_range(1usize..=20);
            let data = random_floats(&mut rng, count * 4, 2.0);

            let bits8 = rng.gen_range(2i32..=8);
            let mut got8 = vec![0i8; count * 4];
            encode_filter_oct8(&mut got8, bits8 as u32, &data);
            let mut want8 = vec![0i8; count * 4];
            unsafe {
                meshopt_encodeFilterOct(
                    want8.as_mut_ptr() as *mut u8,
                    count,
                    4,
                    bits8,
                    data.as_ptr(),
                )
            };
            assert_eq!(got8, want8);

            let bits16 = rng.gen_range(2i32..=16);
            let mut got16 = vec![0i16; count * 4];
            encode_filter_oct16(&mut got16, bits16 as u32, &data);
            let mut want16 = vec![0i16; count * 4];
            unsafe {
                meshopt_encodeFilterOct(
                    want16.as_mut_ptr() as *mut u8,
                    count,
                    8,
                    bits16,
                    data.as_ptr(),
                )
            };
            assert_eq!(got16, want16);
        }
    }

    /// The quaternion encoder matches the reference at random bit depths on
    /// random input quaternions.
    #[test]
    fn encode_quat_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(115);
        for _ in 0..10000 {
            let count = rng.gen_range(1usize..=20);
            let data = random_floats(&mut rng, count * 4, 2.0);
            let bits = rng.gen_range(4i32..=16);
            let mut got = vec![0i16; count * 4];
            encode_filter_quat(&mut got, bits as u32, &data);
            let mut want = vec![0i16; count * 4];
            unsafe {
                meshopt_encodeFilterQuat(
                    want.as_mut_ptr() as *mut u8,
                    count,
                    8,
                    bits,
                    data.as_ptr(),
                )
            };
            assert_eq!(got, want);
        }
    }

    /// The shared-exponent float encoder matches the reference across all four
    /// exponent-sharing modes at random bit depths and strides.
    #[test]
    fn encode_exp_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(116);
        let modes = [
            (ExpMode::Separate, 0i32),
            (ExpMode::SharedVector, 1),
            (ExpMode::SharedComponent, 2),
            (ExpMode::Clamped, 3),
        ];
        for _ in 0..8000 {
            let count = rng.gen_range(1usize..=20);
            let stride = rng.gen_range(1usize..=8) * 4;
            let elements = count * (stride / 4);
            let data = random_floats(&mut rng, elements, 8.0);
            let bits = rng.gen_range(1i32..=24);
            let (mode, mode_c) = modes[rng.gen_range(0..4)];

            let mut got = vec![0u32; elements];
            encode_filter_exp(&mut got, stride, bits as u32, &data, mode);
            let mut want = vec![0u32; elements];
            unsafe {
                meshopt_encodeFilterExp(
                    want.as_mut_ptr() as *mut u8,
                    count,
                    stride,
                    bits,
                    data.as_ptr(),
                    mode_c,
                )
            };
            assert_eq!(got, want);
        }
    }

    /// The YCoCg color encoder matches the reference for 8-bit and 16-bit
    /// outputs at random bit depths on colors in [0, 1).
    #[test]
    fn encode_color_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(117);
        for _ in 0..10000 {
            let count = rng.gen_range(1usize..=20);
            let data: Vec<f32> = (0..count * 4).map(|_| rng.gen_range(0.0f32..1.0)).collect();

            let bits8 = rng.gen_range(2i32..=8);
            let mut got8 = vec![0u8; count * 4];
            encode_filter_color8(&mut got8, bits8 as u32, &data);
            let mut want8 = vec![0u8; count * 4];
            unsafe {
                meshopt_encodeFilterColor(want8.as_mut_ptr(), count, 4, bits8, data.as_ptr())
            };
            assert_eq!(got8, want8);

            let bits16 = rng.gen_range(2i32..=16);
            let mut got16 = vec![0u16; count * 4];
            encode_filter_color16(&mut got16, bits16 as u32, &data);
            let mut want16 = vec![0u16; count * 4];
            unsafe {
                meshopt_encodeFilterColor(
                    want16.as_mut_ptr() as *mut u8,
                    count,
                    8,
                    bits16,
                    data.as_ptr(),
                )
            };
            assert_eq!(got16, want16);
        }
    }
}
