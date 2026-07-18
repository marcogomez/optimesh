//! Packing of floating-point attributes into compact fixed-point and
//! reduced-precision representations, and the exponent search that drives
//! shared-exponent position encoding.

use libm::{frexpf, ldexpf};

/// Quantizes a value in `[0, 1]` to a `bits`-wide unsigned integer.
///
/// The value is clamped into range, scaled so that `1.0` maps to the largest
/// representable integer (`2.pow(bits) - 1`), and rounded to nearest. This is
/// how a unit-interval quantity such as a normalized color channel or texture
/// coordinate is packed into a small integer field.
///
/// `bits` is the width of that field and is expected to be in `1..=24` (wider
/// fields overflow the signed grid the scale is computed on).
pub fn quantize_unorm(value: f32, bits: u32) -> i32 {
    let scale = ((1i32 << bits) - 1) as f32;

    // The comparisons are written out instead of using `clamp` on purpose: a
    // NaN input must collapse to the low end of the range, and `f32::clamp`
    // would propagate the NaN instead. With `>=`/`<=`, a NaN fails both tests
    // and falls through to `0`.
    let clamped = if value >= 0.0 { value } else { 0.0 };
    let clamped = if clamped <= 1.0 { clamped } else { 1.0 };

    (clamped * scale + 0.5) as i32
}

/// Quantizes a value in `[-1, 1]` to a `bits`-wide signed integer.
///
/// The value is clamped into range and scaled so that `1.0` maps to the largest
/// positive integer on a signed `bits`-wide grid (`2.pow(bits - 1) - 1`).
/// Rounding is away from zero (add a half whose sign follows the value), which
/// keeps the mapping symmetric about zero. This is the signed counterpart to
/// [`quantize_unorm`], used for quantities like surface normals.
///
/// `bits` is the field width and must be at least 1; it is expected to be in
/// `1..=24`.
pub fn quantize_snorm(value: f32, bits: u32) -> i32 {
    let scale = ((1i32 << (bits - 1)) - 1) as f32;

    let round = if value >= 0.0 { 0.5 } else { -0.5 };

    // Same reason as in `quantize_unorm`: explicit comparisons so a NaN clamps
    // to a bound rather than poisoning the result.
    let clamped = if value >= -1.0 { value } else { -1.0 };
    let clamped = if clamped <= 1.0 { clamped } else { 1.0 };

    (clamped * scale + round) as i32
}

/// Converts a 32-bit float to the bit pattern of an IEEE-754 half (binary16).
///
/// The result is the 16 raw bits of the half, not a numeric value. Rounding is
/// round-to-nearest. Magnitudes too small for a normal half flush to zero, ones
/// too large saturate to infinity, and any NaN becomes a quiet NaN. Pair it
/// with [`dequantize_half`] to read the value back.
pub fn quantize_half(value: f32) -> u16 {
    let bits = value.to_bits();

    let sign = ((bits >> 16) & 0x8000) as i32;
    let exponent_mantissa = (bits & 0x7fff_ffff) as i32;

    // Rebias the exponent from the float-32 bias (127) to the half bias (15),
    // a difference of 112 in exponent units, and add half an ulp of the half
    // mantissa (bit 12) to round to nearest before discarding the low 13 bits.
    let mut half = (exponent_mantissa - (112 << 23) + (1 << 12)) >> 13;

    // 113 is the smallest float-32 exponent that still lands on a normal half;
    // anything below it underflows to zero.
    if exponent_mantissa < (113 << 23) {
        half = 0;
    }
    // 143 is the first exponent that overflows the half range, which saturates
    // to the infinity pattern.
    if exponent_mantissa >= (143 << 23) {
        half = 0x7c00;
    }
    // a float-32 NaN (exponent all ones with a nonzero mantissa) maps to a
    // single quiet-NaN pattern
    if exponent_mantissa > (255 << 23) {
        half = 0x7e00;
    }

    (sign | half) as u16
}

/// Converts the bit pattern of an IEEE-754 half back to a 32-bit float.
///
/// `half` is the 16 raw bits as produced by [`quantize_half`]. Subnormal halves
/// flush to zero. Infinities and NaNs map to float-32 infinity and NaN; a NaN
/// keeps its payload as a side effect of handling infinity and NaN through the
/// same path.
pub fn dequantize_half(half: u16) -> f32 {
    let half = half as u32;

    let sign = (half & 0x8000) << 16;
    let exponent_mantissa = (half & 0x7fff) as i32;

    // Rebias from the half exponent bias (15) to the float-32 bias (127), a
    // difference of 112, and pad the mantissa with zeros into bit position 13.
    let mut result = (exponent_mantissa + (112 << 10)) << 13;

    // a half exponent of zero is a subnormal, which flushes to zero
    if exponent_mantissa < (1 << 10) {
        result = 0;
    }
    // a half exponent of all ones (31) is infinity or NaN; the rebias above
    // shifted it to 143, so applying the 112 bias a second time lifts it to the
    // float-32 all-ones exponent (255)
    if exponent_mantissa >= (31 << 10) {
        result += 112 << 23;
    }

    f32::from_bits(sign | result as u32)
}

/// Rounds a float to `bits` mantissa bits while preserving its magnitude.
///
/// This snaps a value to the grid it would occupy after a round trip through a
/// `bits`-bit mantissa, without changing its exponent, so downstream encoders
/// see fewer distinct values and compress better. Infinities and NaNs pass
/// through unchanged (so a NaN cannot round into negative zero), and subnormals
/// flush to zero.
///
/// `bits` is the number of mantissa bits to keep and must be in `0..=23`.
pub fn quantize_float(value: f32, bits: u32) -> f32 {
    debug_assert!(bits <= 23);

    let ui = value.to_bits();

    // the low `23 - bits` mantissa bits are the ones being dropped
    let span = 1u32 << (23 - bits);
    let mask = span - 1;
    let round = span >> 1;

    let exponent = ui & 0x7f80_0000;
    let rounded = ui.wrapping_add(round) & !mask;

    // round everything except inf/nan; rounding those could carry into the sign
    // and turn a NaN into negative zero
    let mut result = if exponent == 0x7f80_0000 { ui } else { rounded };

    // a zero biased exponent is zero or a subnormal, which flushes to zero
    if exponent == 0 {
        result = 0;
    }

    f32::from_bits(result)
}

/// Finds the shared power-of-two exponent for encoding a position bounding box.
///
/// Shared-exponent position encoding stores each coordinate as an integer times
/// a single `2.pow(exp)` scale. This returns the largest such `exp` (coarsest
/// scale, fewest wasted bits) for which every endpoint of the box `[min, max]`
/// still fits, given two limits: each endpoint must land on a signed 24-bit
/// grid, and the span of the box along any axis must fit in `max_bits`
/// unsigned bits.
///
/// `min` and `max` are the per-axis bounds of the box. `min_exp` is a floor on
/// the result (no coarser than the caller's global minimum). `max_bits` is the
/// per-axis span budget and must be in `2..=24`.
pub fn compute_position_exponent(min: [f32; 3], max: [f32; 3], min_exp: i32, max_bits: i32) -> i32 {
    debug_assert!(min_exp >= -126);
    debug_assert!((2..=24).contains(&max_bits));

    let mut exp = min_exp;

    // largest absolute coordinate, which decides the finest grid on which every
    // endpoint still fits in 24 signed bits
    let mut max_component = 0.0f32;
    for axis in 0..3 {
        max_component = max_component.max(min[axis].abs());
        max_component = max_component.max(max[axis].abs());
    }

    let (max_fraction, max_exp) = frexpf(max_component);

    // max_component is `2.pow(max_exp - 24)` times a 24-bit unsigned integer.
    // The grid is signed, so one bit is given up, dropping the usable range to
    // 23. When the fraction rounds up to 1.0 the exponent already absorbed that
    // carry, so the offset shrinks by one to compensate.
    let component_offset = 23 - (max_fraction >= 1.0 - f32::EPSILON / 2.0) as i32;
    exp = exp.max(max_exp - component_offset);

    // measure the box span on the candidate grid with outward rounding, so the
    // result tolerates whichever way the caller later rounds endpoints
    let scale = ldexpf(1.0, -exp);
    let mut range = 0.0f32;
    for axis in 0..3 {
        let low = (min[axis] * scale).floor();
        let high = (max[axis] * scale).ceil();
        range = range.max(high - low);
    }

    let (range_fraction, range_exp) = frexpf(range);

    // if the span needs more than `max_bits` bits, coarsen the grid by the
    // overflow amount
    if range_exp > max_bits {
        exp += range_exp - max_bits;
    }
    // one more step at the boundary where the span's fraction is so close to 1.0
    // that rounding it up would spill back over `max_bits`
    exp += (range_exp > max_bits && range_fraction >= 1.0 - 1.0 / ((1i32 << max_bits) - 1) as f32)
        as i32;

    exp
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_quantizeHalf(v: f32) -> u16;
        fn meshopt_quantizeFloat(v: f32, n: i32) -> f32;
        fn meshopt_dequantizeHalf(h: u16) -> f32;
        fn meshopt_computePositionExponent(
            minv: *const f32,
            maxv: *const f32,
            min_exp: i32,
            max_bits: i32,
        ) -> i32;
        fn meshopt_oracle_quantizeUnorm(v: f32, n: i32) -> i32;
        fn meshopt_oracle_quantizeSnorm(v: f32, n: i32) -> i32;
    }

    /// Checks `quantize_unorm` against the C reference over random values and
    /// bit widths, plus the boundary and non-finite inputs (0, 1, NaN, infinity).
    #[test]
    fn quantize_unorm_matches_oracle() {
        let _guard = crate::test_oracle::lock();
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        for _ in 0..200_000 {
            let value: f32 = rng.gen_range(-0.5..1.5);
            let bits = rng.gen_range(1u32..=16);
            let want = unsafe { meshopt_oracle_quantizeUnorm(value, bits as i32) };
            assert_eq!(
                quantize_unorm(value, bits),
                want,
                "value={value} bits={bits}"
            );
        }
        for &value in &[
            0.0,
            1.0,
            -1.0,
            0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for bits in 1u32..=16 {
                let want = unsafe { meshopt_oracle_quantizeUnorm(value, bits as i32) };
                assert_eq!(
                    quantize_unorm(value, bits),
                    want,
                    "value={value} bits={bits}"
                );
            }
        }
    }

    /// Checks `quantize_snorm` against the C reference over random values and
    /// bit widths, plus the boundary and non-finite inputs (0, +/-1, NaN,
    /// infinity).
    #[test]
    fn quantize_snorm_matches_oracle() {
        let _guard = crate::test_oracle::lock();
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        for _ in 0..200_000 {
            let value: f32 = rng.gen_range(-1.5..1.5);
            let bits = rng.gen_range(2u32..=16);
            let want = unsafe { meshopt_oracle_quantizeSnorm(value, bits as i32) };
            assert_eq!(
                quantize_snorm(value, bits),
                want,
                "value={value} bits={bits}"
            );
        }
        for &value in &[
            0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for bits in 2u32..=16 {
                let want = unsafe { meshopt_oracle_quantizeSnorm(value, bits as i32) };
                assert_eq!(
                    quantize_snorm(value, bits),
                    want,
                    "value={value} bits={bits}"
                );
            }
        }
    }

    /// Checks `quantize_half` against the C reference over random 32-bit
    /// patterns, so the full float domain including subnormals and NaN is hit.
    #[test]
    fn quantize_half_matches_oracle() {
        let _guard = crate::test_oracle::lock();
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        for _ in 0..500_000 {
            let value = f32::from_bits(rng.gen::<u32>());
            let want = unsafe { meshopt_quantizeHalf(value) };
            assert_eq!(quantize_half(value), want, "bits={:#010x}", value.to_bits());
        }
    }

    /// Checks `dequantize_half` against the C reference for every one of the
    /// 65536 half-float bit patterns, comparing result bits exactly.
    #[test]
    fn dequantize_half_matches_oracle_exhaustively() {
        let _guard = crate::test_oracle::lock();
        for raw in 0..=u16::MAX {
            let want = unsafe { meshopt_dequantizeHalf(raw) };
            assert_eq!(
                dequantize_half(raw).to_bits(),
                want.to_bits(),
                "raw={raw:#06x}"
            );
        }
    }

    /// Checks `quantize_float` against the C reference over random patterns and
    /// mantissa-bit counts, comparing result bits exactly.
    #[test]
    fn quantize_float_matches_oracle() {
        let _guard = crate::test_oracle::lock();
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        for _ in 0..500_000 {
            let value = f32::from_bits(rng.gen::<u32>());
            let bits = rng.gen_range(0u32..=23);
            let want = unsafe { meshopt_quantizeFloat(value, bits as i32) };
            assert_eq!(
                quantize_float(value, bits).to_bits(),
                want.to_bits(),
                "bits={:#010x} keep={bits}",
                value.to_bits()
            );
        }
    }

    /// Checks `compute_position_exponent` against the C reference over random
    /// bounding boxes, floor exponents, and per-axis bit budgets.
    #[test]
    fn compute_position_exponent_matches_oracle() {
        let _guard = crate::test_oracle::lock();
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for _ in 0..200_000 {
            let min = [
                rng.gen_range(-1000.0f32..1000.0),
                rng.gen_range(-1000.0f32..1000.0),
                rng.gen_range(-1000.0f32..1000.0),
            ];
            let max = [
                min[0] + rng.gen_range(0.0f32..2000.0),
                min[1] + rng.gen_range(0.0f32..2000.0),
                min[2] + rng.gen_range(0.0f32..2000.0),
            ];
            let min_exp = rng.gen_range(-100i32..0);
            let max_bits = rng.gen_range(2i32..=24);
            let want = unsafe {
                meshopt_computePositionExponent(min.as_ptr(), max.as_ptr(), min_exp, max_bits)
            };
            assert_eq!(
                compute_position_exponent(min, max, min_exp, max_bits),
                want,
                "min={min:?} max={max:?} min_exp={min_exp} max_bits={max_bits}"
            );
        }
    }
}
