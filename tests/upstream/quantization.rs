//! Quantization tests: float truncation, half conversion in both directions
//! (including denormals, infinities, and NaN), and the shared position
//! exponent used by the DGF-style anchor encoding.

use optimesh::quantization::{
    compute_position_exponent, dequantize_half, quantize_float, quantize_half,
};

/// quantize_float truncates the mantissa to the requested bit count, and
/// passes infinities and NaN through unchanged.
#[test]
fn quantize_float_matches() {
    assert_eq!(quantize_float(1.2345, 23), 1.2345);

    assert_eq!(quantize_float(1.2345, 16), 1.2344971);
    assert_eq!(quantize_float(1.2345, 8), 1.234_375);
    assert_eq!(quantize_float(1.2345, 4), 1.25);
    assert_eq!(quantize_float(1.2345, 1), 1.0);

    assert_eq!(quantize_float(1.0, 0), 1.0);

    assert_eq!(quantize_float(f32::INFINITY, 0), f32::INFINITY);
    assert_eq!(quantize_float(f32::NEG_INFINITY, 0), f32::NEG_INFINITY);

    assert!(quantize_float(f32::NAN, 8).is_nan());
}

/// quantize_half converts f32 to IEEE half-float bits across normals,
/// overflow, small and very small values, underflow to zero, exponent
/// saturation, infinities, and NaN.
#[test]
fn quantize_half_matches() {
    // Normal.
    assert_eq!(quantize_half(1.2345), 0x3cf0);

    // Overflow.
    assert_eq!(quantize_half(65535.0), 0x7c00);
    assert_eq!(quantize_half(-65535.0), 0xfc00);

    // Large.
    assert_eq!(quantize_half(65000.0), 0x7bef);
    assert_eq!(quantize_half(-65000.0), 0xfbef);

    // Small.
    assert_eq!(quantize_half(0.125), 0x3000);
    assert_eq!(quantize_half(-0.125), 0xb000);

    // Very small.
    assert_eq!(quantize_half(1e-4), 0x068e);
    assert_eq!(quantize_half(-1e-4), 0x868e);

    // Underflow.
    assert_eq!(quantize_half(1e-5), 0x0000);
    assert_eq!(quantize_half(-1e-5), 0x8000);

    // Exponent underflow and overflow.
    assert_eq!(quantize_half(1e-20), 0x0000);
    assert_eq!(quantize_half(-1e-20), 0x8000);
    assert_eq!(quantize_half(1e20), 0x7c00);
    assert_eq!(quantize_half(-1e20), 0xfc00);

    // Infinity.
    assert_eq!(quantize_half(f32::INFINITY), 0x7c00);
    assert_eq!(quantize_half(f32::NEG_INFINITY), 0xfc00);

    // NaN maps to a canonical half NaN of either sign.
    let nanh = quantize_half(f32::NAN);
    assert!(nanh == 0x7e00 || nanh == 0xfe00);
}

/// dequantize_half converts half-float bits back to f32, flushing subnormals
/// to signed zero and mapping the special exponents to infinity and NaN.
#[test]
fn dequantize_half_matches() {
    // Normal.
    assert_eq!(dequantize_half(0x3cf0), 1.234375);

    // Large.
    assert_eq!(dequantize_half(0x7bef), 64992.0);
    assert_eq!(dequantize_half(0xfbef), -64992.0);

    // Small.
    assert_eq!(dequantize_half(0x3000), 0.125);
    assert_eq!(dequantize_half(0xb000), -0.125);

    // Very small.
    assert_eq!(dequantize_half(0x068e), 1.00016594e-4);
    assert_eq!(dequantize_half(0x868e), -1.00016594e-4);

    // Denormals flush to (signed) zero.
    assert_eq!(dequantize_half(0x00ff), 0.0);
    assert_eq!(dequantize_half(0x80ff), 0.0);
    assert_eq!(1.0 / dequantize_half(0x80ff), f32::NEG_INFINITY);

    // Infinity.
    assert_eq!(dequantize_half(0x7c00), f32::INFINITY);
    assert_eq!(dequantize_half(0xfc00), f32::NEG_INFINITY);

    // NaN.
    assert!(dequantize_half(0x7e00).is_nan());
}

/// Checks the exponent contract: at the returned scale, both extents fit a
/// 24-bit signed anchor and their span fits `max_bits`, under either
/// round-to-nearest tie-break.
fn validate_position_exponent(
    minv: [f32; 3],
    maxv: [f32; 3],
    min_exponent: i32,
    max_bits: i32,
) -> i32 {
    let exponent = compute_position_exponent(minv, maxv, min_exponent, max_bits);

    let anchor_min = -(1 << 23);
    let anchor_max = (1 << 23) - 1;
    let range_max = (1u32 << max_bits) - 1;

    let scale = 2.0f32.powi(-exponent);

    for k in 0..3 {
        let lo = minv[k] * scale;
        let hi = maxv[k] * scale;

        let lo_neg = (lo - 0.5).ceil() as i32;
        let lo_pos = (lo + 0.5).floor() as i32;
        assert!(anchor_min <= lo_neg && lo_neg <= lo_pos && lo_pos <= anchor_max);

        let hi_neg = (hi - 0.5).ceil() as i32;
        let hi_pos = (hi + 0.5).floor() as i32;
        assert!(anchor_min <= hi_neg && hi_neg <= hi_pos && hi_pos <= anchor_max);

        assert!((hi_pos - lo_neg) as u32 <= range_max);
    }

    exponent
}

/// Exercises compute_position_exponent across symmetric and asymmetric ranges,
/// single points, anchor and range saturation, and rounding ties, checking
/// each result against the anchor and range contract.
#[test]
fn compute_position_exponent_matches() {
    let minv = [-1.0, 2.0, 10.0];
    let maxv = [1.0, 2.5, 20.0];
    assert_eq!(validate_position_exponent(minv, maxv, -16, 16), -12);
    assert_eq!(validate_position_exponent(minv, maxv, -10, 16), -10);

    // Irrational-valued inputs at full precision, which trips the
    // approx-constant and excessive-precision lints.
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    let minirr = [-3.14159265, -2.7182818, -1.41321356];
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    let maxirr = [3.14159265, 2.7182818, 1.41321356];
    assert_eq!(validate_position_exponent(minirr, maxirr, -16, 16), -13);

    let point = [1000000.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(point, point, -16, 16), -3);

    let negpoint = [-1000000.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(negpoint, negpoint, -16, 16), -3);

    let asym_min = [0.0, -1000.0, 0.0];
    let asym_max = [1e-3, 1000.0, 1.0];
    assert_eq!(validate_position_exponent(asym_min, asym_max, -16, 16), -5);

    let zero = [0.0; 3];
    assert_eq!(validate_position_exponent(zero, zero, -16, 16), -16);

    let range_min = [0.0; 3];
    let range_max = [65535.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, range_max, 0, 16), 0);

    let range_over = [65536.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, range_over, 0, 16), 1);

    let range_dgf_min = [0.4, 0.0, 0.0];
    #[allow(clippy::excessive_precision)]
    let range_dgf_max = [65535.5625, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(range_dgf_min, range_dgf_max, 0, 16),
        1
    );

    let range_half_min = [-1.0, 0.0, 0.0];
    let range_half_max = [131069.0, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(range_half_min, range_half_max, 0, 16),
        2
    );

    let anchor_max = [8388607.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(anchor_max, anchor_max, 0, 16), 0);

    let anchor_over = [8388608.0, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(anchor_over, anchor_over, 0, 16),
        1
    );

    // Symmetric range: 0 would also be acceptable.
    let anchor_min = [-8388608.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(anchor_min, anchor_min, 0, 16), 1);

    let posunit = [1.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(posunit, posunit, -23, 16), -22);

    // Symmetric range: -23 would also be acceptable.
    let negunit = [-1.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(negunit, negunit, -23, 16), -22);

    let ties = [0.5, -0.5, 2.5];
    assert_eq!(validate_position_exponent(ties, ties, 0, 16), 0);

    let tie_min = [-0.5, 0.0, 0.0];
    let tie_max = [0.5, 0.0, 0.0];
    assert_eq!(validate_position_exponent(tie_min, tie_max, 0, 16), 0);

    let bits21_max = [2097151.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, bits21_max, 0, 21), 0);

    let anchor_half = [8388607.5, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(anchor_half, anchor_half, 0, 16),
        1
    );
}
