//! Serialization primitives for emitting glTF JSON.
//!
//! Floats are formatted the way C `printf("%.9g", ...)` does (nine significant
//! digits, scientific or fixed form chosen by the exponent, trailing zeros
//! stripped) after non-finite values are clamped to +/-`FLT_MAX`. This fixes the
//! exact bytes emitted for every number, so the output is deterministic.

use std::fmt::Write as _;

/// Appends a separating comma, unless the buffer is empty or already ends with a
/// structural opener (`[` or `{`).
pub fn comma(s: &mut String) {
    match s.as_bytes().last() {
        None | Some(b'[') | Some(b'{') => {}
        Some(_) => s.push(','),
    }
}

/// Appends a decimal unsigned integer.
pub fn number(s: &mut String, v: usize) {
    let _ = write!(s, "{v}");
}

/// Appends a float using the `%.9g` formatting described at the module level.
pub fn float(s: &mut String, v: f32) {
    format_g9(v, s);
}

/// Appends a JSON array of floats, e.g. `[1,2.5,3]`.
pub fn floats(s: &mut String, data: &[f32]) {
    s.push('[');
    for (i, &v) in data.iter().enumerate() {
        if i != 0 {
            s.push(',');
        }
        float(s, v);
    }
    s.push(']');
}

/// Appends preformatted JSON, dropping insignificant whitespace that lies
/// outside of quoted strings.
pub fn embed(s: &mut String, data: &str) {
    #[derive(Clone, Copy)]
    enum State {
        Outside,
        Quoted,
        Escape,
    }

    // only whole ASCII whitespace bytes are ever dropped, and those never occur
    // inside a multi-byte UTF-8 sequence, so the kept bytes stay valid UTF-8
    let mut kept: Vec<u8> = Vec::with_capacity(data.len());
    let mut state = State::Outside;

    for &ch in data.as_bytes() {
        // matches C isspace in the default locale
        let is_space = matches!(ch, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');

        if !matches!(state, State::Outside) || !is_space {
            kept.push(ch);
        }

        state = match state {
            State::Outside => {
                if ch == b'"' {
                    State::Quoted
                } else {
                    State::Outside
                }
            }
            State::Quoted => {
                if ch == b'"' {
                    State::Outside
                } else if ch == b'\\' {
                    State::Escape
                } else {
                    State::Quoted
                }
            }
            State::Escape => State::Quoted,
        };
    }

    s.push_str(std::str::from_utf8(&kept).expect("dropping ASCII whitespace preserves UTF-8"));
}

/// Formats `v` like C `printf("%.9g")` and appends it to `s`.
///
/// Non-finite values (and magnitudes at or above `FLT_MAX`) are clamped to
/// +/-`FLT_MAX` first. The value is then widened to double, so nine significant
/// digits of that exact double are emitted.
fn format_g9(v: f32, s: &mut String) {
    let sanitized = if v.abs() < f32::MAX {
        v
    } else if v < 0.0 {
        -f32::MAX
    } else {
        f32::MAX
    };

    let negative = sanitized.is_sign_negative();
    if negative {
        s.push('-');
    }

    // nine significant digits of the magnitude, correctly rounded, in the form
    // "d.dddddddde<exp>" with no sign on the leading digit
    let scientific = format!("{:.8e}", (sanitized as f64).abs());
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("scientific form has an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");

    let mut digits = String::with_capacity(9);
    for ch in mantissa.chars() {
        if ch != '.' {
            digits.push(ch);
        }
    }

    // C uses scientific form when the exponent is below -4 or reaches the
    // precision (9); otherwise fixed form
    if !(-4..9).contains(&exponent) {
        let fraction = digits[1..].trim_end_matches('0');
        s.push_str(&digits[..1]);
        if !fraction.is_empty() {
            s.push('.');
            s.push_str(fraction);
        }
        s.push('e');
        s.push(if exponent < 0 { '-' } else { '+' });
        let magnitude = exponent.unsigned_abs();
        if magnitude < 10 {
            s.push('0');
        }
        let _ = write!(s, "{magnitude}");
    } else if exponent >= 0 {
        let integer_len = (exponent + 1) as usize;
        s.push_str(&digits[..integer_len]);
        let fraction = digits[integer_len..].trim_end_matches('0');
        if !fraction.is_empty() {
            s.push('.');
            s.push_str(fraction);
        }
    } else {
        let leading_zeros = (-exponent - 1) as usize;
        let mut fraction = "0".repeat(leading_zeros);
        fraction.push_str(&digits);
        let fraction = fraction.trim_end_matches('0');
        s.push('0');
        if !fraction.is_empty() {
            s.push('.');
            s.push_str(fraction);
        }
    }
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_oracle_append_float(v: f32, out: *mut u8) -> usize;
        fn gp_oracle_append_json(data: *const u8, out: *mut u8) -> usize;
    }

    /// Formats `v` through the C oracle's `%.9g` float printer.
    fn oracle_float(v: f32) -> String {
        let mut buf = [0u8; 64];
        let n = unsafe { gp_oracle_append_float(v, buf.as_mut_ptr()) };
        String::from_utf8(buf[..n].to_vec()).unwrap()
    }

    /// Runs `data` through the oracle's whitespace-stripping JSON embedder.
    fn oracle_json(data: &str) -> String {
        let mut input = data.as_bytes().to_vec();
        input.push(0);
        let mut out = vec![0u8; data.len()];
        let n = unsafe { gp_oracle_append_json(input.as_ptr(), out.as_mut_ptr()) };
        String::from_utf8(out[..n].to_vec()).unwrap()
    }

    /// Asserts the Rust and oracle float formatting agree byte for byte on `v`.
    fn check_float(v: f32) {
        let mut mine = String::new();
        float(&mut mine, v);
        assert_eq!(
            mine,
            oracle_float(v),
            "float {v:?} (bits {:#x})",
            v.to_bits()
        );
    }

    /// Covers zero, powers of ten, subnormals, and the non-finite values.
    #[test]
    fn float_matches_oracle_special_cases() {
        for &v in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            100.0,
            1000000.0,
            123456789.0,
            1234567890.0,
            0.1,
            0.0001,
            0.00001,
            1e-5,
            1e20,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.4e-45,
            3.4028235e38,
        ] {
            check_float(v);
        }
    }

    /// Fuzzes float formatting across the whole f32 range via random bit patterns.
    #[test]
    fn float_matches_oracle_random() {
        let mut rng = ChaCha8Rng::seed_from_u64(200);
        for _ in 0..2_000_000 {
            // span the full float range by drawing random bit patterns
            let bits: u32 = rng.gen();
            check_float(f32::from_bits(bits));
        }
    }

    /// Checks the whitespace stripping on fixed samples and random quote/escape soup.
    #[test]
    fn embed_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(201);
        let samples = [
            "{ \"a\" : 1 , \"b\" : [ 1 , 2 ] }",
            "  {\n\t\"name\" : \"hello world\" ,\n\t\"x\" : 3.5\n}  ",
            "\"a \\\" b\"",
            "[ \"  spaces inside  \" , 1 ]",
            "{\"unicode\":\"\u{00e9}\u{4e2d}\u{6587} text\"}",
            "",
            "   ",
            "\"tab\\tinside\"",
        ];
        for s in samples {
            let mut mine = String::new();
            embed(&mut mine, s);
            assert_eq!(mine, oracle_json(s), "embed {s:?}");
        }

        // fuzz with random JSON-ish byte soup of ASCII printable + whitespace
        for _ in 0..20_000 {
            let len = rng.gen_range(0..40);
            let mut s = String::new();
            for _ in 0..len {
                let pick = rng.gen_range(0..6);
                s.push(match pick {
                    0 => ' ',
                    1 => '\t',
                    2 => '\n',
                    3 => '"',
                    4 => '\\',
                    _ => (b'a' + rng.gen_range(0..26)) as char,
                });
            }
            let mut mine = String::new();
            embed(&mut mine, &s);
            assert_eq!(mine, oracle_json(&s), "embed fuzz {s:?}");
        }
    }
}
