//! Small helpers shared by the tool binaries.

/// Parses a leading decimal integer C-atoi style: optional sign, digits, and
/// anything after the number ignored.
pub fn atoi(s: &str) -> i64 {
    let bytes = s.as_bytes();
    let mut i = 0;
    let negative = match bytes.first() {
        Some(b'-') => {
            i += 1;
            true
        }
        Some(b'+') => {
            i += 1;
            false
        }
        _ => false,
    };
    let mut value: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value * 10 + (bytes[i] - b'0') as i64;
        i += 1;
    }
    if negative {
        -value
    } else {
        value
    }
}

/// Extracts `(count, stride)` from a `v<count>_s<stride>_` file name.
pub fn parse_shape(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix('v')?;
    let us = rest.find("_s")?;
    let count = rest[..us].parse().ok()?;
    let rest = &rest[us + 2..];
    let end = rest.find(|c: char| !c.is_ascii_digit())?;
    let stride = rest[..end].parse().ok()?;
    Some((count, stride))
}
