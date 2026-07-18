//! Image inspection: reading image bytes (from data URIs, embedded buffers, or
//! external files), detecting transparency and dimensions by parsing PNG/JPEG/
//! KTX2/WebP headers, and computing scaled output dimensions. This is pure byte
//! parsing with no external image library.

use crate::cgltf::{decode_uri, load_buffer_base64, Document, Image};
use crate::fileio::{extension, full_path, read_file};

const MIME_TYPES: [(&str, &str); 5] = [
    ("image/jpeg", ".jpg"),
    ("image/jpeg", ".jpeg"),
    ("image/png", ".png"),
    ("image/ktx2", ".ktx2"),
    ("image/webp", ".webp"),
];

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// The MIME type implied by a path's extension, or "" if unrecognized.
fn infer_mime_type(path: &str) -> String {
    let ext = extension(path);
    for (mime, e) in MIME_TYPES {
        if ext == e {
            return mime.to_string();
        }
    }
    String::new()
}

/// Corrects a MIME type that disagrees with the actual file signature.
fn fixup_mime_type(data: &[u8], mime_type: &str) -> String {
    if mime_type == "image/jpeg" && data.len() >= 8 && &data[0..8] == PNG_SIGNATURE {
        return "image/png".to_string();
    }
    if mime_type == "image/png" && data.len() >= 3 && &data[0..3] == b"\xff\xd8\xff" {
        return "image/jpeg".to_string();
    }
    mime_type.to_string()
}

/// Decodes a base64 `data:` URI into its MIME type and bytes.
fn parse_data_uri(uri: &str) -> Option<(String, Vec<u8>)> {
    let bytes = uri.as_bytes();
    if !uri.starts_with("data:") {
        return None;
    }

    let comma = uri.find(',')?;
    if comma < 7 || &bytes[comma - 7..comma] != b";base64" {
        return None;
    }

    let base64 = &bytes[comma + 1..];
    let base64_size = base64.len();
    let mut size = base64_size - base64_size / 4;
    if base64_size >= 2 {
        size -= usize::from(base64[base64_size - 2] == b'=');
        size -= usize::from(base64[base64_size - 1] == b'=');
    }

    let data = load_buffer_base64(size, base64)?;
    let mime_type = uri[5..comma - 7].to_string();
    Some((mime_type, data))
}

/// Reads an image's bytes and MIME type from its data URI, embedded buffer, or
/// external file.
pub fn read_image(
    doc: &Document,
    image: &Image,
    input_path: Option<&str>,
) -> Option<(Vec<u8>, String)> {
    if let Some(uri) = &image.uri {
        if let Some((mime, data)) = parse_data_uri(uri) {
            let mime = fixup_mime_type(&data, &mime);
            return Some((data, mime));
        }
    }

    if let (Some(bv), Some(mime)) = (image.buffer_view, &image.mime_type) {
        let view = &doc.buffer_views[bv];
        let buffer = &doc.buffers[view.buffer];
        if !buffer.data.is_empty() {
            let data = buffer.data[view.offset..view.offset + view.size].to_vec();
            let mime = fixup_mime_type(&data, mime);
            return Some((data, mime));
        }
    }

    if let (Some(uri), Some(input_path)) = (&image.uri, input_path) {
        if !uri.is_empty() {
            let mut path_bytes = uri.clone().into_bytes();
            let len = decode_uri(&mut path_bytes);
            let path = String::from_utf8_lossy(&path_bytes[..len]).into_owned();

            let data = read_file(&full_path(&path, input_path))?;
            let mime = image
                .mime_type
                .clone()
                .unwrap_or_else(|| infer_mime_type(&path));
            let mime = fixup_mime_type(&data, &mime);
            return Some((data, mime));
        }
    }

    None
}

/// Reads a big-endian unsigned 16-bit value at `offset`.
fn read_i16_be(data: &[u8], offset: usize) -> i32 {
    data[offset] as i32 * 256 + data[offset + 1] as i32
}

/// Reads a big-endian 32-bit value at `offset`.
fn read_i32_be(data: &[u8], offset: usize) -> i32 {
    ((data[offset] as u32) << 24
        | (data[offset + 1] as u32) << 16
        | (data[offset + 2] as u32) << 8
        | data[offset + 3] as u32) as i32
}

/// Reads a little-endian 32-bit value at `offset`.
fn read_i32_le(data: &[u8], offset: usize) -> i32 {
    (data[offset] as u32
        | (data[offset + 1] as u32) << 8
        | (data[offset + 2] as u32) << 16
        | (data[offset + 3] as u32) << 24) as i32
}

/// Parses a PNG IHDR chunk for its dimensions.
fn get_dimensions_png(data: &[u8]) -> Option<(i32, i32)> {
    if data.len() < 8 + 8 + 13 + 4 {
        return None;
    }
    if &data[0..8] != PNG_SIGNATURE || &data[12..16] != b"IHDR" {
        return None;
    }
    Some((read_i32_be(data, 16), read_i32_be(data, 20)))
}

/// Walks JPEG markers to the start-of-frame for its dimensions.
fn get_dimensions_jpeg(data: &[u8]) -> Option<(i32, i32)> {
    let mut offset = 0;
    while offset + 4 <= data.len() {
        if data[offset] != 0xff {
            return None;
        }
        let marker = data[offset + 1];

        if marker == 0xff {
            offset += 1;
            continue; // padding
        }
        if marker == 0 || marker.wrapping_sub(0xd0) <= 9 {
            offset += 2;
            continue; // no payload
        }
        if marker == 0xc0 || marker == 0xc2 {
            if offset + 10 > data.len() {
                return None;
            }
            return Some((read_i16_be(data, offset + 7), read_i16_be(data, offset + 5)));
        }
        offset += 2 + read_i16_be(data, offset + 2) as usize;
    }
    None
}

/// Detects a transparent color type or a tRNS chunk in a PNG.
fn has_transparency_png(data: &[u8]) -> bool {
    if data.len() < 8 + 8 + 13 + 4 {
        return false;
    }
    if &data[0..8] != PNG_SIGNATURE || &data[12..16] != b"IHDR" {
        return false;
    }

    let ctype = data[25] as i32;
    if ctype != 3 {
        return ctype == 4 || ctype == 6;
    }

    let mut offset = 8;
    while offset + 12 <= data.len() {
        let length = read_i32_be(data, offset);
        if length < 0 {
            return false;
        }
        if &data[offset + 4..offset + 8] == b"tRNS" {
            return true;
        }
        offset += 12 + length as usize;
    }
    false
}

/// Detects alpha channels in a KTX2 data format descriptor.
fn has_transparency_ktx2(data: &[u8]) -> bool {
    if data.len() < 12 + 17 * 4 {
        return false;
    }
    if &data[0..12] != b"\xabKTX 20\xbb\r\n\x1a\n" {
        return false;
    }

    let dfd_offset = read_i32_le(data, 48);
    let dfd_length = read_i32_le(data, 52);
    if dfd_length < 4 + 24 + 16
        || dfd_offset as u32 as usize > data.len()
        || (dfd_length as u32 as usize) > data.len() - dfd_offset as usize
    {
        return false;
    }
    let dfd_offset = dfd_offset as usize;

    const KDF_DF_MODEL_ETC1S: i32 = 163;
    const KDF_DF_MODEL_UASTC: i32 = 166;
    const KHR_DF_CHANNEL_UASTC_RGBA: i32 = 3;
    const KHR_DF_CHANNEL_ETC1S_RGB: i32 = 0;
    const KHR_DF_CHANNEL_ETC1S_AAA: i32 = 15;

    let color_model = read_i32_le(data, dfd_offset + 12) & 0xff;
    let channel_type1 = (read_i32_le(data, dfd_offset + 28) >> 24) & 0xf;
    let channel_type2 = if dfd_length >= 4 + 24 + 16 * 2 {
        (read_i32_le(data, dfd_offset + 44) >> 24) & 0xf
    } else {
        channel_type1
    };

    if color_model == KDF_DF_MODEL_ETC1S {
        channel_type1 == KHR_DF_CHANNEL_ETC1S_RGB && channel_type2 == KHR_DF_CHANNEL_ETC1S_AAA
    } else if color_model == KDF_DF_MODEL_UASTC {
        channel_type1 == KHR_DF_CHANNEL_UASTC_RGBA
    } else {
        false
    }
}

/// Detects the alpha flag in a WebP VP8L or VP8X container.
fn has_transparency_webp(data: &[u8]) -> bool {
    if data.len() < 12 + 4 + 12 {
        return false;
    }
    if &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return false;
    }

    if &data[12..16] == b"VP8L" {
        if data[20] != 0x2f {
            return false;
        }
        let header = read_i32_le(data, 21) as u32;
        (header & (1 << 28)) != 0
    } else if &data[12..16] == b"VP8X" {
        (data[20] & (1 << 4)) != 0
    } else {
        false
    }
}

/// Whether an image of the given MIME type contains transparency.
pub fn has_alpha(data: &[u8], mime_type: &str) -> bool {
    match mime_type {
        "image/png" => has_transparency_png(data),
        "image/ktx2" => has_transparency_ktx2(data),
        "image/webp" => has_transparency_webp(data),
        _ => false,
    }
}

/// The pixel dimensions of a PNG or JPEG image.
pub fn get_dimensions(data: &[u8], mime_type: &str) -> Option<(i32, i32)> {
    match mime_type {
        "image/png" => get_dimensions_png(data),
        "image/jpeg" => get_dimensions_jpeg(data),
        _ => None,
    }
}

/// Rounds up to a power of two, but for values above 128 that exceed the lower
/// power of two by less than half, rounds back down to that lower power of two.
fn round_pow2(value: i32) -> i32 {
    let mut result = 1;
    while result < value {
        result <<= 1;
    }
    if value > 128 && result * 3 / 4 > value {
        result >>= 1;
    }
    result
}

/// Rounds a dimension to a 4-pixel block boundary (or a power of two).
fn round_block(value: i32, pow2: bool) -> i32 {
    if value == 0 {
        return 4;
    }
    if pow2 && value > 4 {
        return round_pow2(value);
    }
    (value + 3) & !3
}

/// Scales image dimensions by `scale`, clamps to `limit`, and rounds to block
/// (or power-of-two) boundaries.
pub fn adjust_dimensions(
    width: i32,
    height: i32,
    scale: f32,
    limit: i32,
    pow2: bool,
) -> (i32, i32) {
    let mut w = (width as f32 * scale) as i32;
    let mut h = (height as f32 * scale) as i32;

    if limit != 0 && (w > limit || h > limit) {
        let limit_scale = limit as f32 / (if w > h { w } else { h }) as f32;
        w = (w as f32 * limit_scale) as i32;
        h = (h as f32 * limit_scale) as i32;
    }

    (round_block(w, pow2), round_block(h, pow2))
}

/// The file extension for a MIME type, or ".raw" if unknown.
pub fn mime_extension(mime_type: &str) -> &'static str {
    for (mime, ext) in MIME_TYPES {
        if mime == mime_type {
            return ext;
        }
    }
    ".raw"
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn gp_has_alpha(data: *const u8, len: i32, mime: *const u8) -> i32;
        fn gp_get_dimensions(
            data: *const u8,
            len: i32,
            mime: *const u8,
            w: *mut i32,
            h: *mut i32,
        ) -> i32;
        fn gp_adjust_dimensions(
            w: i32,
            h: i32,
            scale: f32,
            limit: i32,
            pow2: i32,
            ow: *mut i32,
            oh: *mut i32,
        );
        fn gp_mime_extension(mime: *const u8, out: *mut u8) -> i32;
        fn gp_read_image(
            json_in: *const u8,
            len: i32,
            image_index: i32,
            input_path: *const u8,
            out_data: *mut u8,
            out_data_len: *mut i32,
            out_mime: *mut u8,
        ) -> i32;
    }

    /// Standard base64 encoding (no line breaks).
    fn b64(data: &[u8]) -> String {
        const C: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            out.push(C[(b[0] >> 2) as usize] as char);
            out.push(C[((b[0] & 3) << 4 | b[1] >> 4) as usize] as char);
            out.push(if chunk.len() > 1 {
                C[((b[1] & 15) << 2 | b[2] >> 6) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                C[(b[2] & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    /// Checks that `read_image` decodes a base64 `data:` uri and applies
    /// signature-based mime fixup exactly as the oracle, including the failure case.
    #[test]
    fn read_image_data_uri_matches_oracle() {
        use crate::cgltf::parse;
        let mut rng = ChaCha8Rng::seed_from_u64(1002);
        let mimes = ["image/png", "image/jpeg", "image/ktx2", "image/webp"];

        for _ in 0..20000 {
            // Random bytes, sometimes prefixed with a signature to test fixup_mime_type.
            let mut content: Vec<u8> = (0..rng.gen_range(1..40)).map(|_| rng.gen()).collect();
            match rng.gen_range(0..3) {
                0 => {
                    content.splice(0..0, *b"\x89PNG\r\n\x1a\n");
                }
                1 => {
                    content.splice(0..0, *b"\xff\xd8\xff");
                }
                _ => {}
            }
            let mime = mimes[rng.gen_range(0..mimes.len())];
            let uri = format!("data:{mime};base64,{}", b64(&content));
            let json =
                format!("{{\"asset\":{{\"version\":\"2.0\"}},\"images\":[{{\"uri\":\"{uri}\"}}]}}");
            let bytes = json.as_bytes();
            let doc = parse(bytes).expect("parse glTF");

            let rust = read_image(&doc, &doc.images[0], None);

            let mut out_data = vec![0u8; 256];
            let mut out_len = 0i32;
            let mut out_mime = vec![0u8; 64];
            let ok = unsafe {
                gp_read_image(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    0,
                    std::ptr::null(),
                    out_data.as_mut_ptr(),
                    &mut out_len,
                    out_mime.as_mut_ptr(),
                )
            };

            match rust {
                Some((data, m)) => {
                    assert_eq!(ok, 1, "read ok\n{json}");
                    assert_eq!(data, &out_data[..out_len as usize], "image data\n{json}");
                    let omime = std::ffi::CStr::from_bytes_until_nul(&out_mime)
                        .unwrap()
                        .to_str()
                        .unwrap();
                    assert_eq!(m, omime, "mime\n{json}");
                }
                None => assert_eq!(ok, 0, "read should fail\n{json}"),
            }
        }
    }

    /// Null-terminated copy of a string for passing to C.
    fn cstr(s: &str) -> Vec<u8> {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        v
    }

    const MIMES: [&str; 5] = [
        "image/png",
        "image/jpeg",
        "image/ktx2",
        "image/webp",
        "image/other",
    ];

    /// Crafts a buffer that often carries a valid header for `format` so the
    /// parsers reach their interesting branches, with random trailing bytes.
    fn craft(rng: &mut ChaCha8Rng, format: usize) -> Vec<u8> {
        let mut d = Vec::new();
        match format {
            0 => {
                // PNG: signature + IHDR + random chunks.
                d.extend_from_slice(b"\x89PNG\r\n\x1a\n");
                d.extend_from_slice(&13u32.to_be_bytes());
                d.extend_from_slice(b"IHDR");
                d.extend_from_slice(&rng.gen_range(1..4000u32).to_be_bytes());
                d.extend_from_slice(&rng.gen_range(1..4000u32).to_be_bytes());
                d.push(8);
                d.push([0u8, 2, 3, 4, 6][rng.gen_range(0..5)]);
                d.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
                if rng.gen_bool(0.5) {
                    let tlen: u32 = rng.gen_range(0..6);
                    d.extend_from_slice(&tlen.to_be_bytes());
                    d.extend_from_slice(if rng.gen_bool(0.5) { b"tRNS" } else { b"gAMA" });
                    for _ in 0..tlen {
                        d.push(rng.gen());
                    }
                    d.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
            1 => {
                // JPEG: SOI + a few markers + SOF.
                d.extend_from_slice(b"\xff\xd8");
                for _ in 0..rng.gen_range(0..3) {
                    let len: u16 = rng.gen_range(2..10);
                    d.push(0xff);
                    d.push([0xe0, 0xdb, 0xc4][rng.gen_range(0..3)]);
                    d.extend_from_slice(&len.to_be_bytes());
                    for _ in 0..(len - 2) {
                        d.push(rng.gen());
                    }
                }
                d.push(0xff);
                d.push([0xc0u8, 0xc2][rng.gen_range(0..2)]);
                d.extend_from_slice(&17u16.to_be_bytes());
                d.push(8);
                d.extend_from_slice(&rng.gen_range(1..4000u16).to_be_bytes());
                d.extend_from_slice(&rng.gen_range(1..4000u16).to_be_bytes());
                for _ in 0..10 {
                    d.push(rng.gen());
                }
            }
            2 => {
                // KTX2: signature + a header with random DFD.
                d.extend_from_slice(b"\xabKTX 20\xbb\r\n\x1a\n");
                let mut header = vec![0u8; 17 * 4];
                let dfd_offset = 80i32;
                header[36..40].copy_from_slice(&dfd_offset.to_le_bytes()); // offset 48 in file - 12
                header[40..44].copy_from_slice(&64i32.to_le_bytes()); // dfd length
                d.extend_from_slice(&header);
                let mut dfd = vec![0u8; 80];
                dfd[12] = [163u8, 166, 99][rng.gen_range(0..3)];
                dfd[31] = rng.gen_range(0..16) << 4;
                dfd[47] = rng.gen_range(0..16) << 4;
                d.extend_from_slice(&dfd);
            }
            _ => {
                // WebP: RIFF/WEBP + VP8L or VP8X.
                d.extend_from_slice(b"RIFF\x00\x00\x00\x00WEBP");
                if rng.gen_bool(0.5) {
                    d.extend_from_slice(b"VP8L");
                    d.push(0);
                    d.push(0);
                    d.push(0);
                    d.push(0);
                    d.push(0x2f);
                    for _ in 0..8 {
                        d.push(rng.gen());
                    }
                } else {
                    d.extend_from_slice(b"VP8X");
                    d.extend_from_slice(&4u32.to_le_bytes());
                    d.push(rng.gen());
                    for _ in 0..12 {
                        d.push(rng.gen());
                    }
                }
            }
        }
        // Occasionally truncate or extend.
        if rng.gen_bool(0.2) && !d.is_empty() {
            d.truncate(rng.gen_range(0..d.len()));
        }
        d
    }

    /// Checks `has_alpha` and `get_dimensions` against the oracle over crafted and
    /// random png, jpeg, ktx2, and webp buffers, including malformed and
    /// unknown-mime inputs.
    #[test]
    fn has_alpha_and_dimensions_match_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(1000);
        for _ in 0..200_000 {
            let data = if rng.gen_bool(0.7) {
                let format = rng.gen_range(0..4);
                craft(&mut rng, format)
            } else {
                let len = rng.gen_range(0..40);
                (0..len).map(|_| rng.gen()).collect()
            };
            let mime = MIMES[rng.gen_range(0..MIMES.len())];
            let cm = cstr(mime);

            let rust_alpha = has_alpha(&data, mime);
            let oracle_alpha =
                unsafe { gp_has_alpha(data.as_ptr(), data.len() as i32, cm.as_ptr()) };
            assert_eq!(rust_alpha as i32, oracle_alpha, "has_alpha {mime} {data:?}");

            let rust_dim = get_dimensions(&data, mime);
            let mut ow = 0i32;
            let mut oh = 0i32;
            let ok = unsafe {
                gp_get_dimensions(
                    data.as_ptr(),
                    data.len() as i32,
                    cm.as_ptr(),
                    &mut ow,
                    &mut oh,
                )
            };
            match rust_dim {
                Some((w, h)) => {
                    assert_eq!(ok, 1, "dimensions ok mismatch {mime}");
                    assert_eq!((w, h), (ow, oh), "dimensions {mime} {data:?}");
                }
                None => assert_eq!(ok, 0, "dimensions should fail {mime} {data:?}"),
            }
        }
    }

    /// Checks `adjust_dimensions`'s scaled, clamped, and block-rounded output against
    /// the oracle over random sizes, scales, limits, and power-of-two flags.
    #[test]
    fn adjust_dimensions_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(1001);
        for _ in 0..200_000 {
            let w: i32 = rng.gen_range(0..8000);
            let h: i32 = rng.gen_range(0..8000);
            let scale = [0.25f32, 0.5, 1.0, 2.0, rng.gen_range(0.1..3.0)][rng.gen_range(0..5)];
            let limit = [0i32, 256, 1024, 2048][rng.gen_range(0..4)];
            let pow2 = rng.gen_bool(0.5);

            let (rw, rh) = adjust_dimensions(w, h, scale, limit, pow2);
            let mut ow = 0i32;
            let mut oh = 0i32;
            unsafe { gp_adjust_dimensions(w, h, scale, limit, pow2 as i32, &mut ow, &mut oh) };
            assert_eq!(
                (rw, rh),
                (ow, oh),
                "adjust {w}x{h} scale={scale} limit={limit} pow2={pow2}"
            );
        }
    }

    /// Checks `mime_extension`'s mapping (and its `.raw` fallback for unknown types)
    /// against the oracle.
    #[test]
    fn mime_extension_matches_oracle() {
        for mime in [
            "image/jpeg",
            "image/png",
            "image/ktx2",
            "image/webp",
            "image/gif",
            "",
        ] {
            let rust = mime_extension(mime);
            let cm = cstr(mime);
            let mut out = vec![0u8; 16];
            let n = unsafe { gp_mime_extension(cm.as_ptr(), out.as_mut_ptr()) };
            assert_eq!(
                rust,
                std::str::from_utf8(&out[..n as usize]).unwrap(),
                "mime ext {mime}"
            );
        }
    }
}
