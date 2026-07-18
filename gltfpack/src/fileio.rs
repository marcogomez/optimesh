//! Path string helpers and basic file I/O.

/// Joins `path` onto the directory of `base_path`.
///
/// The directory is everything in `base_path` up to and including its final
/// path separator; if it has none, `path` is returned as is.
pub fn full_path(path: &str, base_path: &str) -> String {
    let dir_end = base_path.rfind(['/', '\\']).map_or(0, |slash| slash + 1);
    let mut result = base_path[..dir_end].to_string();
    result.push_str(path);
    result
}

/// Returns the file stem of `path`: the final component with any directory and
/// trailing extension removed.
pub fn file_name(path: &str) -> String {
    let after_slash = path.rfind(['/', '\\']).map_or(0, |slash| slash + 1);
    let name = &path[after_slash..];
    let stem_end = name.rfind('.').unwrap_or(name.len());
    name[..stem_end].to_string()
}

/// Returns the lowercased extension of `path` including its leading dot, or an
/// empty string when there is none.
///
/// A dot that lies in a directory component (before the final separator) does
/// not count as an extension.
pub fn extension(path: &str) -> String {
    let slash = path.rfind(['/', '\\']);
    let mut dot = path.rfind('.');
    if let (Some(slash), Some(d)) = (slash, dot) {
        if d < slash {
            dot = None;
        }
    }

    let mut result = match dot {
        Some(d) => path[d..].to_string(),
        None => String::new(),
    };
    // fold only ASCII letters, so extension comparisons are case-insensitive
    // without disturbing any multibyte bytes
    result.make_ascii_lowercase();
    result
}

/// A prefix for temporary intermediate files (e.g. textures). Outside wasi it
/// embeds the process id, so concurrent runs get distinct paths.
pub fn temp_prefix() -> String {
    if cfg!(target_os = "wasi") {
        "gltfpack-temp".to_string()
    } else if cfg!(windows) {
        let dir = std::env::var("TEMP").unwrap_or_else(|_| ".".to_string());
        format!("{dir}\\gltfpack-temp{}", std::process::id())
    } else {
        format!("/tmp/gltfpack-temp{}", std::process::id())
    }
}

/// Reads a file as raw bytes, returning `None` if it cannot be opened or is
/// empty (an empty file counts as a read failure).
pub fn read_file(path: &str) -> Option<Vec<u8>> {
    let data = std::fs::read(path).ok()?;
    if data.is_empty() {
        None
    } else {
        Some(data)
    }
}

/// Writes raw bytes to a file, reporting whether it succeeded.
pub fn write_file(path: &str, data: &[u8]) -> bool {
    std::fs::write(path, data).is_ok()
}

/// Removes a file, ignoring any error (such as it not existing).
pub fn remove_file(path: &str) {
    let _ = std::fs::remove_file(path);
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::ffi::CString;

    extern "C" {
        fn gp_oracle_full_path(path: *const u8, base: *const u8, out: *mut u8) -> usize;
        fn gp_oracle_file_name(path: *const u8, out: *mut u8) -> usize;
        fn gp_oracle_extension(path: *const u8, out: *mut u8) -> usize;
    }

    /// Runs a one-argument oracle string function over `path` and returns its output.
    fn oracle1(f: unsafe extern "C" fn(*const u8, *mut u8) -> usize, path: &str) -> String {
        let c = CString::new(path).unwrap();
        let mut out = vec![0u8; path.len() + 16];
        let n = unsafe { f(c.as_ptr() as *const u8, out.as_mut_ptr()) };
        String::from_utf8(out[..n].to_vec()).unwrap()
    }

    /// Runs the `full_path` oracle over `path` and `base`.
    fn oracle_full_path(path: &str, base: &str) -> String {
        let cp = CString::new(path).unwrap();
        let cb = CString::new(base).unwrap();
        let mut out = vec![0u8; path.len() + base.len() + 16];
        let n = unsafe {
            gp_oracle_full_path(
                cp.as_ptr() as *const u8,
                cb.as_ptr() as *const u8,
                out.as_mut_ptr(),
            )
        };
        String::from_utf8(out[..n].to_vec()).unwrap()
    }

    /// A short random path mixing both separators, dots, and a few letters.
    fn random_path(rng: &mut ChaCha8Rng) -> String {
        let len = rng.gen_range(0..18);
        let mut s = String::new();
        for _ in 0..len {
            s.push(match rng.gen_range(0..8) {
                0 => '/',
                1 => '\\',
                2 => '.',
                3 => 'A',
                4 => 'Z',
                5 => 'a',
                _ => (b'a' + rng.gen_range(0..6)) as char,
            });
        }
        s
    }

    /// Checks `file_name`, `extension`, and `full_path` against the oracle over
    /// fixed edge cases and random paths.
    #[test]
    fn path_helpers_match_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(210);
        let fixed = [
            "scene.gltf",
            "/a/b/c.glb",
            "a/b/c",
            "..\\dir\\name.PNG",
            "noext",
            ".hidden",
            "dir.with.dots/file",
            "dir.x/file.JPG",
            "/",
            "",
            "a.",
            "x/y.z/",
        ];
        for &p in &fixed {
            assert_eq!(
                file_name(p),
                oracle1(gp_oracle_file_name, p),
                "file_name {p:?}"
            );
            assert_eq!(
                extension(p),
                oracle1(gp_oracle_extension, p),
                "extension {p:?}"
            );
        }
        for &p in &fixed {
            for &b in &fixed {
                assert_eq!(
                    full_path(p, b),
                    oracle_full_path(p, b),
                    "full_path {p:?} {b:?}"
                );
            }
        }

        for _ in 0..50_000 {
            let p = random_path(&mut rng);
            let b = random_path(&mut rng);
            assert_eq!(
                file_name(&p),
                oracle1(gp_oracle_file_name, &p),
                "file_name {p:?}"
            );
            assert_eq!(
                extension(&p),
                oracle1(gp_oracle_extension, &p),
                "extension {p:?}"
            );
            assert_eq!(
                full_path(&p, &b),
                oracle_full_path(&p, &b),
                "full_path {p:?} {b:?}"
            );
        }
    }
}
