//! Whole-process differential test for the codectest binary: builds the C
//! reference tool from the vendored sources and asserts that both programs
//! produce identical stdout and exit codes over the same inputs.
//!
//! Runs only with the oracle feature so a plain `cargo test` stays pure Rust.
#![cfg(feature = "oracle")]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Compiles the vendored C codectest together with the library crate's vendored
/// meshoptimizer sources into a throwaway binary and returns its path.
fn build_oracle(dir: &Path) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let exe = dir.join("codectest_oracle");

    let mut sources = vec![root.join("oracle/vendor/tools/codectest.cpp")];
    for entry in std::fs::read_dir(root.parent().expect("project root").join("oracle/vendor"))
        .expect("library vendor dir")
    {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            sources.push(path);
        }
    }

    let compiler = std::env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let status = Command::new(compiler)
        .args(["-O2", "-DMESHOPTIMIZER_NO_SIMD", "-ffp-contract=off", "-o"])
        .arg(&exe)
        .args(&sources)
        .status()
        .expect("C++ compiler runs");
    assert!(status.success(), "oracle tool compiles");
    exe
}

/// Runs a program, returning (stdout bytes, exit code). stdin is fed `input`.
fn run(exe: &Path, args: &[&str], input: &[u8], dir: &Path) -> (Vec<u8>, i32) {
    let mut child = Command::new(exe)
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("tool starts");
    use std::io::Write;
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(input)
        .expect("stdin accepts input");
    let out = child.wait_with_output().expect("tool finishes");
    (out.stdout, out.status.code().expect("tool exits normally"))
}

/// A synthetic vertex buffer with codec-friendly structure: quantized
/// positions, small varying integers, and some constant channels.
fn vertex_data(seed: u32, count: usize, stride: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut data = vec![0u8; count * stride];
    for v in 0..count {
        for k in (0..stride).step_by(4) {
            let word = match (k / 4) % 4 {
                0 => (v as u32).wrapping_mul(12) & 0xffff,
                1 => next() & 0xff,
                2 => 0x3f80_0000,
                _ => next(),
            };
            data[v * stride + k..v * stride + k + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    data
}

/// The codectest binary matches the C reference in stdout and exit code across
/// encode/decode pipes, malformed input, usage errors, and the batch modes.
#[test]
fn codectest_matches_oracle() {
    let dir = std::env::temp_dir().join(format!("codectest_diff_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let oracle = build_oracle(&dir);
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_codectest"));

    // Pipe modes: encode raw data, then decode it back.
    for (count, stride) in [(128usize, 16usize), (1000, 32), (77, 4), (2048, 24)] {
        let raw = vertex_data((count * stride) as u32, count, stride);
        let stride_s = stride.to_string();
        let count_s = count.to_string();

        let (rust_enc, rust_rc) = run(&rust, &[&stride_s], &raw, &dir);
        let (want_enc, want_rc) = run(&oracle, &[&stride_s], &raw, &dir);
        assert_eq!(rust_rc, want_rc, "encode exit v{count}_s{stride}");
        assert_eq!(rust_enc, want_enc, "encoded stream v{count}_s{stride}");

        let (rust_dec, rust_rc) = run(&rust, &[&stride_s, &count_s], &rust_enc, &dir);
        let (want_dec, want_rc) = run(&oracle, &[&stride_s, &count_s], &want_enc, &dir);
        assert_eq!(rust_rc, want_rc, "decode exit v{count}_s{stride}");
        assert_eq!(rust_dec, want_dec, "decoded stream v{count}_s{stride}");
        assert_eq!(rust_dec, raw, "roundtrip v{count}_s{stride}");
    }

    // Bad input: decode garbage must fail with the same exit code.
    let (_, rust_rc) = run(&rust, &["16", "10"], b"not a codec stream at all", &dir);
    let (_, want_rc) = run(&oracle, &["16", "10"], b"not a codec stream at all", &dir);
    assert_eq!(rust_rc, want_rc, "garbage decode exit code");

    // Usage errors.
    let (rust_out, rust_rc) = run(&rust, &[], b"", &dir);
    let (want_out, want_rc) = run(&oracle, &[], b"", &dir);
    assert_eq!((rust_out, rust_rc), (want_out, want_rc), "usage exit");

    // Batch mode over a corpus: encoded files, raw files, several shapes.
    let mut files: Vec<String> = Vec::new();
    for (i, (count, stride)) in [(500usize, 16usize), (256, 8), (1024, 48), (333, 4)]
        .iter()
        .enumerate()
    {
        let raw = vertex_data(7 + i as u32, *count, *stride);
        let (encoded, _) = run(&oracle, &[&stride.to_string()], &raw, &dir);

        let raw_path = dir.join(format!("v{count}_s{stride}_rawmesh{i}_R{stride}.bin"));
        std::fs::write(&raw_path, &raw).unwrap();
        files.push(raw_path.to_str().unwrap().to_string());

        let enc_path = dir.join(format!(
            "v{count}_s{stride}_encmesh{i}longnamepastlimit.bin"
        ));
        std::fs::write(&enc_path, &encoded).unwrap();
        files.push(enc_path.to_str().unwrap().to_string());
    }
    let file_refs: Vec<&str> = files.iter().map(String::as_str).collect();

    for mode_args in [vec!["-test"], vec!["-test", "-0"], vec!["-test", "-9"]] {
        let mut args = mode_args.clone();
        args.extend(&file_refs);
        let (rust_out, rust_rc) = run(&rust, &args, b"", &dir);
        let (want_out, want_rc) = run(&oracle, &args, b"", &dir);
        assert_eq!(rust_rc, want_rc, "batch exit {mode_args:?}");
        assert_eq!(
            String::from_utf8_lossy(&rust_out),
            String::from_utf8_lossy(&want_out),
            "batch output {mode_args:?}"
        );
    }

    // testz measures external compressors; only run where both exist.
    let have = |tool: &str| {
        Command::new("sh")
            .arg("-c")
            .arg(format!("command -v {tool}"))
            .stdout(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    if have("lz4") && have("zstd") {
        let mut args = vec!["-testz"];
        args.extend(&file_refs);
        let (rust_out, rust_rc) = run(&rust, &args, b"", &dir);
        let (want_out, want_rc) = run(&oracle, &args, b"", &dir);
        assert_eq!(rust_rc, want_rc, "testz exit");
        assert_eq!(
            String::from_utf8_lossy(&rust_out),
            String::from_utf8_lossy(&want_out),
            "testz output"
        );
    } else {
        eprintln!("note: lz4/zstd not both installed; -testz comparison skipped");
    }

    std::fs::remove_dir_all(&dir).ok();
}
