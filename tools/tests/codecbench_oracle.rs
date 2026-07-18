//! Differential test for the codecbench binary: everything it prints except
//! the timing figures is deterministic (mesh construction, optimization,
//! encoded sizes, meshlet packing), so those lines are compared verbatim
//! against the C reference tool; timing lines are filtered out.
#![cfg(feature = "oracle")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// Compiles the vendored C codecbench together with the library's vendored
/// meshoptimizer sources into a throwaway binary and returns its path.
fn build_oracle(dir: &Path) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let exe = dir.join("codecbench_oracle");

    let mut sources = vec![root.join("oracle/vendor/tools/codecbench.cpp")];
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

/// Runs the tool and returns only its deterministic stdout lines (timing lines
/// mention GB/s or GB/sec and vary run to run).
fn deterministic_lines(exe: &Path, args: &[&str]) -> Vec<String> {
    let out = Command::new(exe).args(args).output().expect("tool runs");
    assert!(out.status.success(), "tool exits cleanly");
    String::from_utf8(out.stdout)
        .expect("utf-8 output")
        .lines()
        .filter(|l| !l.contains("GB/s"))
        .map(str::to_string)
        .collect()
}

/// The codecbench binary's deterministic output matches the C reference in both
/// synthetic-grid and file modes.
#[test]
fn codecbench_matches_oracle() {
    let dir = std::env::temp_dir().join(format!("codecbench_diff_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let oracle = build_oracle(&dir);
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_codecbench"));

    // Synthetic-grid mode, verbose: sizes, meshlet packing, and headers.
    let rust_lines = deterministic_lines(&rust, &["-v"]);
    let want_lines = deterministic_lines(&oracle, &["-v"]);
    assert_eq!(rust_lines, want_lines, "verbose synthetic-mode output");

    // File mode: the ratio summary line is deterministic.
    let raw: Vec<u8> = (0..1000u32 * 16)
        .flat_map(|i| ((i * 7) as u16 & 0x3ff).to_le_bytes())
        .collect();
    let path = dir.join("v1000_s32_filemesh.bin");
    std::fs::write(&path, &raw).unwrap();
    let path_s = path.to_str().unwrap();

    let rust_lines = deterministic_lines(&rust, &[path_s]);
    let want_lines = deterministic_lines(&oracle, &[path_s]);
    assert_eq!(rust_lines, want_lines, "file-mode output");

    std::fs::remove_dir_all(&dir).ok();
}
