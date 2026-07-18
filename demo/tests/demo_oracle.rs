//! Whole-process differential test for the demo testbed: builds the C
//! reference demo from the vendored sources and asserts that both programs
//! print the same statistics for the same meshes, masking only timing
//! figures (msec, GB/s, tri/sec, ns/meshlet), which vary run to run.
//!
//! Runs only with the oracle feature so a plain `cargo test` stays pure Rust.
#![cfg(feature = "oracle")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// Compiles the vendored C demo (testbed + nanite + embedded tests + the
/// fast_obj implementation) against the library crate's vendored sources.
fn build_oracle(dir: &Path) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let exe = dir.join("demo_oracle");

    let mut sources = vec![
        root.join("oracle/vendor/demo/main.cpp"),
        root.join("oracle/vendor/demo/nanite.cpp"),
        root.join("oracle/vendor/demo/tests.cpp"),
        root.join("oracle/vendor/tools/objloader.cpp"),
    ];
    for entry in std::fs::read_dir(root.parent().expect("project root").join("oracle/vendor"))
        .expect("library vendor dir")
    {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            sources.push(path);
        }
    }

    let compiler = std::env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    // NO_SIMD and -ffp-contract=off keep the C demo's floating-point results
    // matching the scalar Rust, so the printed statistics agree number for number.
    let status = Command::new(compiler)
        .args(["-O2", "-DMESHOPTIMIZER_NO_SIMD", "-ffp-contract=off", "-o"])
        .arg(&exe)
        .args(&sources)
        .status()
        .expect("C++ compiler runs");
    assert!(status.success(), "oracle demo compiles");
    exe
}

/// Runs a demo build and returns (stdout, stderr) text.
fn run(exe: &Path, args: &[&str], envs: &[(&str, &str)]) -> (String, String) {
    let mut command = Command::new(exe);
    command.args(args).env_remove("DUMP").env_remove("CLRT");
    for (key, value) in envs {
        command.env(key, value);
    }
    let out = command.output().expect("demo runs");
    assert!(out.status.success(), "demo exits cleanly ({args:?})");
    (
        String::from_utf8(out.stdout).expect("utf-8 stdout"),
        String::from_utf8(out.stderr).expect("utf-8 stderr"),
    )
}

/// Replaces every decimal number preceding a timing unit with `*`; everything
/// else the demo prints is deterministic.
fn mask_timings(line: &str) -> String {
    const UNITS: [&str; 4] = [" msec", " GB/s", "B tri/sec", " ns/meshlet"];

    let mut masked = line.to_string();
    for unit in UNITS {
        let mut from = 0;
        while let Some(found) = masked[from..].find(unit) {
            let end = from + found;
            let start = masked[..end]
                .rfind(|c: char| !c.is_ascii_digit() && c != '.')
                .map_or(0, |i| i + 1);
            if start < end {
                masked.replace_range(start..end, "*");
                from = start + 1 + unit.len();
            } else {
                from = end + unit.len();
            }
        }
    }
    masked
}

/// Asserts two outputs match line by line after timing masking, reporting the
/// first differing line rather than the full dumps.
fn assert_same(rust: &str, want: &str, what: &str) {
    let rust_lines: Vec<&str> = rust.lines().collect();
    let want_lines: Vec<&str> = want.lines().collect();

    for (i, (r, w)) in rust_lines.iter().zip(&want_lines).enumerate() {
        assert_eq!(
            mask_timings(r),
            mask_timings(w),
            "{what}: line {} differs",
            i + 1
        );
    }
    assert_eq!(rust_lines.len(), want_lines.len(), "{what}: line count");
}

/// Runs the Rust demo and the C oracle across the testbed, dev subset, and the
/// nanite variants (including the OBJ dumps), asserting identical output once
/// timing figures are masked.
#[test]
fn demo_matches_oracle() {
    let dir = std::env::temp_dir().join(format!("demo_diff_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let oracle = build_oracle(&dir);
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_demo"));

    let obj = Path::new(env!("CARGO_MANIFEST_DIR")).join("pirate.obj");
    let obj = obj.to_str().expect("asset path is unicode");

    // The full testbed: every section's statistics. The reference also runs
    // its embedded unit tests here; they print nothing on success.
    let (rust_out, _) = run(&rust, &[obj], &[]);
    let (want_out, _) = run(&oracle, &[obj], &[]);
    assert_same(&rust_out, &want_out, "testbed");

    // The development subset (currently the DXR meshlet codec).
    let (rust_out, _) = run(&rust, &["-d", obj], &[]);
    let (want_out, _) = run(&oracle, &["-d", obj], &[]);
    assert_same(&rust_out, &want_out, "dev subset");

    // The cluster LOD demo; its statistics have no timing figures at all.
    let (rust_out, _) = run(&rust, &["-n", obj], &[]);
    let (want_out, _) = run(&oracle, &["-n", obj], &[]);
    assert_same(&rust_out, &want_out, "nanite");

    // Nanite with a level DAG cut dumped as OBJ: stderr carries the dump and
    // is deterministic, so it is compared too.
    let (rust_out, rust_err) = run(&rust, &["-n", obj], &[("DUMP", "1")]);
    let (want_out, want_err) = run(&oracle, &["-n", obj], &[("DUMP", "1")]);
    assert_same(&rust_out, &want_out, "nanite level cut");
    assert_same(&rust_err, &want_err, "nanite level cut dump");

    // Nanite in the ray-tracing configuration with a viewpoint-driven cut:
    // covers the RT config, the SAH analysis, and the error-based cut path.
    let (rust_out, rust_err) = run(&rust, &["-n", obj], &[("DUMP", "-1"), ("CLRT", "0.5")]);
    let (want_out, want_err) = run(&oracle, &["-n", obj], &[("DUMP", "-1"), ("CLRT", "0.5")]);
    assert_same(&rust_out, &want_out, "nanite rt cut");
    assert_same(&rust_err, &want_err, "nanite rt cut dump");

    std::fs::remove_dir_all(&dir).ok();
}
