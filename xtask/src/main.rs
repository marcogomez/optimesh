//! Development tasks for the meshoptimizer port. Run from anywhere inside the
//! project as `cargo xtask <command>` (wired up as a cargo alias).
//!
//! Commands:
//!   check            run every quality gate across all crates
//!   scan             run the source-hygiene scan only
//!   tidy             delete macOS AppleDouble (._*) and .DS_Store droppings
//!   vendor <path>    refresh oracle/vendor trees from an upstream checkout
//!   vendor --clone <ref>   same, cloning the upstream repo at <ref> first
//!   vendor-verify    check the vendored C++ still matches the recorded hashes
//!   coverage         check every public C function has a coverage-ledger row
//!   js               rebuild the wasm modules and run the JS test suites
//!   fuzz [secs]      run every differential fuzz target, secs each (default 60)

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Runs the subcommand named by the first argument, mapping success to a zero
/// exit code and any failure (or an unknown command) to a nonzero one.
fn main() -> ExitCode {
    let root = project_root();
    let args: Vec<String> = std::env::args().skip(1).collect();

    let ok = match args.first().map(String::as_str) {
        Some("check") => check(&root),
        Some("scan") => scan(&root),
        Some("tidy") => tidy(&root),
        Some("vendor") => vendor(&root, &args[1..]),
        Some("vendor-verify") => verify_vendor(&root),
        Some("coverage") => coverage(&root),
        Some("js") => js(&root),
        Some("fuzz") => fuzz(&root, &args[1..]),
        _ => {
            eprintln!("usage: cargo xtask <check|scan|tidy|coverage|vendor|vendor-verify|js|fuzz>");
            false
        }
    };

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// The project root: the parent of this crate's manifest directory.
fn project_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits inside the project")
        .to_path_buf()
}

/// Runs a command with an optional `RUSTFLAGS` override.
///
/// Setting the variable replaces whatever the target directory's
/// `.cargo/config.toml` specifies rather than adding to it, so callers pass the
/// complete flag string.
fn run_env(dir: &Path, program: &str, args: &[&str], rustflags: Option<&str>) -> bool {
    println!(
        "+ ({}){} {} {}",
        dir.file_name().and_then(|n| n.to_str()).unwrap_or("."),
        rustflags.map(|_| " [simd]").unwrap_or(""),
        program,
        args.join(" ")
    );
    let mut command = Command::new(program);
    command.args(args).current_dir(dir);
    if let Some(flags) = rustflags {
        command.env("RUSTFLAGS", flags);
    }
    match command.status() {
        Ok(status) if status.success() => true,
        Ok(status) => {
            eprintln!(
                "FAILED (exit {:?}): {} {}",
                status.code(),
                program,
                args.join(" ")
            );
            false
        }
        Err(err) => {
            eprintln!("FAILED ({err}): {program} {}", args.join(" "));
            false
        }
    }
}

/// Runs one external command in `dir`, echoing it first; true on success.
fn run(dir: &Path, program: &str, args: &[&str]) -> bool {
    println!(
        "+ ({}) {} {}",
        dir.file_name().and_then(|n| n.to_str()).unwrap_or("."),
        program,
        args.join(" ")
    );
    match Command::new(program).args(args).current_dir(dir).status() {
        Ok(status) if status.success() => true,
        Ok(status) => {
            eprintln!(
                "FAILED (exit {:?}): {} {}",
                status.code(),
                program,
                args.join(" ")
            );
            false
        }
        Err(err) => {
            eprintln!("FAILED to launch {program}: {err}");
            false
        }
    }
}

/// Every quality gate, in dependency order, across every crate. Continues past
/// failures so one run reports everything, and summarizes at the end.
fn check(root: &Path) -> bool {
    let gltfpack = root.join("gltfpack");
    let tools = root.join("tools");
    let demo = root.join("demo");
    let fuzz = root.join("fuzz");
    let xtask = root.join("xtask");
    let jswasm = root.join("js/wasm");
    let mut results: Vec<(&str, bool)> = vec![
        ("tidy (no junk files)", tidy_check(root)),
        ("hygiene scan", scan(root)),
        ("vendor integrity", verify_vendor(root)),
        ("coverage ledger", coverage(root)),
    ];

    // Formatting is enforced across every crate, not just the ones that carry a
    // clippy gate.
    for (name, dir) in [
        ("optimesh", root),
        ("gltfpack", &gltfpack),
        ("tools", &tools),
        ("demo", &demo),
        ("fuzz", &fuzz),
        ("xtask", &xtask),
        ("js/wasm", &jswasm),
    ] {
        results.push((
            leak(format!("{name}: rustfmt")),
            run(dir, "cargo", &["fmt", "--check"]),
        ));
    }

    for (name, dir) in [
        ("optimesh", root),
        ("gltfpack", &gltfpack),
        ("tools", &tools),
        ("demo", &demo),
    ] {
        results.push((
            leak(format!("{name}: clippy (pure)")),
            run(
                dir,
                "cargo",
                &["clippy", "--all-targets", "--", "-D", "warnings"],
            ),
        ));
        results.push((
            leak(format!("{name}: clippy (oracle)")),
            run(
                dir,
                "cargo",
                &[
                    "clippy",
                    "--all-targets",
                    "--features",
                    "oracle",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
        ));
        results.push((
            leak(format!("{name}: oracle tests")),
            run(dir, "cargo", &["test", "--features", "oracle"]),
        ));
        results.push((
            leak(format!("{name}: rustdoc")),
            run(dir, "cargo", &["doc", "--no-deps"]),
        ));
    }
    // The optimesh pure tests are oracle-independent: they must pass with no
    // features and no C++ toolchain involved.
    results.push(("optimesh: pure tests", run(root, "cargo", &["test"])));
    // The vectorized paths need their own rows: nothing above compiles them, so
    // without these a broken kernel passes the whole gate. They are checked
    // against the C++ built with its own SIMD paths on, since upstream's vector
    // and scalar filters disagree by design (rsqrt against exact arithmetic).
    results.push((
        "optimesh: clippy (simd)",
        run(
            root,
            "cargo",
            &[
                "clippy",
                "--all-targets",
                "--features",
                "simd",
                "--",
                "-D",
                "warnings",
            ],
        ),
    ));
    results.push((
        "optimesh: simd oracle tests",
        run(
            root,
            "cargo",
            &["test", "--release", "--features", "simd,oracle-simd"],
        ),
    ));
    // The shipped crates must stay wasm-clean; the tools are native CLIs.
    for (name, dir) in [("optimesh", root), ("gltfpack", &gltfpack)] {
        results.push((
            leak(format!("{name}: wasm build")),
            run(
                dir,
                "cargo",
                &["build", "--target", "wasm32-unknown-unknown"],
            ),
        ));
    }
    // The GPU tester and the meshlet GPU decode test are feature-gated behind
    // wgpu; the gate keeps them (and the test harness) compiling with clippy.
    // Actually running them needs a GPU, so that stays a manual step.
    results.push((
        "tools: tester clippy",
        run(
            &tools,
            "cargo",
            &[
                "clippy",
                "--all-targets",
                "--features",
                "tester",
                "--",
                "-D",
                "warnings",
            ],
        ),
    ));
    // Fuzz targets run under cargo-fuzz on nightly; the gate keeps them
    // compiling on stable.
    results.push(("fuzz: check", run(&fuzz, "cargo", &["check"])));
    results.push((
        "xtask: clippy",
        run(
            &xtask,
            "cargo",
            &["clippy", "--all-targets", "--", "-D", "warnings"],
        ),
    ));
    results.push((
        "js/wasm: clippy",
        run(
            &jswasm,
            "cargo",
            &[
                "clippy",
                "--all-features",
                "--target",
                "wasm32-unknown-unknown",
                "--",
                "-D",
                "warnings",
            ],
        ),
    ));
    results.push(("js: wasm rebuild + upstream tests", js(root)));

    println!("\n=== gate summary ===");
    let mut ok = true;
    for (name, passed) in &results {
        println!("{} {}", if *passed { "PASS" } else { "FAIL" }, name);
        ok &= *passed;
    }
    ok
}

/// Leaks a String into a &'static str so gate names can be built with format!.
fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// One place a wasm build gets embedded: the JS file, the stem naming its slot
/// in that file, and whether the slot takes the vectorized build.
type EmbedSlot = (&'static str, &'static str, bool);

/// Rebuilds the per-module wasm binaries from js/wasm, embeds them into the
/// JavaScript modules with the vendored wasmpack, and runs the upstream test
/// suites under node.
fn js(root: &Path) -> bool {
    let wasm_dir = root.join("js/wasm");
    let js_dir = root.join("js");
    let wasm_out = wasm_dir.join("target/wasm32-unknown-unknown/release/meshopt_wasm.wasm");
    let wasmpack = root.join("tools/py/wasmpack.py");

    // module feature name -> the files and embed stems it lands in, and whether
    // that stem takes the vectorized build. The decoder ships two: its loader
    // picks the `simd` one when the runtime supports it, so filling that slot
    // with the scalar build would hand every capable browser the slow path.
    let modules: [(&str, &[EmbedSlot]); 5] = [
        (
            "decoder",
            &[
                ("meshopt_decoder.mjs", "base", false),
                ("meshopt_decoder.mjs", "simd", true),
                ("meshopt_decoder.cjs", "base", false),
                ("meshopt_decoder.cjs", "simd", true),
            ],
        ),
        ("encoder", &[("meshopt_encoder.js", "wasm", false)]),
        ("simplifier", &[("meshopt_simplifier.js", "wasm", false)]),
        ("clusterizer", &[("meshopt_clusterizer.js", "wasm", false)]),
        ("tangents", &[("meshopt_tangents.js", "wasm", false)]),
    ];

    for (feature, all_targets) in modules {
        for simd in [false, true] {
            let targets: Vec<&EmbedSlot> = all_targets.iter().filter(|t| t.2 == simd).collect();
            if targets.is_empty() {
                continue;
            }

            let features = if simd {
                format!("{feature},simd")
            } else {
                feature.to_string()
            };
            let args = [
                "build",
                "--quiet",
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                "--no-default-features",
                "--features",
                &features,
            ];

            // setting RUSTFLAGS replaces the crate's .cargo/config.toml value, so
            // the exported-constructor link arg has to be repeated here
            let flags = if simd {
                Some("-C link-arg=--export=__wasm_call_ctors -C target-feature=+simd128")
            } else {
                None
            };

            if !run_env(&wasm_dir, "cargo", &args, flags) {
                return false;
            }

            for (file, stem, _) in targets {
                let wasm = match std::fs::File::open(&wasm_out) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("cannot open {}: {err}", wasm_out.display());
                        return false;
                    }
                };
                println!("+ wasmpack patch {file} {stem}");
                let status = Command::new("python3")
                    .arg(&wasmpack)
                    .args(["patch", file, stem])
                    .current_dir(&js_dir)
                    .stdin(wasm)
                    .status();
                if !status.map(|s| s.success()).unwrap_or(false) {
                    eprintln!("FAILED: wasmpack patch {file} {stem}");
                    return false;
                }
            }
        }
    }

    let mut ok = true;
    for suite in [
        "meshopt_encoder.test.js",
        "meshopt_decoder.test.js",
        "meshopt_simplifier.test.js",
        "meshopt_clusterizer.test.js",
        "meshopt_tangents.test.js",
    ] {
        ok &= run(&js_dir, "node", &[suite]);
    }
    ok
}

/// Runs every differential fuzz target, time-bounded, on the nightly
/// toolchain. The corpus under fuzz/corpus/ is not committed to version
/// control, so this is also how a fresh clone regenerates it; coverage
/// accumulates across runs. Fails rather than skips when nightly or cargo-fuzz
/// is missing, like every other gate.
fn fuzz(root: &Path, args: &[String]) -> bool {
    let secs = match args.first() {
        None => 60u64,
        Some(s) => match s.parse() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("usage: cargo xtask fuzz [secs]  (secs must be an integer)");
                return false;
            }
        },
    };

    // One probe covers both requirements: `cargo +nightly fuzz` only succeeds
    // when the nightly toolchain and the cargo-fuzz subcommand are installed.
    let probe = Command::new("cargo")
        .args(["+nightly", "fuzz", "--version"])
        .output();
    if !probe.map(|o| o.status.success()).unwrap_or(false) {
        eprintln!(
            "cargo xtask fuzz needs the nightly toolchain and cargo-fuzz:\n\
             \x20 rustup toolchain install nightly\n\
             \x20 cargo install cargo-fuzz"
        );
        return false;
    }

    let fuzz_dir = root.join("fuzz");
    let time_arg = format!("-max_total_time={secs}");
    let mut ok = true;
    for target in ["codec", "cluster", "simplify"] {
        ok &= run(
            &fuzz_dir,
            "cargo",
            &["+nightly", "fuzz", "run", target, "--", &time_arg],
        );
    }
    ok
}

/// Source-hygiene scan over every crate's Rust sources: bytes and phrasing the
/// porting rules forbid. Module top docs (//!) may reference upstream once, so
/// only /// doc lines are checked for provenance wording.
fn scan(root: &Path) -> bool {
    let mut findings: Vec<String> = Vec::new();

    // (directory, whether the porting rules' provenance wording ban applies;
    // xtask is tooling about the upstream, so the wording check would misfire)
    let dirs = [
        (root.join("src"), true),
        (root.join("gltfpack/src"), true),
        (root.join("tools/src"), true),
        (root.join("demo/src"), true),
        (root.join("fuzz/fuzz_targets"), true),
        (root.join("js/wasm/src"), true),
        (root.join("xtask/src"), false),
    ];
    for (dir, port_rules) in dirs {
        for file in rust_files(&dir) {
            let text = match std::fs::read_to_string(&file) {
                Ok(text) => text,
                Err(err) => {
                    findings.push(format!("{}: unreadable: {err}", file.display()));
                    continue;
                }
            };
            let name = file
                .strip_prefix(root)
                .unwrap_or(&file)
                .display()
                .to_string();

            for (lineno, line) in text.lines().enumerate() {
                let at = format!("{name}:{}", lineno + 1);
                let comment = line.trim_start();

                // Non-ASCII is forbidden in comments and docs; string literals
                // carrying test data are the only tolerated location.
                if !line.is_ascii() && (comment.starts_with("//") || !line.contains('"')) {
                    findings.push(format!("{at}: non-ASCII outside a string literal"));
                }
                if line.contains('\u{2014}') || line.contains('\u{2013}') {
                    findings.push(format!("{at}: em/en dash"));
                }
                if comment.starts_with("//")
                    && (comment.contains("====") || comment.contains("----"))
                {
                    findings.push(format!("{at}: decorative banner comment"));
                }
                if comment.starts_with("#![allow(clippy::") {
                    findings.push(format!("{at}: blanket clippy allow"));
                }
                if port_rules
                    && comment.starts_with("///")
                    && [
                        "port of ",
                        "Port of ",
                        "matching upstream",
                        "mirrors upstream",
                        "Mirrors upstream",
                        "the upstream",
                    ]
                    .iter()
                    .any(|p| comment.contains(p))
                {
                    findings.push(format!("{at}: provenance wording in item docs"));
                }
            }
        }
    }

    if findings.is_empty() {
        println!("hygiene scan: clean");
        true
    } else {
        for finding in &findings {
            eprintln!("hygiene: {finding}");
        }
        eprintln!("hygiene scan: {} finding(s)", findings.len());
        false
    }
}

/// All .rs files under `dir`, recursively.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return files,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(rust_files(&path));
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            files.push(path);
        }
    }
    files.sort();
    files
}

/// Finds macOS droppings (AppleDouble ._* and .DS_Store) outside target/.
fn junk_files(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, junk: &mut Vec<PathBuf>) {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == "target" {
                continue;
            }
            if name.starts_with("._") || name == ".DS_Store" {
                junk.push(path);
            } else if path.is_dir() {
                walk(&path, junk);
            }
        }
    }
    let mut junk = Vec::new();
    walk(root, &mut junk);
    junk.sort();
    junk
}

/// Deletes macOS droppings; the oracle build globs vendor directories, so a
/// stray AppleDouble .cpp there breaks compilation.
fn tidy(root: &Path) -> bool {
    let junk = junk_files(root);
    if junk.is_empty() {
        println!("tidy: nothing to remove");
        return true;
    }
    let mut ok = true;
    for path in junk {
        match std::fs::remove_file(&path) {
            Ok(()) => println!("removed {}", path.display()),
            Err(err) => {
                eprintln!("cannot remove {}: {err}", path.display());
                ok = false;
            }
        }
    }
    ok
}

/// Check-only variant of tidy for the gate: reports junk without deleting it.
fn tidy_check(root: &Path) -> bool {
    let junk = junk_files(root);
    for path in &junk {
        eprintln!(
            "junk file present: {} (run `cargo xtask tidy`)",
            path.display()
        );
    }
    junk.is_empty()
}

/// The vendored-source directories `vendor` overwrites, relative to the project
/// root. Every file under these (except `README.md`, which is local docs) is a
/// verbatim copy of the pinned upstream and is covered by the integrity
/// manifest.
const VENDOR_DIRS: &[&str] = &[
    "oracle/vendor",
    "gltfpack/oracle/vendor/src",
    "gltfpack/oracle/vendor/gltf",
    "gltfpack/oracle/vendor/extern",
    "tools/oracle/vendor/src",
    "tools/oracle/vendor/tools",
    "tools/oracle/vendor/extern",
    "tools/py",
    "demo/oracle/vendor/demo",
    "demo/oracle/vendor/src",
    "demo/oracle/vendor/tools",
    "demo/oracle/vendor/extern",
];

/// Vendored assets kept at the demo root (their relative js/ imports must
/// resolve), refreshed verbatim by `vendor` alongside the vendor trees.
const VENDOR_ASSETS: &[&str] = &[
    "demo/index.html",
    "demo/simplify.html",
    "demo/pirate.obj",
    "demo/pirate.glb",
];

/// The committed integrity manifest: one `<sha256>  <path>` line per vendored
/// file, sorted by path. Regenerated by `vendor`, checked by `vendor-verify`
/// and `check`.
const VENDOR_MANIFEST: &str = "oracle/vendor-manifest.sha256";

/// Lowercase hex of a byte slice.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// SHA-256 of a file's bytes as lowercase hex.
fn hash_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(hex(&Sha256::digest(&bytes)))
}

/// Builds the integrity manifest from the vendored files on disk: every file
/// under [`VENDOR_DIRS`] (except `README.md`) plus the [`VENDOR_ASSETS`],
/// hashed and emitted as sorted `<sha256>  <path>` lines.
fn compute_vendor_manifest(root: &Path) -> Result<String, String> {
    let mut entries: Vec<(String, String)> = Vec::new();
    for dir in VENDOR_DIRS {
        let abs = root.join(dir);
        let read =
            std::fs::read_dir(&abs).map_err(|e| format!("cannot read {}: {e}", abs.display()))?;
        for entry in read {
            let entry = entry.map_err(|e| format!("bad dir entry in {dir}: {e}"))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if entry.file_name() == std::ffi::OsStr::new("README.md") {
                continue;
            }
            let rel = format!("{dir}/{}", entry.file_name().to_string_lossy());
            entries.push((rel, hash_file(&path)?));
        }
    }
    for asset in VENDOR_ASSETS {
        entries.push((asset.to_string(), hash_file(&root.join(asset))?));
    }
    entries.sort();
    let mut out = String::new();
    for (rel, hash) in entries {
        out.push_str(&format!("{hash}  {rel}\n"));
    }
    Ok(out)
}

/// Writes the integrity manifest to [`VENDOR_MANIFEST`]. Called by `vendor`
/// after a refresh.
fn write_vendor_manifest(root: &Path) -> bool {
    match compute_vendor_manifest(root) {
        Ok(manifest) => {
            let path = root.join(VENDOR_MANIFEST);
            if let Err(err) = std::fs::write(&path, manifest) {
                eprintln!("cannot write {}: {err}", path.display());
                return false;
            }
            println!("vendor: recorded {VENDOR_MANIFEST}");
            true
        }
        Err(err) => {
            eprintln!("vendor integrity: {err}");
            false
        }
    }
}

/// Verifies the vendored C++ still byte-matches the committed manifest, so a
/// stray local edit to the "upstream" sources (which would silently make the
/// oracle no longer upstream) is caught. On a first run with no manifest yet,
/// it records one and passes.
fn verify_vendor(root: &Path) -> bool {
    let current = match compute_vendor_manifest(root) {
        Ok(manifest) => manifest,
        Err(err) => {
            eprintln!("vendor integrity: {err}");
            return false;
        }
    };
    let path = root.join(VENDOR_MANIFEST);
    match std::fs::read_to_string(&path) {
        Ok(committed) if committed == current => {
            println!("vendor integrity: vendored sources match {VENDOR_MANIFEST}");
            true
        }
        Ok(committed) => {
            eprintln!("vendor integrity: vendored sources do NOT match {VENDOR_MANIFEST}");
            report_manifest_diff(&committed, &current);
            eprintln!(
                "if this is an intentional re-vendor, run `cargo xtask vendor ...` to refresh it"
            );
            false
        }
        Err(_) => {
            if let Err(err) = std::fs::write(&path, &current) {
                eprintln!("cannot write {}: {err}", path.display());
                return false;
            }
            println!("vendor integrity: recorded initial {VENDOR_MANIFEST}");
            true
        }
    }
}

/// Prints the added/removed/changed vendored files between the committed
/// manifest and the current on-disk state.
fn report_manifest_diff(committed: &str, current: &str) {
    let parse = |text: &str| -> std::collections::BTreeMap<String, String> {
        text.lines()
            .filter_map(|line| line.split_once("  "))
            .map(|(hash, path)| (path.to_string(), hash.to_string()))
            .collect()
    };
    let old = parse(committed);
    let new = parse(current);
    for (path, hash) in &new {
        match old.get(path) {
            None => eprintln!("  added:   {path}"),
            Some(prev) if prev != hash => eprintln!("  changed: {path}"),
            Some(_) => {}
        }
    }
    for path in old.keys() {
        if !new.contains_key(path) {
            eprintln!("  removed: {path}");
        }
    }
}

/// The committed differential-coverage ledger.
const COVERAGE_LEDGER: &str = "oracle/coverage.tsv";
/// The vendored header whose public C API the ledger must account for.
const COVERAGE_HEADER: &str = "oracle/vendor/meshoptimizer.h";

/// One parsed ledger row: its kind and its detail (the wrapper target, or the
/// skip/todo reason).
struct Ledger {
    kind: String,
    detail: String,
}

/// Every public `meshopt_*` function in the header: a `meshopt_<ident>` token
/// immediately followed by `(`.
fn header_functions(text: &str) -> std::collections::BTreeSet<String> {
    let b = text.as_bytes();
    let needle = b"meshopt_";
    let mut out = std::collections::BTreeSet::new();
    let mut i = 0;
    while i + needle.len() <= b.len() {
        if &b[i..i + needle.len()] == needle {
            let mut end = i + needle.len();
            while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') {
                end += 1;
            }
            if end < b.len() && b[end] == b'(' {
                out.insert(String::from_utf8_lossy(&b[i..end]).into_owned());
            }
            i = end.max(i + 1);
        } else {
            i += 1;
        }
    }
    out
}

/// The `meshopt_*` symbols the differential tests declare, with the
/// `meshopt_oracle_*` shims normalized to the function they stand in for.
fn covered_symbols(root: &Path) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let needle = b"fn meshopt_";
    for dir in ["src", "tests"] {
        for file in rust_files(&root.join(dir)) {
            let Ok(text) = std::fs::read_to_string(&file) else {
                continue;
            };
            let b = text.as_bytes();
            let mut i = 0;
            while i + needle.len() <= b.len() {
                if &b[i..i + needle.len()] == needle {
                    let sym_start = i + 3; // skip "fn "
                    let mut end = sym_start;
                    while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') {
                        end += 1;
                    }
                    let sym = String::from_utf8_lossy(&b[sym_start..end]).into_owned();
                    out.insert(sym.replacen("meshopt_oracle_", "meshopt_", 1));
                    i = end.max(i + 1);
                } else {
                    i += 1;
                }
            }
        }
    }
    out
}

/// Parses the coverage ledger into `function -> (kind, detail)`, skipping the
/// comment header and blank lines.
fn parse_ledger(text: &str) -> std::collections::BTreeMap<String, Ledger> {
    let mut out = std::collections::BTreeMap::new();
    for line in text.lines() {
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut cols = line.splitn(3, '\t');
        let (Some(name), Some(kind)) = (cols.next(), cols.next()) else {
            continue;
        };
        let detail = cols.next().unwrap_or("").trim().to_string();
        out.insert(
            name.to_string(),
            Ledger {
                kind: kind.to_string(),
                detail,
            },
        );
    }
    out
}

/// Enforces the coverage ledger: every public C function is accounted for, no
/// row is stale, every `covered`/`wrapper` claim is actually wired to a
/// differential test, and nothing is marked away while a test exists.
fn coverage(root: &Path) -> bool {
    let header = match std::fs::read_to_string(root.join(COVERAGE_HEADER)) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("coverage: cannot read {COVERAGE_HEADER}: {err}");
            return false;
        }
    };
    let ledger_text = match std::fs::read_to_string(root.join(COVERAGE_LEDGER)) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("coverage: cannot read {COVERAGE_LEDGER}: {err}");
            return false;
        }
    };

    let public = header_functions(&header);
    let covered = covered_symbols(root);
    let ledger = parse_ledger(&ledger_text);

    let mut problems: Vec<String> = Vec::new();

    for f in &public {
        if !ledger.contains_key(f) {
            problems.push(format!(
                "{f}: public in the header but missing from the ledger"
            ));
        }
    }
    for (f, entry) in &ledger {
        if !public.contains(f) {
            problems.push(format!(
                "{f}: in the ledger but not a public header function"
            ));
            continue;
        }
        let has_test = covered.contains(f);
        match entry.kind.as_str() {
            "covered" => {
                if !has_test {
                    problems.push(format!(
                        "{f}: marked covered but no differential test references it"
                    ));
                }
            }
            "wrapper" => {
                if entry.detail.is_empty() {
                    problems.push(format!(
                        "{f}: wrapper row must name the function it forwards to"
                    ));
                } else if !covered.contains(&entry.detail) {
                    problems.push(format!(
                        "{f}: wrapper of {}, which has no differential test",
                        entry.detail
                    ));
                }
            }
            "skip" | "todo" => {
                if entry.detail.is_empty() {
                    problems.push(format!("{f}: {} row must give a reason", entry.kind));
                }
                if has_test {
                    problems.push(format!(
                        "{f}: marked {} but a differential test exists; mark it covered",
                        entry.kind
                    ));
                }
            }
            other => problems.push(format!("{f}: unknown ledger kind `{other}`")),
        }
    }

    if !problems.is_empty() {
        eprintln!("coverage: the ledger does not match the code:");
        for p in &problems {
            eprintln!("  {p}");
        }
        return false;
    }

    let count = |kind: &str| ledger.values().filter(|e| e.kind == kind).count();
    let todo = count("todo");
    println!(
        "coverage: {} public functions ({} covered, {} wrapper, {} skip, {} todo)",
        public.len(),
        count("covered"),
        count("wrapper"),
        count("skip"),
        todo
    );
    if todo > 0 {
        println!("coverage: {todo} function(s) still need a differential test (see `todo` rows)");
    }
    true
}

/// Refreshes every oracle vendor tree from an upstream meshoptimizer checkout.
///
/// Every file already present under a vendor directory is re-copied from its
/// upstream location; new upstream files are never added silently, so what the
/// oracle covers stays an explicit decision. With `--clone <ref>` the upstream
/// repo is cloned to a temp directory first (this never runs git against the
/// project itself, which is deliberately not a repository).
fn vendor(root: &Path, args: &[String]) -> bool {
    let checkout;
    let _clone_dir;
    match args {
        [path] if path != "--clone" => checkout = PathBuf::from(path),
        [flag, git_ref] if flag == "--clone" => {
            let dir = std::env::temp_dir().join("meshoptimizer-upstream-clone");
            let _ = std::fs::remove_dir_all(&dir);
            let url = "https://github.com/zeux/meshoptimizer";
            if !run(
                root,
                "git",
                &[
                    "clone",
                    "--quiet",
                    url,
                    dir.to_str().expect("temp path is unicode"),
                ],
            ) {
                return false;
            }
            if !run(&dir, "git", &["checkout", "--quiet", git_ref]) {
                return false;
            }
            checkout = dir.clone();
            _clone_dir = dir;
        }
        _ => {
            eprintln!("usage: cargo xtask vendor <path-to-upstream-checkout>");
            eprintln!("       cargo xtask vendor --clone <git-ref>");
            return false;
        }
    }

    // (vendor dir relative to root, upstream dir relative to the checkout)
    let mappings = [
        ("oracle/vendor", "src"),
        ("gltfpack/oracle/vendor/src", "src"),
        ("gltfpack/oracle/vendor/gltf", "gltf"),
        ("gltfpack/oracle/vendor/extern", "extern"),
        ("tools/oracle/vendor/src", "src"),
        ("tools/oracle/vendor/tools", "tools"),
        ("tools/oracle/vendor/extern", "extern"),
        ("tools/py", "tools"),
        ("demo/oracle/vendor/demo", "demo"),
        ("demo/oracle/vendor/src", "src"),
        ("demo/oracle/vendor/tools", "tools"),
        ("demo/oracle/vendor/extern", "extern"),
    ];

    let mut copied = 0usize;
    for (vendor_rel, upstream_rel) in mappings {
        let vendor_dir = root.join(vendor_rel);
        let upstream_dir = checkout.join(upstream_rel);
        let entries = match std::fs::read_dir(&vendor_dir) {
            Ok(entries) => entries,
            Err(err) => {
                eprintln!("cannot read {}: {err}", vendor_dir.display());
                return false;
            }
        };
        for entry in entries.flatten() {
            if !entry.path().is_file() {
                continue;
            }
            let name = entry.file_name();
            // Local documentation lives alongside some vendored trees.
            if name == "README.md" {
                continue;
            }
            let source = upstream_dir.join(&name);
            if !source.is_file() {
                eprintln!("upstream is missing {}", source.display());
                return false;
            }
            if let Err(err) = std::fs::copy(&source, entry.path()) {
                eprintln!("cannot copy {}: {err}", source.display());
                return false;
            }
            copied += 1;
        }
    }

    // The browser demos and mesh assets are shipped at demo/ root (so their
    // relative js/ imports resolve), not under a vendor dir, but they are
    // vendored verbatim and refreshed here too.
    for asset in ["index.html", "simplify.html", "pirate.obj", "pirate.glb"] {
        let source = checkout.join("demo").join(asset);
        if !source.is_file() {
            eprintln!("upstream is missing {}", source.display());
            return false;
        }
        if let Err(err) = std::fs::copy(&source, root.join("demo").join(asset)) {
            eprintln!("cannot copy {}: {err}", source.display());
            return false;
        }
        copied += 1;
    }

    println!(
        "vendor: refreshed {copied} files from {}",
        checkout.display()
    );

    // Record the checkout's commit in the provenance files when available.
    let commit = Command::new("git")
        .args(["-C", &checkout.to_string_lossy(), "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string());
    match commit {
        Some(commit) => {
            for provenance in [
                "oracle/PROVENANCE.txt",
                "gltfpack/oracle/PROVENANCE.txt",
                "tools/oracle/PROVENANCE.txt",
                "demo/oracle/PROVENANCE.txt",
            ] {
                let path = root.join(provenance);
                let Ok(text) = std::fs::read_to_string(&path) else {
                    eprintln!("cannot read {}", path.display());
                    return false;
                };
                let updated: String = text
                    .lines()
                    .map(|line| {
                        if line.starts_with("Pinned commit:") {
                            format!("Pinned commit: {commit}")
                        } else {
                            line.to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
                    + "\n";
                if std::fs::write(&path, updated).is_err() {
                    eprintln!("cannot update {}", path.display());
                    return false;
                }
            }
            println!("vendor: provenance pinned to {commit}");
        }
        None => {
            println!("vendor: checkout has no readable git commit; update PROVENANCE.txt by hand")
        }
    }

    if !write_vendor_manifest(root) {
        return false;
    }

    println!("vendor: now run `cargo xtask check` and re-verify every differential test");
    true
}
