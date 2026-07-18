//! Measures how well the vertex codec compresses, on its own and combined
//! with general-purpose compressors.
//!
//! Three modes, selected by the arguments:
//! - `codectest <stride>` reads raw vertex data from stdin and writes the
//!   encoded stream to stdout.
//! - `codectest <stride> <count>` reads an encoded stream from stdin and
//!   writes the decoded vertex data to stdout.
//! - `codectest -test [-<level>] <files...>` (or `-testz` to also measure
//!   lz4/zstd) prints per-file and aggregate compression ratios. File names
//!   carry their shape as `v<count>_s<stride>_<name>`; files that do not
//!   decode as codec streams are treated as raw vertex data.

use meshopt_tools::util::{atoi, parse_shape};
use optimesh::vertexcodec::{
    decode_vertex_buffer, encode_vertex_buffer, encode_vertex_buffer_bound,
    encode_vertex_buffer_level, DecodeError,
};
use std::io::{Read, Write};
use std::process::ExitCode;

/// Numeric status code printed to report a decode failure.
fn error_code(error: DecodeError) -> i32 {
    match error {
        DecodeError::Header => -1,
        DecodeError::BufferSize => -2,
        DecodeError::ExtraData => -3,
    }
}

/// Writes `data` to a scratch file, runs `command` over it (a shell command
/// with `{in}`/`{out}` placeholders), and returns the output file's size, or 0
/// if anything fails.
fn measure(command: &str, data: &[u8]) -> usize {
    // The scratch paths are fixed, so concurrent runs of this tool would race
    // on them.
    let (input, output) = ("/tmp/codectest.in", "/tmp/codectest.out");
    if std::fs::write(input, data).is_err() {
        return 0;
    }

    let command = command.replace("{in}", input).replace("{out}", output);
    match std::process::Command::new("sh")
        .arg("-c")
        .arg(&command)
        .status()
    {
        Ok(status) if status.success() => {}
        _ => return 0,
    }

    std::fs::metadata(output)
        .map(|m| m.len() as usize)
        .unwrap_or(0)
}

/// Compresses `data` with the lz4 CLI and returns the compressed size (0 on
/// failure).
fn measure_lz4(data: &[u8]) -> usize {
    measure("lz4 -f -q {in} {out}", data)
}

/// Compresses `data` with the zstd CLI and returns the compressed size (0 on
/// failure).
fn measure_zstd(data: &[u8]) -> usize {
    measure("zstd -f -q {in} -o {out}", data)
}

/// Aggregates across files: sizes, log-space ratios (reported as geometric
/// means), and whether external compressors are measured too.
#[derive(Default)]
struct Stats {
    testz: bool,
    count: f64,
    size: f64,
    ratio: f64,
    ratio_lz4: f64,
    ratio_zstd: f64,
    total: f64,
    total_lz4: f64,
    total_zstd: f64,
}

/// Prints one file's raw size and codec ratio (plus lz4/zstd ratios in testz
/// mode) and accumulates the stats.
fn test_data(input: &[u8], count: usize, stride: usize, level: i32, stats: &mut Stats) {
    let mut decoded = vec![0u8; count * stride];
    match decode_vertex_buffer(&mut decoded, count, stride, input) {
        Err(_) if input.len() == decoded.len() => {
            // Some files are not encoded.
            decoded.copy_from_slice(input);
        }
        Err(error) => {
            print!(" error decoding input: {}", error_code(error));
            return;
        }
        Ok(()) => {}
    }

    let mut output = vec![0u8; encode_vertex_buffer_bound(count, stride)];
    let output_size = encode_vertex_buffer_level(&mut output, &decoded, count, stride, level, -1);
    output.truncate(output_size);

    print!(" raw {} KB\t", decoded.len() / 1024);
    print!(" vtx {:.3}", output.len() as f64 / decoded.len() as f64);

    stats.count += 1.0;
    stats.size += decoded.len() as f64;
    stats.total += output.len() as f64;
    stats.ratio += (output.len() as f64 / decoded.len() as f64).ln();

    if stats.testz {
        let decoded_lz4 = measure_lz4(&decoded);
        let output_lz4 = measure_lz4(&output);
        let decoded_zstd = measure_zstd(&decoded);
        let output_zstd = measure_zstd(&output);

        stats.total_lz4 += output_lz4 as f64;
        stats.total_zstd += output_zstd as f64;

        stats.ratio_lz4 += (output_lz4 as f64 / decoded.len() as f64).ln();
        stats.ratio_zstd += (output_zstd as f64 / decoded.len() as f64).ln();

        print!("\tlz4 {:.3}", decoded_lz4 as f64 / decoded.len() as f64);
        print!(" vtx+lz4 {:.3}", output_lz4 as f64 / decoded.len() as f64);

        print!("\tzstd {:.3}", decoded_zstd as f64 / decoded.len() as f64);
        print!(" vtx+zstd {:.3}", output_zstd as f64 / decoded.len() as f64);
    }
}

/// Prints the file's display name and delegates to [`test_data`].
fn test_file(path: &str, level: i32, stats: &mut Stats) {
    let Ok(input) = std::fs::read(path) else {
        return;
    };

    let name = path.rsplit('/').next().unwrap_or(path);
    let (count, stride) =
        parse_shape(name).expect("file name must look like v<count>_s<stride>_<name>");

    // The display name runs from after the second underscore to a _R suffix.
    let after = name.splitn(3, '_').nth(2).unwrap_or("");
    let display_len = after.find("_R").unwrap_or(after.len()).min(25);
    print!("{:>25}:", &after[..display_len]);

    test_data(&input, count, stride, level, stats);
    println!();
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    if args.len() > 1 && (args[1] == "-test" || args[1] == "-testz") {
        let mut stats = Stats {
            testz: args[1] == "-testz",
            ..Default::default()
        };
        let mut level = -1i32;
        if args.len() > 2
            && args[2].len() >= 2
            && args[2].starts_with('-')
            && args[2].as_bytes()[1].is_ascii_digit()
        {
            level = atoi(&args[2][1..]) as i32;
        }
        let first = if level < 0 { 2 } else { 3 };
        for path in &args[first..] {
            test_file(path, if level < 0 { 2 } else { level }, &mut stats);
        }

        println!("---");
        print!(
            "{} files: vtx {:.3}",
            stats.count as i32,
            (stats.ratio / stats.count).exp()
        );
        if stats.testz {
            println!(
                ", vtx+lz4 {:.3}, vtx+zstd {:.3}",
                (stats.ratio_lz4 / stats.count).exp(),
                (stats.ratio_zstd / stats.count).exp()
            );
        } else {
            println!();
        }

        print!(
            "total: {} files, raw {:.2} MB, vtx {:.2} MB",
            stats.count as i32,
            stats.size / 1024.0 / 1024.0,
            stats.total / 1024.0 / 1024.0
        );
        if stats.testz {
            println!(
                ", vtx+lz4 {:.2} MB, vtx+zstd {:.2} MB",
                stats.total_lz4 / 1024.0 / 1024.0,
                stats.total_zstd / 1024.0 / 1024.0
            );
        } else {
            println!();
        }

        return ExitCode::SUCCESS;
    }

    if args.len() < 2 || args.len() > 3 || atoi(&args[1]) <= 0 {
        eprintln!("Usage: {} <stride> [<count>]", args[0]);
        return ExitCode::from(1);
    }

    let stride = atoi(&args[1]) as usize;

    let mut input = Vec::new();
    std::io::stdin()
        .read_to_end(&mut input)
        .expect("stdin is readable");

    if args.len() == 3 {
        // With a count, the input is assumed to be codec-encoded: decode it.
        let count = atoi(&args[2]) as usize;

        let mut decoded = vec![0u8; count * stride];
        if let Err(error) = decode_vertex_buffer(&mut decoded, count, stride, &input) {
            eprintln!("Error decoding input: {}", error_code(error));
            return ExitCode::from(2);
        }

        std::io::stdout()
            .write_all(&decoded)
            .expect("stdout is writable");
    } else {
        let vertex_count = input.len() / stride;
        let mut output = vec![0u8; encode_vertex_buffer_bound(vertex_count, stride)];
        let output_size = encode_vertex_buffer(
            &mut output,
            &input[..vertex_count * stride],
            vertex_count,
            stride,
        );

        std::io::stdout()
            .write_all(&output[..output_size])
            .expect("stdout is writable");
    }
    ExitCode::SUCCESS
}
