//! The gltfpack command-line tool: parses options into optimization settings and
//! runs the pipeline on a glTF/GLB file.

use gltfpack::data::{TextureKind, TextureMode, TEXTURE_KIND_COUNT};
use gltfpack::gltfpack::{defaults, gltfpack, version};
use std::process::ExitCode;

/// Consumes and returns the argument following the current one.
fn take(args: &[String], i: &mut usize) -> String {
    *i += 1;
    args[*i].clone()
}

/// Parses a comma-separated list of texture classes into a bitmask over kinds.
fn texture_mask(arg: &str) -> u32 {
    let mut result = 0;
    for seg in arg.split(',') {
        match seg {
            "color" => result |= 1 << TextureKind::Color as u32,
            "normal" => result |= 1 << TextureKind::Normal as u32,
            "attrib" => result |= 1 << TextureKind::Attrib as u32,
            _ => eprintln!("Warning: unrecognized texture class {seg}"),
        }
    }
    result
}

/// Applies `value` to every per-kind slot selected by `mask`.
fn apply_setting<T: Copy>(data: &mut [T; TEXTURE_KIND_COUNT], value: T, mask: u32) {
    for (k, slot) in data.iter_mut().enumerate() {
        if mask & (1 << k) != 0 {
            *slot = value;
        }
    }
}

/// Whether the string begins with an ASCII digit.
fn starts_digit(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_digit)
}

/// Whether the string begins with an ASCII letter.
fn starts_alpha(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
}

/// Prints usage to stderr; with `help` set it lists every option, otherwise
/// just the basics and a pointer to -h.
fn print_usage(help: bool) {
    eprintln!("gltfpack {}", version());
    eprintln!("Usage: gltfpack [options] -i input -o output");
    eprintln!("\nBasics:");
    eprintln!("\t-i file: input file to process, .gltf/.glb/.obj");
    eprintln!("\t-o file: output file path, .gltf/.glb");
    eprintln!("\t-c: produce compressed gltf/glb files (-cc/-cz for higher compression ratio)");
    if help {
        eprintln!("\nSimplification:");
        eprintln!(
            "\t-si R: simplify meshes targeting triangle/point count ratio R (default: 1; 0..1)"
        );
        eprintln!("\t-se E: limit simplification error to E (default: 0.01; 0..1)");
        eprintln!("\t-sp: permissive simplification across attribute discontinuities");
        eprintln!("\t-sa: aggressively simplify to the target ratio disregarding quality");
        eprintln!("\t-slb: lock border vertices during simplification");
        eprintln!("\nVertex precision:");
        eprintln!("\t-vp/-vt/-vn/-vc N: N-bit quantization for positions/uv/normals/colors");
        eprintln!("\t-vpi/-vpn/-vpf: integer (default) / normalized / float positions");
        eprintln!("\t-vtf/-vnf: float texture coordinates / normals");
        eprintln!("\t-vi: interleaved vertex attributes");
        eprintln!("\t-gt: generate tangent frames when needed");
        eprintln!("\t-kv: keep source vertex attributes even if unused");
        eprintln!("\nAnimations:");
        eprintln!("\t-at/-ar/-as N: N-bit quantization for translation/rotation/scale");
        eprintln!("\t-af N: resample animations at N Hz (default: 30; 0 to disable)");
        eprintln!("\t-ac: keep constant animation tracks");
        eprintln!("\nScene:");
        eprintln!("\t-kn: keep named nodes and their meshes");
        eprintln!("\t-km: keep named materials and disable merging");
        eprintln!("\t-ke: keep extras data");
        eprintln!("\t-mm: merge instances of the same mesh");
        eprintln!("\t-mi: use EXT_mesh_gpu_instancing for multiple instances");
        eprintln!("\nMiscellaneous:");
        eprintln!(
            "\t-cf: compressed files with a fallback for loaders without compression support"
        );
        eprintln!("\t-ce ext|khr: EXT or KHR meshopt compression extension");
        eprintln!("\t-noq: disable quantization");
        eprintln!("\t-v: verbose output / print version (when used alone)");
        eprintln!("\t-h: display this help and exit");
    } else {
        eprintln!("\nRun gltfpack -h to display a full list of options");
    }
}

/// Parses the command-line arguments into settings, validates the combination,
/// and runs the packer, returning the process exit code.
fn run() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut settings = defaults();

    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut report: Option<String> = None;
    let mut help = false;
    let mut require_texc = false;

    // Walk the arguments; an option that takes a value pulls it with take(),
    // which advances the cursor past the consumed value.
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].clone();
        let next = args.get(i + 1).cloned();
        let next_digit = next.as_deref().is_some_and(starts_digit);
        let next_alpha = next.as_deref().is_some_and(starts_alpha);

        match arg.as_str() {
            "-vp" if next_digit => settings.pos_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 16),
            "-vt" if next_digit => settings.tex_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 16),
            "-vn" if next_digit => settings.nrm_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 16),
            "-vc" if next_digit => settings.col_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 16),
            "-vpi" => {
                settings.pos_float = false;
                settings.pos_normalized = false;
            }
            "-vpn" => {
                settings.pos_float = false;
                settings.pos_normalized = true;
            }
            "-vpf" => settings.pos_float = true,
            "-vtf" => settings.tex_float = true,
            "-vnf" => settings.nrm_float = true,
            "-vi" => settings.mesh_interleaved = true,
            "-gt" => settings.mesh_tangents = true,
            "-at" if next_digit => settings.trn_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 24),
            "-ar" if next_digit => settings.rot_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(4, 16),
            "-as" if next_digit => settings.scl_bits = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 24),
            "-af" if next_digit => settings.anim_freq = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(0, 100),
            "-ac" => settings.anim_const = true,
            "-kn" => settings.keep_nodes = true,
            "-km" => settings.keep_materials = true,
            "-ke" => settings.keep_extras = true,
            "-kv" => settings.keep_attributes = true,
            "-mdd" => {
                eprintln!("Warning: option -mdd disables mesh deduplication and is temporary; avoid production usage");
                settings.mesh_dedup = false;
            }
            "-mm" => settings.mesh_merge = true,
            "-mi" => settings.mesh_instancing = true,
            "-si" if next_digit => settings.simplify_ratio = take(&args, &mut i).parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
            "-se" if next_digit => settings.simplify_error = take(&args, &mut i).parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
            "-sa" => settings.simplify_aggressive = true,
            "-slb" => settings.simplify_lock_borders = true,
            "-sv" => eprintln!("Warning: attribute aware simplification is enabled by default; -sv is only for compatibility"),
            "-svd" => {
                eprintln!("Warning: option -svd disables attribute aware simplification and is temporary; avoid production usage");
                settings.simplify_attributes = false;
            }
            "-ssd" => {
                eprintln!("Warning: option -ssd disables scaled simplification error and is temporary; avoid production usage");
                settings.simplify_scaled = false;
            }
            "-sp" => settings.simplify_permissive = true,
            "-tu" => {
                settings.texture_ktx2 = true;
                let mask = if next_alpha { texture_mask(&take(&args, &mut i)) } else { !0u32 };
                apply_setting(&mut settings.texture_mode, TextureMode::Uastc, mask);
            }
            "-tc" => {
                settings.texture_ktx2 = true;
                let mask = if next_alpha { texture_mask(&take(&args, &mut i)) } else { !0u32 };
                apply_setting(&mut settings.texture_mode, TextureMode::Etc1s, mask);
            }
            "-tw" => {
                settings.texture_webp = true;
                let mask = if next_alpha { texture_mask(&take(&args, &mut i)) } else { !0u32 };
                apply_setting(&mut settings.texture_mode, TextureMode::WebP, mask);
            }
            "-tq" if next_alpha && args.get(i + 2).is_some_and(|s| starts_digit(s)) => {
                require_texc = true;
                let mask = texture_mask(&take(&args, &mut i));
                let quality = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 10);
                apply_setting(&mut settings.texture_quality, quality, mask);
            }
            "-tq" if next_digit => {
                require_texc = true;
                let quality = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(1, 10);
                apply_setting(&mut settings.texture_quality, quality, !0u32);
            }
            "-ts" if next_alpha && args.get(i + 2).is_some_and(|s| starts_digit(s)) => {
                require_texc = true;
                let mask = texture_mask(&take(&args, &mut i));
                let scale = take(&args, &mut i).parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0);
                apply_setting(&mut settings.texture_scale, scale, mask);
            }
            "-ts" if next_digit => {
                require_texc = true;
                let scale = take(&args, &mut i).parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0);
                apply_setting(&mut settings.texture_scale, scale, !0u32);
            }
            "-tl" if next_alpha && args.get(i + 2).is_some_and(|s| starts_digit(s)) => {
                require_texc = true;
                let mask = texture_mask(&take(&args, &mut i));
                let limit = take(&args, &mut i).parse::<i32>().unwrap_or(0);
                apply_setting(&mut settings.texture_limit, limit, mask);
            }
            "-tl" if next_digit => {
                require_texc = true;
                let limit = take(&args, &mut i).parse::<i32>().unwrap_or(0);
                apply_setting(&mut settings.texture_limit, limit, !0u32);
            }
            "-tp" => {
                require_texc = true;
                settings.texture_pow2 = true;
            }
            "-tfy" => {
                require_texc = true;
                settings.texture_flipy = true;
            }
            "-tr" => settings.texture_ref = true,
            "-tj" if next_digit => settings.texture_jobs = take(&args, &mut i).parse::<i32>().unwrap_or(0).clamp(0, 128),
            "-noq" => settings.quantize = false,
            "-i" if next.is_some() && input.is_none() => input = Some(take(&args, &mut i)),
            "-o" if next.is_some() && output.is_none() => output = Some(take(&args, &mut i)),
            "-r" if next.is_some() && report.is_none() => report = Some(take(&args, &mut i)),
            "-c" => settings.compress = true,
            "-cc" => {
                settings.compress = true;
                settings.compressmore = true;
            }
            "-cf" => {
                settings.compress = true;
                settings.fallback = true;
            }
            "-cz" => {
                settings.compress = true;
                settings.compressmore = true;
                settings.compresskhr = true;
            }
            "-ce" if next.as_deref() == Some("khr") || next.as_deref() == Some("ext") => {
                settings.compress = true;
                settings.compresskhr = take(&args, &mut i) == "khr";
            }
            "-v" => settings.verbose = 1,
            "-vv" => settings.verbose = 2,
            "-h" => help = true,
            _ if arg.starts_with('-') => {
                eprintln!("Unrecognized option {arg}");
                return ExitCode::from(1);
            }
            _ => {
                eprintln!("Expected option, got {arg} instead");
                return ExitCode::from(1);
            }
        }
        i += 1;
    }

    // Shortcut: `gltfpack -v` prints the version.
    if settings.verbose != 0 && args.len() == 2 {
        println!("gltfpack {}", version());
        return ExitCode::SUCCESS;
    }

    let (input, output) = match (input, output) {
        (Some(i), Some(o)) if !help => (i, o),
        _ => {
            print_usage(help);
            return ExitCode::from(1);
        }
    };

    if settings.texture_ktx2 || settings.texture_webp {
        eprintln!(
            "Error: this build of gltfpack does not support texture compression (-tc/-tu/-tw)"
        );
        return ExitCode::from(3);
    }
    if require_texc {
        eprintln!("Texture processing is only supported when texture compression is enabled via -tc/-tu/-tw");
        return ExitCode::from(1);
    }
    if settings.texture_ref && (settings.texture_ktx2 || settings.texture_webp) {
        eprintln!("Option -tr currently can not be used together with texture compression");
        return ExitCode::from(1);
    }
    if settings.fallback && settings.compressmore {
        eprintln!("Option -cf can not be used together with -cc");
        return ExitCode::from(1);
    }
    if settings.fallback && (settings.pos_float || settings.tex_float || settings.nrm_float) {
        eprintln!("Option -cf can not be used together with -vpf, -vtf or -vnf");
        return ExitCode::from(1);
    }
    if settings.keep_nodes && (settings.mesh_merge || settings.mesh_instancing) {
        eprintln!(
            "Warning: option -kn disables mesh merge (-mm) and mesh instancing (-mi) optimizations"
        );
    }

    match gltfpack(&input, &output, &settings) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::from(2)
        }
    }
}

/// Entry point; delegates to run and returns its exit code.
fn main() -> ExitCode {
    run()
}
