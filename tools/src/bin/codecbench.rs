//! Benchmarks the codecs' decode throughput: vertex and index buffers,
//! meshlets (with and without vertex references), and the vertex filters.
//!
//! With no file arguments, a synthetic 1001x1001 grid is measured: each vertex
//! carries 16 hash-derived words of increasing bit width (1 to 16 bits) so
//! every encoding type is exercised. With `v<count>_s<stride>_` files, their
//! vertex streams are re-encoded and bulk decode speed is measured instead.
//! `-v` prints per-pass detail; `-l` repeats the measurement loop 100 times.

use meshopt_tools::util::parse_shape;
use optimesh::clusterizer::{
    build_meshlets, build_meshlets_bound, Meshlet, MeshletBuffers, Positions,
};
use optimesh::indexcodec::{decode_index_buffer, encode_index_buffer, encode_index_buffer_bound};
use optimesh::meshletcodec::{decode_meshlet, encode_meshlet, encode_meshlet_bound};
use optimesh::meshletutils::optimize_meshlet_level;
use optimesh::vcacheoptimizer::optimize_vertex_cache;
use optimesh::vertexcodec::{
    decode_vertex_buffer, encode_vertex_buffer, encode_vertex_buffer_bound,
};
use optimesh::vertexfilter::{
    decode_filter_color16, decode_filter_color8, decode_filter_exp, decode_filter_oct16,
    decode_filter_oct8, decode_filter_quat,
};
use optimesh::vfetchoptimizer::optimize_vertex_fetch;
use std::time::Instant;

/// Bytes per synthetic vertex (16 16-bit words).
const VERTEX_SIZE: usize = 32;

/// Seconds elapsed since the first call, from a process-wide monotonic clock.
fn timestamp() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// The murmur3 fmix32 finalizer, used to spread a grid cell index into
/// pseudo-random vertex words.
fn murmur3(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Measures vertex and index decode throughput over 50 attempts, keeping the
/// best rate for each.
fn bench_codecs(
    vertices: &[u8],
    indices: &[u32],
    best_vd: &mut f64,
    best_id: &mut f64,
    verbose: bool,
) {
    let vertex_count = vertices.len() / VERTEX_SIZE;
    let mut vb = vec![0u8; vertices.len()];
    let mut ib = vec![0u32; indices.len()];

    let mut vc = vec![0u8; encode_vertex_buffer_bound(vertex_count, VERTEX_SIZE)];
    let mut ic = vec![0u8; encode_index_buffer_bound(indices.len(), vertex_count)];

    if verbose {
        println!(
            "source: vertex data {} bytes, index data {} bytes",
            vertices.len(),
            indices.len() * 4
        );
    }

    optimize_vertex_cache(&mut ib, indices, vertex_count);
    optimize_vertex_fetch(&mut vb, &mut ib, vertices, VERTEX_SIZE);

    let vc_size = encode_vertex_buffer(&mut vc, &vb, vertex_count, VERTEX_SIZE);
    vc.truncate(vc_size);
    let ic_size = encode_index_buffer(&mut ic, &ib);
    ic.truncate(ic_size);

    if verbose {
        println!(
            "encode: vertex data {} bytes, index data {} bytes",
            vc.len(),
            ic.len()
        );
    }

    for _ in 0..50 {
        let t0 = timestamp();

        decode_vertex_buffer(&mut vb, vertex_count, VERTEX_SIZE, &vc).expect("valid vertex stream");

        let t1 = timestamp();

        decode_index_buffer(&mut ib, &ic).expect("valid index stream");

        let t2 = timestamp();

        if verbose {
            println!(
                "decode: vertex {:.2} ms ({:.2} GB/sec), index {:.2} ms ({:.2} GB/sec)",
                (t1 - t0) * 1000.0,
                vertices.len() as f64 / 1e9 / (t1 - t0),
                (t2 - t1) * 1000.0,
                (indices.len() * 4) as f64 / 1e9 / (t2 - t1)
            );
        }

        *best_vd = best_vd.max(vertices.len() as f64 / 1e9 / (t1 - t0));
        *best_id = best_id.max((indices.len() * 4) as f64 / 1e9 / (t2 - t1));
    }
}

/// Measures the decode filters on zero-filled buffers (they are branchless, so
/// content does not affect timing).
fn bench_filters(count: usize, best: &mut [f64; 6], verbose: bool) {
    let count4 = (count + 3) & !3;
    let d4_size = count4 * 4;
    let d8_size = count4 * 8;

    let mut oct8 = vec![0i8; count4 * 4];
    let mut oct16 = vec![0i16; count4 * 4];
    let mut quat = vec![0i16; count4 * 4];
    let mut col8 = vec![0u8; count4 * 4];
    let mut col16 = vec![0u16; count4 * 4];
    let mut exp = vec![0u32; count4 * 2];

    if verbose {
        println!("filters: oct8 data {d4_size} bytes, oct12/quat12 data {d8_size} bytes");
    }

    for _ in 0..50 {
        let t0 = timestamp();
        decode_filter_oct8(&mut oct8);
        let t1 = timestamp();
        decode_filter_oct16(&mut oct16);
        let t2 = timestamp();
        decode_filter_quat(&mut quat);
        let t3 = timestamp();
        decode_filter_color8(&mut col8);
        let t4 = timestamp();
        decode_filter_color16(&mut col16);
        let t5 = timestamp();
        decode_filter_exp(&mut exp);
        let t6 = timestamp();

        let rates = [
            d4_size as f64 / 1e9 / (t1 - t0),
            d8_size as f64 / 1e9 / (t2 - t1),
            d8_size as f64 / 1e9 / (t3 - t2),
            d4_size as f64 / 1e9 / (t4 - t3),
            d8_size as f64 / 1e9 / (t5 - t4),
            d8_size as f64 / 1e9 / (t6 - t5),
        ];

        if verbose {
            println!(
                "filter: oct8 {:.2} ms ({:.2} GB/sec), oct12 {:.2} ms ({:.2} GB/sec), quat12 {:.2} ms ({:.2} GB/sec), col8 {:.2} ms ({:.2} GB/sec), col12 {:.2} ms ({:.2} GB/sec), exp {:.2} ms ({:.2} GB/sec)",
                (t1 - t0) * 1000.0, rates[0],
                (t2 - t1) * 1000.0, rates[1],
                (t3 - t2) * 1000.0, rates[2],
                (t4 - t3) * 1000.0, rates[3],
                (t5 - t4) * 1000.0, rates[4],
                (t6 - t5) * 1000.0, rates[5]
            );
        }

        for (slot, rate) in best.iter_mut().zip(rates) {
            *slot = slot.max(rate);
        }
    }
}

/// Builds meshlets from the mesh, packs them into one encoded stream (with
/// vertex references when `encode_refs`), and measures bulk decode throughput.
fn bench_meshlets(
    positions: &[f32],
    indices: &[u32],
    encode_refs: bool,
    best_ml: &mut f64,
    verbose: bool,
) {
    let max_vertices = 64usize;
    let max_triangles = 96usize;
    let vertex_count = positions.len() / 3;

    let max_meshlets = build_meshlets_bound(indices.len(), max_vertices, max_triangles);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; indices.len()];
    let mut meshlet_triangles = vec![0u8; indices.len()];

    let count = build_meshlets(
        &mut MeshletBuffers {
            meshlets: &mut meshlets,
            vertices: &mut meshlet_vertices,
            triangles: &mut meshlet_triangles,
        },
        indices,
        &Positions {
            data: positions,
            count: vertex_count,
            stride: 12,
        },
        max_vertices,
        max_triangles,
        0.0,
    );
    meshlets.truncate(count);

    let last = meshlets.last().expect("at least one meshlet");
    meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
    meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);

    let mut cbuf = vec![0u8; encode_meshlet_bound(max_vertices, max_triangles)];

    // Optimize each meshlet for locality before encoding.
    for m in &meshlets {
        optimize_meshlet_level(
            &mut meshlet_vertices
                [m.vertex_offset as usize..(m.vertex_offset + m.vertex_count) as usize],
            m.vertex_count as usize,
            &mut meshlet_triangles
                [m.triangle_offset as usize..(m.triangle_offset + m.triangle_count * 3) as usize],
            m.triangle_count as usize,
            3,
        );
    }

    // Optimize meshlet_vertices for locality (requires a vertex reorder).
    let position_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    let mut positions_copy = vec![0u8; position_bytes.len()];
    optimize_vertex_fetch(
        &mut positions_copy,
        &mut meshlet_vertices,
        &position_bytes,
        12,
    );

    let mut packed: Vec<u8> = Vec::new();
    let mut totals = 0usize;

    for m in &meshlets {
        let mvc = if encode_refs {
            m.vertex_count as usize
        } else {
            0
        };

        let vo = m.vertex_offset as usize;
        let to = m.triangle_offset as usize;
        let mbs = encode_meshlet(
            &mut cbuf,
            &meshlet_vertices[vo..vo + mvc],
            mvc,
            &meshlet_triangles[to..to + m.triangle_count as usize * 3],
            m.triangle_count as usize,
        );
        assert!(mbs > 0, "meshlet encodes");

        packed.push(mvc as u8);
        packed.push(m.triangle_count as u8);
        packed.push((mbs & 0xff) as u8);
        packed.push(((mbs >> 8) & 0xff) as u8);
        packed.extend_from_slice(&cbuf[..mbs]);

        totals += m.triangle_count as usize * 3 + mvc * 4;
    }

    if verbose {
        println!(
            "meshlets ({}/{}): {} meshlets, packed {} bytes ({:.1} bits/triangle)",
            max_vertices,
            max_triangles,
            meshlets.len(),
            packed.len(),
            (packed.len() * 8) as f64 / (indices.len() / 3) as f64
        );
    }

    let mut rv = [0u32; 256];
    let mut rt = [0u8; 256 * 3];

    for _ in 0..50 {
        let t0 = timestamp();

        let mut p = 0usize;
        for _ in 0..meshlets.len() {
            let mvc = packed[p] as usize;
            let mtc = packed[p + 1] as usize;
            let mbs = packed[p + 2] as usize | ((packed[p + 3] as usize) << 8);
            decode_meshlet(&mut rv, &mut rt, mvc, mtc, &packed[p + 4..p + 4 + mbs])
                .expect("valid meshlet stream");
            p += 4 + mbs;
        }
        assert_eq!(p, packed.len(), "packed stream fully consumed");

        let t1 = timestamp();

        if verbose {
            println!(
                "meshlet decode: {:.2} ms ({:.2} GB/sec)",
                (t1 - t0) * 1000.0,
                totals as f64 / 1e9 / (t1 - t0)
            );
        }

        *best_ml = best_ml.max(totals as f64 / 1e9 / (t1 - t0));
    }
}

/// One input file's re-encoded vertex stream and shape.
struct File {
    data: Vec<u8>,
    stride: usize,
    count: usize,
}

/// Reads a `v<count>_s<stride>_<name>` vertex file, decoding it when it is a
/// codec stream (and treating it as raw data otherwise), then re-encodes it and
/// returns the encoded stream with its shape.
fn read_file(path: &str) -> File {
    let input = std::fs::read(path).expect("input file is readable");

    let name = path.rsplit('/').next().unwrap_or(path);
    let (count, stride) =
        parse_shape(name).expect("file name must look like v<count>_s<stride>_<name>");

    let mut decoded = vec![0u8; count * stride];
    if decode_vertex_buffer(&mut decoded, count, stride, &input).is_err()
        && input.len() == decoded.len()
    {
        // Some files are not encoded.
        decoded.copy_from_slice(&input);
    }

    let mut data = vec![0u8; encode_vertex_buffer_bound(count, stride)];
    let size = encode_vertex_buffer(&mut data, &decoded, count, stride);
    data.truncate(size);

    File {
        data,
        stride,
        count,
    }
}

/// Parses the `-v` and `-l` flags and benchmarks either the given vertex files
/// or, with no file arguments, the synthetic grid across every codec.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verbose = args.iter().any(|a| a == "-v");
    let do_loop = args.iter().any(|a| a == "-l");
    let inputs = args[1..].iter().any(|a| !a.starts_with('-'));

    if inputs {
        let files: Vec<File> = args[1..]
            .iter()
            .filter(|a| !a.starts_with('-'))
            .map(|a| read_file(a))
            .collect();

        let mut max_size = 0usize;
        let mut total_size = 0usize;
        let mut total_comp = 0usize;
        for f in &files {
            max_size = max_size.max(f.count * f.stride);
            total_size += f.count * f.stride;
            total_comp += f.data.len();
        }

        println!(
            "{} files, ratio {:.2} ({:.2} MB => {:.2} MB)",
            files.len(),
            total_comp as f64 / total_size as f64,
            total_size as f64 / 1024.0 / 1024.0,
            total_comp as f64 / 1024.0 / 1024.0
        );

        let mut buffer = vec![0u8; max_size];

        for _ in 0..if do_loop { 100 } else { 1 } {
            let mut best_vd = 0f64;

            for _ in 0..50 {
                let t0 = timestamp();

                for f in &files {
                    decode_vertex_buffer(
                        &mut buffer[..f.count * f.stride],
                        f.count,
                        f.stride,
                        &f.data,
                    )
                    .expect("valid vertex stream");
                }

                let t1 = timestamp();

                best_vd = best_vd.max(total_size as f64 / 1e9 / (t1 - t0));
            }

            println!("Score (GB/s):\t{best_vd:.2}");
        }
        return;
    }

    const N: usize = 1000;

    let mut vertices = Vec::with_capacity((N + 1) * (N + 1) * VERTEX_SIZE);
    let mut positions = vec![0f32; (N + 1) * (N + 1) * 3];

    for x in 0..=N {
        for y in 0..=N {
            let index = vertices.len() / VERTEX_SIZE;

            for k in 0..16 {
                let h = murmur3(((x * (N + 1) + y) * 16 + k) as u32);

                // A random (k+1)-bit word per component exercises every
                // encoding type (without stressing the sentinel logic, which
                // is branchless anyway).
                let word = (h & ((1u32 << (k + 1)) - 1)) as u16;
                vertices.extend_from_slice(&word.to_le_bytes());
            }

            positions[index * 3] = x as f32;
            positions[index * 3 + 1] = y as f32;
            positions[index * 3 + 2] = 0.0;
        }
    }

    let mut indices = Vec::with_capacity(N * N * 6);
    for x in 0..N {
        for y in 0..N {
            indices.push(((x) * (N + 1) + (y)) as u32);
            indices.push(((x + 1) * (N + 1) + (y)) as u32);
            indices.push(((x) * (N + 1) + (y + 1)) as u32);

            indices.push(((x) * (N + 1) + (y + 1)) as u32);
            indices.push(((x + 1) * (N + 1) + (y)) as u32);
            indices.push(((x + 1) * (N + 1) + (y + 1)) as u32);
        }
    }

    println!("Codec:\tvtx\tidx\tmlet\tmlet\u{394}\toct8\toct12\tquat12\tcol8\tcol12\texp");

    for _ in 0..if do_loop { 100 } else { 1 } {
        let mut best_vd = 0f64;
        let mut best_id = 0f64;
        bench_codecs(&vertices, &indices, &mut best_vd, &mut best_id, verbose);

        let mut best_ml = 0f64;
        let mut best_mt = 0f64;
        bench_meshlets(&positions, &indices, true, &mut best_ml, verbose);
        bench_meshlets(&positions, &indices, false, &mut best_mt, verbose);

        let mut best_filters = [0f64; 6];
        bench_filters(8 * N * N, &mut best_filters, verbose);

        println!(
            "GB/s :\t{best_vd:.2}\t{best_id:.2}\t{best_ml:.2}\t{best_mt:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
            best_filters[0], best_filters[1], best_filters[2], best_filters[3], best_filters[4], best_filters[5]
        );
    }
}
