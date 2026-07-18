//! The meshoptimizer demo testbed: runs every library algorithm over the
//! given meshes and prints size/quality/timing statistics.
//!
//! `demo <mesh.obj...>` processes each mesh; `demo -d <mesh.obj...>` runs the
//! development subset; `demo -n <mesh.obj...>` runs the cluster-LOD (nanite)
//! demo. Run with no arguments it prints a reminder that the unit tests live
//! in the library crate and run under `cargo test`.

mod clusterlod;
mod codecs;
mod dump;
mod mesh;
mod nanite;
mod sections;
mod simplify;

use mesh::{load_mesh, PackedVertex, PackedVertexOct};
use optimesh::simplifier::{SIMPLIFY_PERMISSIVE, SIMPLIFY_PRUNE};
use optimesh::stripifier::{stripify as stripify_lib, stripify_bound};

/// Monotonic seconds since program start.
pub fn timestamp() -> f64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

/// Runs every demo section over one loaded mesh: cache, overdraw, and fetch
/// optimization, stripification, meshlets, the codecs, spatial ordering,
/// reindexing, and simplification.
fn process(path: &str) {
    let Some(mesh) = load_mesh(path) else {
        return;
    };

    sections::optimize(&mesh, false);
    sections::optimize(&mesh, true);

    let mut copy = mesh.clone();
    sections::optimize_in_place(&mut copy, false);

    let mut copystrip = mesh.clone();
    sections::optimize_in_place(&mut copystrip, true);

    sections::stripify(&copy, false, ' ');
    sections::stripify(&copy, true, 'R');
    sections::stripify(&copystrip, true, 'S');

    sections::meshlets(&copy, true, false, false, false, false);
    sections::meshlets(&copy, false, false, false, false, false);
    sections::meshlets(&copy, false, true, false, false, false);
    sections::meshlets(&copy, false, false, true, false, false);
    sections::meshlets(&copy, false, true, false, true, false);

    sections::shadow(&copy);
    sections::filter_triangles(&copy);
    sections::tessellation_adjacency(&copy);
    sections::provoking(&copy);

    codecs::encode_index(&copy.indices, copy.vertices.len(), ' ');
    codecs::encode_index(&copystrip.indices, copystrip.vertices.len(), 'S');

    let mut strip = vec![0u32; stripify_bound(copystrip.indices.len())];
    let n = stripify_lib(&mut strip, &copystrip.indices, copystrip.vertices.len(), 0);
    strip.truncate(n);

    codecs::encode_index_sequence_section(&strip, copystrip.vertices.len(), 'D');

    codecs::pack_vertex::<PackedVertex>(&copy, "");
    codecs::encode_vertex::<PackedVertex>(&copy, "", 2);
    codecs::encode_vertex::<PackedVertexOct>(&copy, "O", 2);

    codecs::encode_meshlets(&mesh, 64, 96, true, 3);
    codecs::encode_meshlets_dxr(&mesh, 128, -14, 3);

    simplify::simplify(&mesh, 0.2, 0);
    simplify::simplify(&mesh, 0.1, SIMPLIFY_PRUNE);
    simplify::simplify_attr(&mesh, 0.2, 0);
    simplify::simplify_attr(&mesh, 0.1, SIMPLIFY_PERMISSIVE);
    simplify::simplify_update(&mesh, 0.2, 0);
    simplify::simplify_update(&mesh, 0.1, SIMPLIFY_PERMISSIVE);
    simplify::simplify_sloppy_section(&mesh, 0.2);
    simplify::simplify_complete(&mesh);
    simplify::simplify_points(&mesh, 0.2);
    simplify::simplify_clusters(&mesh, 0.2);

    sections::spatial_sort(&mesh);
    sections::spatial_sort_triangles_section(&mesh);
    sections::spatial_cluster_points_section(&mesh, 64);

    sections::reindex_fuzzy(&mesh);
    sections::coverage(&mesh);

    sections::tangents(&mesh);

    sections::process_deinterleaved(path);
}

/// The `-d` subset used during development: only the DXR meshlet codec.
fn process_dev(path: &str) {
    let Some(mesh) = load_mesh(path) else {
        return;
    };

    codecs::encode_meshlets_dxr(&mesh, 128, -14, 3);
}

/// The `-n` cluster-LOD (nanite) demo over one mesh.
fn process_nanite(path: &str) {
    let Some(mesh) = load_mesh(path) else {
        return;
    };

    nanite::nanite(&mesh.vertices, &mesh.indices);
}

/// Prints where the unit tests live, for the no-argument invocation.
fn note_tests() {
    println!("note: the reference testbed embeds the unit test suite; run `cargo test` in the library crate instead");
}

/// Dispatches on the first argument: `-d` runs the development subset, `-n` the
/// nanite demo, anything else the full pipeline per mesh; no arguments prints
/// the test note.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.is_empty() {
        note_tests();
    } else if args[0] == "-d" {
        for path in &args[1..] {
            process_dev(path);
        }
    } else if args[0] == "-n" {
        for path in &args[1..] {
            process_nanite(path);
        }
    } else {
        // Unlike the no-argument branch, this path must keep stdout limited to
        // per-mesh statistics, so it does not print the test note.
        for path in &args {
            process(path);
        }
    }
}
