//! Fuzzes the meshlet builders and cluster partitioner over small random
//! meshes, comparing every output (meshlet descriptors, vertex/triangle
//! arrays, partition assignments) against the vendored C reference and
//! requiring an exact match.
//!
//! Vertex data comes from a fixed xorshift generator rather than platform libc
//! rand(), so the same input bytes produce the same mesh everywhere.
#![no_main]
#![allow(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use optimesh::clusterizer::{
    build_meshlets, build_meshlets_flex, build_meshlets_scan, build_meshlets_spatial, Meshlet,
    MeshletBuffers, MeshletOptions, Positions,
};
use optimesh::partition::partition_clusters;

/// The meshlet descriptor layout as the C reference writes it, filled by the C
/// builders so their output can be compared field by field.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct CMeshlet {
    vertex_offset: u32,
    triangle_offset: u32,
    vertex_count: u32,
    triangle_count: u32,
}

extern "C" {
    fn meshopt_buildMeshlets(
        meshlets: *mut CMeshlet,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        max_vertices: usize,
        max_triangles: usize,
        cone_weight: f32,
    ) -> usize;
    fn meshopt_buildMeshletsScan(
        meshlets: *mut CMeshlet,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_count: usize,
        max_vertices: usize,
        max_triangles: usize,
    ) -> usize;
    fn meshopt_buildMeshletsFlex(
        meshlets: *mut CMeshlet,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        max_vertices: usize,
        min_triangles: usize,
        max_triangles: usize,
        cone_weight: f32,
        split_factor: f32,
    ) -> usize;
    fn meshopt_buildMeshletsSpatial(
        meshlets: *mut CMeshlet,
        meshlet_vertices: *mut u32,
        meshlet_triangles: *mut u8,
        indices: *const u32,
        index_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        max_vertices: usize,
        min_triangles: usize,
        max_triangles: usize,
        fill_weight: f32,
    ) -> usize;
    fn meshopt_partitionClusters(
        destination: *mut u32,
        cluster_indices: *const u32,
        total_index_count: usize,
        cluster_index_counts: *const u32,
        cluster_count: usize,
        vertex_positions: *const f32,
        vertex_count: usize,
        vertex_positions_stride: usize,
        target_partition_size: usize,
    ) -> usize;
}

/// Compares one builder run against the reference, given closures that fill
/// (meshlets, vertices, triangles) and return the meshlet count.
fn compare(
    label: &str,
    rust: impl FnOnce(&mut [Meshlet], &mut [u32], &mut [u8]) -> usize,
    reference: impl FnOnce(&mut [CMeshlet], &mut [u32], &mut [u8]) -> usize,
) {
    const CAP: usize = 999;
    let mut got_m = vec![Meshlet::default(); CAP];
    let mut got_v = vec![0u32; CAP * 3];
    let mut got_t = vec![0u8; CAP * 4];
    let got_n = rust(&mut got_m, &mut got_v, &mut got_t);

    let mut want_m = vec![CMeshlet::default(); CAP];
    let mut want_v = vec![0u32; CAP * 3];
    let mut want_t = vec![0u8; CAP * 4];
    let want_n = reference(&mut want_m, &mut want_v, &mut want_t);

    assert_eq!(got_n, want_n, "{label}: meshlet count");
    for (i, (g, w)) in got_m[..got_n].iter().zip(&want_m[..want_n]).enumerate() {
        let g = CMeshlet {
            vertex_offset: g.vertex_offset,
            triangle_offset: g.triangle_offset,
            vertex_count: g.vertex_count,
            triangle_count: g.triangle_count,
        };
        assert_eq!(g, *w, "{label}: meshlet {i}");
    }
    if let Some(last) = want_m[..want_n].last() {
        let vend = (last.vertex_offset + last.vertex_count) as usize;
        let tend = (last.triangle_offset + last.triangle_count * 3) as usize;
        assert_eq!(got_v[..vend], want_v[..vend], "{label}: meshlet vertices");
        assert_eq!(got_t[..tend], want_t[..tend], "{label}: meshlet triangles");
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }

    // Deterministic vertex positions on an integer lattice in 0..10.
    let mut state = data[0] as u32 | 0x100;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % 10
    };
    let mut vb = [[0f32; 4]; 100];
    for v in &mut vb {
        for slot in v.iter_mut() {
            *slot = next() as f32;
        }
    }
    let positions: Vec<f32> = vb.iter().flatten().copied().collect();

    let index_count = (data.len() - 1).min(999) / 3 * 3;
    let ib: Vec<u32> = data[1..1 + index_count]
        .iter()
        .map(|&b| (b % 100) as u32)
        .collect();

    let pos = Positions {
        data: &positions,
        count: 100,
        stride: 16,
    };

    compare(
        "build",
        |m, v, t| {
            build_meshlets(
                &mut MeshletBuffers {
                    meshlets: m,
                    vertices: v,
                    triangles: t,
                },
                &ib,
                &pos,
                4,
                4,
                0.0,
            )
        },
        |m, v, t| unsafe {
            meshopt_buildMeshlets(
                m.as_mut_ptr(),
                v.as_mut_ptr(),
                t.as_mut_ptr(),
                ib.as_ptr(),
                ib.len(),
                positions.as_ptr(),
                100,
                16,
                4,
                4,
                0.0,
            )
        },
    );

    for max_triangles in [4usize, 8] {
        compare(
            "scan",
            |m, v, t| {
                build_meshlets_scan(
                    &mut MeshletBuffers {
                        meshlets: m,
                        vertices: v,
                        triangles: t,
                    },
                    &ib,
                    100,
                    4,
                    max_triangles,
                )
            },
            |m, v, t| unsafe {
                meshopt_buildMeshletsScan(
                    m.as_mut_ptr(),
                    v.as_mut_ptr(),
                    t.as_mut_ptr(),
                    ib.as_ptr(),
                    ib.len(),
                    100,
                    4,
                    max_triangles,
                )
            },
        );
    }

    for (max_vertices, min_triangles, max_triangles) in [
        (4usize, 4usize, 8usize),
        (8, 8, 16),
        (16, 8, 32),
        (16, 16, 32),
    ] {
        let options = MeshletOptions {
            max_vertices,
            min_triangles,
            max_triangles,
            cone_weight: 0.0,
            split_factor: 2.0,
        };
        compare(
            "flex",
            |m, v, t| {
                build_meshlets_flex(
                    &mut MeshletBuffers {
                        meshlets: m,
                        vertices: v,
                        triangles: t,
                    },
                    &ib,
                    &pos,
                    &options,
                )
            },
            |m, v, t| unsafe {
                meshopt_buildMeshletsFlex(
                    m.as_mut_ptr(),
                    v.as_mut_ptr(),
                    t.as_mut_ptr(),
                    ib.as_ptr(),
                    ib.len(),
                    positions.as_ptr(),
                    100,
                    16,
                    max_vertices,
                    min_triangles,
                    max_triangles,
                    0.0,
                    2.0,
                )
            },
        );
    }

    for (max_vertices, min_triangles, max_triangles) in [
        (4usize, 4usize, 8usize),
        (8, 4, 32),
        (8, 8, 32),
        (8, 12, 32),
        (16, 16, 32),
        (16, 32, 32),
    ] {
        compare(
            "spatial",
            |m, v, t| {
                build_meshlets_spatial(
                    &mut MeshletBuffers {
                        meshlets: m,
                        vertices: v,
                        triangles: t,
                    },
                    &ib,
                    &pos,
                    max_vertices,
                    min_triangles,
                    max_triangles,
                    0.0,
                )
            },
            |m, v, t| unsafe {
                meshopt_buildMeshletsSpatial(
                    m.as_mut_ptr(),
                    v.as_mut_ptr(),
                    t.as_mut_ptr(),
                    ib.as_ptr(),
                    ib.len(),
                    positions.as_ptr(),
                    100,
                    16,
                    max_vertices,
                    min_triangles,
                    max_triangles,
                    0.0,
                )
            },
        );
    }

    // Partitioning: every triangle is its own cluster.
    if !ib.is_empty() {
        let cluster_sizes = vec![3u32; ib.len() / 3];
        let mut got = vec![0u32; 999];
        let got_n =
            partition_clusters(&mut got, &ib, &cluster_sizes, Some(&positions), 100, 16, 12);

        let mut want = vec![0u32; 999];
        let want_n = unsafe {
            meshopt_partitionClusters(
                want.as_mut_ptr(),
                ib.as_ptr(),
                ib.len(),
                cluster_sizes.as_ptr(),
                cluster_sizes.len(),
                positions.as_ptr(),
                100,
                16,
                12,
            )
        };

        assert_eq!(got_n, want_n, "partition count");
        assert_eq!(
            got[..cluster_sizes.len()],
            want[..cluster_sizes.len()],
            "partition assignments"
        );
    }
});
