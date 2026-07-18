//! Clusterizer and bounds tests: degenerate inputs, sphere bounds with and
//! without radii, meshlet building at various limits, and meshlet index
//! extraction.

use optimesh::clusterizer::{
    build_meshlets, build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, Meshlet,
    MeshletBuffers, MeshletOptions, Positions,
};
use optimesh::meshletutils::{
    compute_cluster_bounds, compute_sphere_bounds, extract_meshlet_indices, optimize_meshlet,
};

/// Wraps a position array as [`Positions`], deriving the vertex count from the
/// byte length and stride.
fn positions(data: &[f32], stride: usize) -> Positions<'_> {
    Positions {
        data,
        count: data.len() * 4 / stride,
        stride,
    }
}

/// Builds meshlets with the classic entry, returning descriptors plus the
/// vertex and triangle arrays.
fn meshlets(
    indices: &[u32],
    pos: &Positions,
    max_vertices: usize,
    max_triangles: usize,
) -> (Vec<Meshlet>, Vec<u32>, Vec<u8>) {
    let bound = build_meshlets_bound(indices.len().max(3), max_vertices, max_triangles);
    let mut ml = vec![Meshlet::default(); bound];
    let mut mv = vec![0u32; indices.len().max(1)];
    let mut mt = vec![0u8; indices.len().max(1) + 3];
    let count = build_meshlets(
        &mut MeshletBuffers {
            meshlets: &mut ml,
            vertices: &mut mv,
            triangles: &mut mt,
        },
        indices,
        pos,
        max_vertices,
        max_triangles,
        0.0,
    );
    ml.truncate(count);
    (ml, mv, mt)
}

/// Zero-area, repeated-corner, and opposed-normal clusters give empty or
/// trivial-accept bounds, while the bounding sphere still covers the geometry.
#[test]
fn cluster_bounds_degenerate() {
    let vbd = [0f32; 9];
    let ibd = [0u32, 0, 0];
    let ib1 = [0u32, 1, 2];

    // Zero triangles, a topology-degenerate triangle, and a
    // position-degenerate triangle all produce empty bounds.
    let bounds0 = compute_cluster_bounds(&[], &[], 0, 12);
    let boundsd = compute_cluster_bounds(&ibd, &vbd, 3, 12);
    let bounds1 = compute_cluster_bounds(&ib1, &vbd, 3, 12);

    assert!(bounds0.center == [0.0; 3] && bounds0.radius == 0.0);
    assert!(boundsd.center == [0.0; 3] && boundsd.radius == 0.0);
    assert!(bounds1.center == [0.0; 3] && bounds1.radius == 0.0);

    let vb1 = [1f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let ib2 = [0u32, 1, 2, 0, 2, 1];

    // Two triangles with opposite normals give a degenerate cone.
    let bounds2 = compute_cluster_bounds(&ib2, &vb1, 3, 12);

    assert_eq!(bounds2.cone_apex, [0.0; 3]);
    assert_eq!(bounds2.cone_axis, [0.0; 3]);
    assert_eq!(bounds2.cone_cutoff, 1.0);
    assert_eq!(bounds2.cone_axis_s8, [0; 3]);
    assert_eq!(bounds2.cone_cutoff_s8, 127);

    // The bounding sphere must still be intact (bounding-box check).
    for k in 0..3 {
        assert!(
            bounds2.center[k] - bounds2.radius <= 0.0 && bounds2.center[k] + bounds2.radius >= 1.0
        );
    }
}

/// Point spheres center inside the hull; a per-point radius lets the outermost
/// sphere envelop the whole set.
#[test]
fn sphere_bounds() {
    let vbr: [f32; 16] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 3.0,
    ];

    // Without radii, the center lies inside the tetrahedron.
    let bounds = compute_sphere_bounds(&vbr, 4, 16, None, 0);
    assert!((bounds.center[0] - 0.5).abs() < 1e-2);
    assert!((bounds.center[1] - 0.5).abs() < 1e-2);
    assert!((bounds.center[2] - 0.5).abs() < 1e-2);
    assert!(bounds.radius < 0.87);

    // With radii, the last sphere envelops the entire set.
    let boundsr = compute_sphere_bounds(&vbr, 4, 16, Some(&vbr[3..]), 16);
    assert!((boundsr.center[0] - 1.0).abs() < 1e-2);
    assert!((boundsr.center[1] - 0.0).abs() < 1e-2);
    assert!((boundsr.center[2] - 1.0).abs() < 1e-2);
    assert!((boundsr.radius - 3.0).abs() < 1e-2);
}

/// An empty index buffer produces no meshlets.
#[test]
fn meshlets_empty() {
    let vbd = [0f32; 4 * 3];
    let (ml, _, _) = meshlets(&[], &positions(&vbd, 12), 64, 64);
    assert!(ml.is_empty());
}

/// A dense four-vertex, two-triangle mesh packs into one meshlet with both
/// triangles in input order.
#[test]
fn meshlets_dense() {
    let vbd = [0f32; 4 * 3];
    let ibd = [0u32, 2, 1, 1, 2, 3];

    let (ml, mv, mt) = meshlets(&ibd, &positions(&vbd, 12), 64, 64);

    assert_eq!(ml.len(), 1);
    assert_eq!(ml[0].triangle_count, 2);
    assert_eq!(ml[0].vertex_count, 4);

    // Triangles could technically be rotated within the meshlet; assume not.
    let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
    let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];
    assert_eq!(tri0, ibd[..3]);
    assert_eq!(tri1, ibd[3..]);
}

/// Non-contiguous vertex indices still pack into one meshlet, exercising the
/// sparse clear path.
#[test]
fn meshlets_sparse() {
    let vbd = [0f32; 16 * 3];
    let ibd = [0u32, 7, 15, 15, 7, 3];

    let (ml, mv, mt) = meshlets(&ibd, &positions(&vbd, 12), 64, 64);

    assert_eq!(ml.len(), 1);
    assert_eq!(ml[0].triangle_count, 2);
    assert_eq!(ml[0].vertex_count, 4);

    let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
    let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];
    assert_eq!(tri0, ibd[..3]);
    assert_eq!(tri1, ibd[3..]);
}

/// Two tetrahedra far apart: the flex/spatial builders must split or merge
/// them depending on the limits.
const TETRA_VB: [f32; 24] = [
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0, 11.0, 0.0, 0.0,
    10.0, 1.0, 0.0, 10.0, 0.0, 1.0,
];
/// The two tetrahedra as eight triangles, four per tetra.
const TETRA_IB: [u32; 24] = [
    0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2, 4, 5, 6, 4, 6, 7, 4, 7, 5, 5, 7, 6,
];

/// Builds meshlets from the two tetrahedra with a 16-vertex limit and the given
/// triangle bounds and split factor.
fn flex(
    ml: &mut [Meshlet],
    mv: &mut [u32],
    mt: &mut [u8],
    min_triangles: usize,
    max_triangles: usize,
    split_factor: f32,
) -> usize {
    build_meshlets_flex(
        &mut MeshletBuffers {
            meshlets: ml,
            vertices: mv,
            triangles: mt,
        },
        &TETRA_IB,
        &positions(&TETRA_VB, 12),
        &MeshletOptions {
            max_vertices: 16,
            min_triangles,
            max_triangles,
            cone_weight: 0.0,
            split_factor,
        },
    )
}

/// The strict builder splits the tetrahedra by triangle budget; flex merges
/// them at a zero or generous split factor and separates them at a small one.
#[test]
fn meshlets_flex() {
    assert_eq!(build_meshlets_bound(24, 16, 4), 2);

    let mut ml = vec![Meshlet::default(); 2];
    let mut mv = vec![0u32; 2 * 16];
    let mut mt = vec![0u8; 2 * 8 * 3];

    // The regular entry gives one meshlet at maxt=8 and two at maxt=4.
    let pos = positions(&TETRA_VB, 12);
    assert_eq!(
        build_meshlets(
            &mut MeshletBuffers {
                meshlets: &mut ml,
                vertices: &mut mv,
                triangles: &mut mt
            },
            &TETRA_IB,
            &pos,
            16,
            8,
            0.0
        ),
        1
    );
    assert!(ml[0].triangle_count == 8 && ml[0].vertex_count == 8);

    assert_eq!(
        build_meshlets(
            &mut MeshletBuffers {
                meshlets: &mut ml,
                vertices: &mut mv,
                triangles: &mut mt
            },
            &TETRA_IB,
            &pos,
            16,
            4,
            0.0
        ),
        2
    );
    assert!(ml[0].triangle_count == 4 && ml[0].vertex_count == 4);
    assert!(ml[1].triangle_count == 4 && ml[1].vertex_count == 4);

    // Flex with mint=4 maxt=8 merges when split_factor is zero or generous.
    assert_eq!(flex(&mut ml, &mut mv, &mut mt, 4, 8, 0.0), 1);
    assert!(ml[0].triangle_count == 8 && ml[0].vertex_count == 8);

    assert_eq!(flex(&mut ml, &mut mv, &mut mt, 4, 8, 10.0), 1);
    assert!(ml[0].triangle_count == 8 && ml[0].vertex_count == 8);

    // A small split factor separates the two tetrahedra.
    assert_eq!(flex(&mut ml, &mut mv, &mut mt, 4, 8, 1.0), 2);
    assert!(ml[0].triangle_count == 4 && ml[0].vertex_count == 4);
    assert!(ml[1].triangle_count == 4 && ml[1].vertex_count == 4);
}

/// A 15x15 quad grid fills one 256-vertex, 450-triangle meshlet, and optimizing
/// it leaves the local indices in sequential first-use order.
#[test]
fn meshlets_max() {
    // 16x16 grid of vertices, 15x15 grid of quads.
    let mut vb = [0f32; 16 * 16 * 3];
    for y in 0..16 {
        for x in 0..16 {
            vb[(y * 16 + x) * 3] = x as f32;
            vb[(y * 16 + x) * 3 + 1] = y as f32;
        }
    }

    let mut ib = [0u32; 15 * 15 * 2 * 3];
    for y in 0..15u32 {
        for x in 0..15u32 {
            let quad = ((y * 15 + x) * 6) as usize;
            ib[quad] = y * 16 + x;
            ib[quad + 1] = y * 16 + x + 1;
            ib[quad + 2] = (y + 1) * 16 + x;
            ib[quad + 3] = (y + 1) * 16 + x;
            ib[quad + 4] = y * 16 + x + 1;
            ib[quad + 5] = (y + 1) * 16 + x + 1;
        }
    }

    let mut ml = vec![Meshlet::default(); 1];
    let mut mv = vec![0u32; 16 * 16];
    let mut mt = vec![0u8; 15 * 15 * 2 * 3 + 3];

    let count = build_meshlets(
        &mut MeshletBuffers {
            meshlets: &mut ml,
            vertices: &mut mv,
            triangles: &mut mt,
        },
        &ib,
        &positions(&vb, 12),
        256,
        512,
        0.0,
    );
    assert_eq!(count, 1);
    assert_eq!(ml[0].triangle_count, 450);
    assert_eq!(ml[0].vertex_count, 256);

    optimize_meshlet(&mut mv[..256], &mut mt[..450 * 3], 450, 256);

    // Remapped indices must appear in sequential first-use order.
    let mut vmax = -1i32;
    for &t in &mt[..450 * 3] {
        assert!((t as i32) <= vmax + 1);
        vmax = vmax.max(t as i32);
    }
}

/// Local index extraction deduplicates vertices even when two of them collide
/// in the low bits of the lookup cache.
#[test]
fn extract_meshlet() {
    // 15 and 1039 collide in the low 10 bits.
    let indices = [0u32, 7, 15, 1039, 7, 15];

    let mut vertices = [0u32; 4];
    let mut triangles = [0u8; 6];
    let unique = extract_meshlet_indices(&mut vertices, &mut triangles, &indices);
    assert_eq!(unique, 4);

    for i in 0..6 {
        assert_eq!(vertices[triangles[i] as usize], indices[i]);
    }

    assert_eq!(vertices, [0, 7, 15, 1039]);
    assert_eq!(triangles, [0, 1, 2, 3, 1, 2]);
}

/// Builds meshlets from the two tetrahedra with the given vertex and triangle
/// limits.
fn spatial(
    ml: &mut [Meshlet],
    mv: &mut [u32],
    mt: &mut [u8],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
) -> usize {
    build_meshlets_spatial(
        &mut MeshletBuffers {
            meshlets: ml,
            vertices: mv,
            triangles: mt,
        },
        &TETRA_IB,
        &positions(&TETRA_VB, 12),
        max_vertices,
        min_triangles,
        max_triangles,
        0.0,
    )
}

/// The spatial builder splits the tetrahedra by triangle budget, or when the
/// vertex limit cannot hold both.
#[test]
fn meshlets_spatial() {
    assert_eq!(build_meshlets_bound(24, 16, 4), 2);

    let mut ml = vec![Meshlet::default(); 2];
    let mut mv = vec![0u32; 2 * 16];
    let mut mt = vec![0u8; 2 * 8 * 3];

    // Strict limits: one meshlet at maxt=8, two at maxt=4.
    assert_eq!(spatial(&mut ml, &mut mv, &mut mt, 16, 8, 8), 1);
    assert!(ml[0].triangle_count == 8 && ml[0].vertex_count == 8);

    assert_eq!(spatial(&mut ml, &mut mv, &mut mt, 16, 4, 4), 2);
    assert!(ml[0].triangle_count == 4 && ml[0].vertex_count == 4);
    assert!(ml[1].triangle_count == 4 && ml[1].vertex_count == 4);

    // maxv=4 cannot accommodate both tetrahedra in one meshlet.
    assert_eq!(spatial(&mut ml, &mut mv, &mut mt, 4, 4, 8), 2);
    assert!(ml[0].triangle_count == 4 && ml[0].vertex_count == 4);
    assert!(ml[1].triangle_count == 4 && ml[1].vertex_count == 4);
}

/// A degenerate fan with exponentially growing extents forces deep BVH
/// recursion, and every triangle still lands in a meshlet.
#[test]
fn meshlets_spatial_deep() {
    const N: usize = 400;

    let mut vb = vec![0f32; (N + 1) * 3];
    let mut ib = vec![0u32; N * 3];

    for i in 0..N {
        let v = 1.2f32.powf(i as f32);
        vb[(i + 1) * 3] = v;
        vb[(i + 1) * 3 + 1] = v;
        vb[(i + 1) * 3 + 2] = v;

        ib[i * 3] = 0;
        ib[i * 3 + 1] = (i + 1) as u32;
        ib[i * 3 + 2] = (i + 1) as u32;
    }

    let max_meshlets = build_meshlets_bound(N * 3, 4, 4);
    let mut ml = vec![Meshlet::default(); max_meshlets];
    let mut mv = vec![0u32; N * 3];
    let mut mt = vec![0u8; N * 3];

    let result = build_meshlets_spatial(
        &mut MeshletBuffers {
            meshlets: &mut ml,
            vertices: &mut mv,
            triangles: &mut mt,
        },
        &ib,
        &positions(&vb, 12),
        4,
        4,
        4,
        0.0,
    );
    assert_eq!(result, N);
}
