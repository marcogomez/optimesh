//! Index generation tests: duplicate-triangle filtering (single and
//! multi-stream keys), adjacency and tessellation patch buffers, and provoking
//! vertex assignment.

use optimesh::indexgenerator::{
    filter_index_buffer, filter_index_buffer_multi, generate_adjacency_index_buffer,
    generate_provoking_index_buffer, generate_tessellation_index_buffer, Stream,
};

/// filter_index_buffer and filter_index_buffer_multi drop exact-duplicate and
/// degenerate triangles while keeping an opposite-winding one; widening the
/// vertex key from a 4-byte prefix to prefix-plus-suffix stops two vertices
/// welding, so a triangle that was a duplicate under the prefix key survives.
#[test]
fn filter_triangles() {
    // v0/v3 share prefix and suffix; v0/v4 share only the prefix.
    let vb: [u32; 15] = [1, 0, 10, 2, 0, 20, 3, 0, 30, 1, 1, 10, 1, 1, 99];
    let vb_bytes: Vec<u8> = vb.iter().flat_map(|v| v.to_le_bytes()).collect();

    let ib: [u32; 15] = [
        0, 1, 2, // kept
        3, 1, 2, // duplicate of (0, 1, 2)
        4, 1, 2, // duplicate prefix
        2, 1, 0, // opposite winding of (0, 1, 2)
        0, 4, 1, // degenerate prefix
    ];

    // Prefix only: the vertex key is the first 4 bytes.
    let mut sib = [0u32; 15];
    let slen = filter_index_buffer(&mut sib, &ib, &vb_bytes, 5, 4, 12);

    let expected_s: [u32; 6] = [0, 1, 2, 2, 1, 0];
    assert_eq!(slen, expected_s.len());
    assert_eq!(sib[..slen], expected_s);

    // Prefix + suffix: the key is the first and last 4 bytes.
    let streams = [
        Stream {
            data: &vb_bytes,
            size: 4,
            stride: 12,
        },
        Stream {
            data: &vb_bytes[8..],
            size: 4,
            stride: 12,
        },
    ];

    let mut mib = [0u32; 15];
    let mlen = filter_index_buffer_multi(&mut mib, &ib, 5, &streams);

    let expected_m: [u32; 12] = [0, 1, 2, 4, 1, 2, 2, 1, 0, 0, 4, 1];
    assert_eq!(mlen, expected_m.len());
    assert_eq!(mib[..mlen], expected_m);
}

// 0 1/4
// 2/5 3
const PATCH_VB: [f32; 18] = [
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
];
const PATCH_IB: [u32; 6] = [0, 1, 2, 5, 4, 3];

/// generate_adjacency_index_buffer emits six indices per triangle: for the
/// interior edge shared by two position-welded triangles it fills in the
/// neighbor's opposite corner, and every boundary edge falls back to its own
/// start vertex.
#[test]
fn adjacency() {
    let mut adjib = [0u32; 12];
    generate_adjacency_index_buffer(&mut adjib, &PATCH_IB, &PATCH_VB, 6, 12);

    let expected: [u32; 12] = [
        // patch 0
        0, 0, 1, 3, 2, 2, // patch 1
        5, 0, 4, 4, 3, 3,
    ];
    assert_eq!(adjib, expected);
}

/// generate_tessellation_index_buffer emits a twelve-index control patch per
/// triangle: the three corners, the three neighbor edges (the shared interior
/// edge resolving to the adjoining triangle's directed edge, boundary edges to
/// their own endpoints), and the three position-welded dominant corner ids.
#[test]
fn tessellation() {
    let mut tessib = [0u32; 24];
    generate_tessellation_index_buffer(&mut tessib, &PATCH_IB, &PATCH_VB, 6, 12);

    let expected: [u32; 24] = [
        // patch 0
        0, 1, 2, 0, 1, 4, 5, 2, 0, 0, 1, 2, // patch 1
        5, 4, 3, 2, 1, 4, 3, 3, 5, 2, 1, 3,
    ];
    assert_eq!(tessib, expected);
}

/// generate_provoking_index_buffer gives each triangle a distinct first
/// (provoking) vertex, preferring an unseen least-valence corner; this
/// five-triangle mesh needs no vertex cloned, so it returns the original
/// six-vertex count alongside the rewritten indices and the reorder table.
#[test]
fn provoking() {
    // 0 1 2
    // 3 4 5
    let ib: [u32; 15] = [0, 1, 3, 3, 1, 4, 1, 2, 4, 4, 2, 5, 0, 2, 4];

    let mut pib = [0u32; 15];
    // The reorder table is bounded by vertex count + triangle count.
    let mut pre = [0u32; 6 + 5];
    let res = generate_provoking_index_buffer(&mut pib, &mut pre, &ib, 6);

    let expected_ib: [u32; 15] = [0, 5, 1, 1, 4, 0, 2, 4, 1, 3, 4, 2, 4, 5, 2];
    let expected_re: [u32; 6] = [3, 1, 2, 5, 4, 0];

    assert_eq!(res, 6);
    assert_eq!(pib, expected_ib);
    assert_eq!(pre[..6], expected_re);
}
