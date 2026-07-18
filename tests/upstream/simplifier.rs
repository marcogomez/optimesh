//! Simplifier tests: collapse selection, topology and border restrictions,
//! locks, seams, sparsity, pruning, absolute error, and the in-place updating
//! variant.

use optimesh::simplifier::{
    simplify, simplify_points, simplify_prune, simplify_scale, simplify_sloppy,
    simplify_with_attributes, simplify_with_update, Attributes, AttributesMut, SimplifyTarget,
    VertexData, VertexDataMut, SIMPLIFY_ERROR_ABSOLUTE, SIMPLIFY_LOCK_BORDER, SIMPLIFY_PRUNE,
    SIMPLIFY_SPARSE,
};

/// Wraps a packed position array as [`VertexData`], deriving the vertex count
/// from the byte length (`positions.len() * 4`) and the byte stride.
fn vertices(positions: &[f32], stride: usize) -> VertexData<'_> {
    VertexData {
        positions,
        count: positions.len() * 4 / stride,
        stride,
    }
}

/// Builds a [`SimplifyTarget`] from a target index count, error bound, and
/// option flags.
fn target(count: usize, error: f32, options: u32) -> SimplifyTarget {
    SimplifyTarget {
        target_index_count: count,
        target_error: error,
        options,
    }
}

/// Runs the plain simplifier and returns (surviving indices, error).
fn run_simplify(
    ib: &[u32],
    vb: &[f32],
    stride: usize,
    target_count: usize,
    target_error: f32,
    options: u32,
) -> (Vec<u32>, f32) {
    let mut result = vec![0u32; ib.len()];
    let (count, error) = simplify(
        &mut result,
        ib,
        &vertices(vb, stride),
        &target(target_count, target_error, options),
    );
    result.truncate(count);
    (result, error)
}

// 0
// 1 2
// 3 4 5
const PYRAMID_IB: [u32; 12] = [0, 2, 1, 1, 2, 3, 3, 2, 4, 2, 5, 4];
const PYRAMID_VB: [f32; 18] = [
    0.0, 4.0, 0.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0,
];

/// The pyramid collapses to a single corner triangle with negligible error.
#[test]
fn simplify_basic() {
    let (result, error) = run_simplify(&PYRAMID_IB, &PYRAMID_VB, 12, 3, 1e-2, 0);
    assert!(error < 1e-4);
    assert_eq!(result, [0, 5, 3]);
}

/// Meshes that cannot collapse under the error, topology, and border
/// restrictions are returned with their full index count.
#[test]
fn simplify_stuck() {
    // A tetrahedron cannot be simplified under the collapse error restriction.
    let vb1 = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let ib1 = [0u32, 1, 2, 0, 2, 3, 0, 3, 1, 2, 1, 3];
    assert_eq!(run_simplify(&ib1, &vb1, 12, 6, 1e-3, 0).0.len(), 12);

    // A 5-vertex strip whose middle triangle has flipped winding cannot be
    // simplified due to the topology restriction.
    let vb2 = [
        0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.5, 1.0, 0.0, 1.5, 1.0, 0.0,
    ];
    let ib2 = [0u32, 1, 3, 3, 1, 4, 1, 2, 4];
    let ib3 = [0u32, 1, 3, 1, 3, 4, 1, 2, 4];
    assert_eq!(run_simplify(&ib2, &vb2, 12, 6, 1e-3, 0).0.len(), 6);
    assert_eq!(run_simplify(&ib3, &vb2, 12, 6, 1e-3, 0).0.len(), 9);

    // Quads with locked corners cannot be simplified due to border
    // error-induced restrictions.
    let vb4 = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let ib4 = [0u32, 1, 3, 0, 3, 2];
    assert_eq!(run_simplify(&ib4, &vb4, 12, 3, 1e-3, 0).0.len(), 6);

    let vb5 = [
        0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0,
    ];
    let ib5 = [0u32, 1, 4, 0, 3, 2];
    assert_eq!(run_simplify(&ib5, &vb5, 12, 3, 1e-3, 0).0.len(), 6);
}

/// The sloppy simplifier yields zero triangles when the target is zero or
/// every triangle is degenerate.
#[test]
fn simplify_sloppy_stuck() {
    let vb = [0f32; 9];
    let ib = [0u32, 1, 2, 0, 1, 2];

    // Target of zero triangles resolves to zero immediately.
    let (count, _) = simplify_sloppy(&mut [], &ib[..3], &vertices(&vb, 12), None, 0, 0.0);
    assert_eq!(count, 0);

    // All triangles degenerate also resolves to zero.
    let (count, _) = simplify_sloppy(&mut [], &ib, &vertices(&vb, 12), None, 6, 0.0);
    assert_eq!(count, 0);
}

/// Locking the spine vertices keeps the sloppy simplifier from collapsing the
/// two spine triangles.
#[test]
fn simplify_sloppy_locks() {
    // Locking the spine keeps both spine triangles.
    let locks = [1u8, 0, 1, 0, 0, 1];
    let expected = [0u32, 2, 1, 1, 2, 5];

    let mut result = vec![0u32; PYRAMID_IB.len()];
    let (count, error) = simplify_sloppy(
        &mut result,
        &PYRAMID_IB,
        &vertices(&PYRAMID_VB, 12),
        Some(&locks),
        3,
        1.0,
    );
    assert_eq!(count, 6);
    assert_eq!(error, 0.0);
    assert_eq!(result[..6], expected);
}

/// simplify_points yields zero when the target point count is zero.
#[test]
fn simplify_points_stuck() {
    let vb = [0f32; 9];

    // Target of zero points resolves to zero immediately.
    assert_eq!(
        simplify_points(&mut [], &vertices(&vb, 12), None, 0.0, 0),
        0
    );
}

/// A collapse that would flip a triangle is rejected, so only the one valid
/// non-flip collapse is taken.
#[test]
fn simplify_flip() {
    // Constructed so only one valid non-flip collapse remains (7 -> 0); if
    // flips were allowed, a different collapse would be picked.
    let vb: [f32; 27] = [
        1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -0.2, -0.2, 1.0, 0.2, -0.2, 1.0, -0.2,
        0.2, 1.0, 0.2, 0.2, 1.0, 0.5, -0.5, 1.0, -1.0, 0.0,
    ];
    let ib: [u32; 30] = [
        7, 4, 3, 1, 2, 5, 7, 1, 6, 7, 8, 0, 7, 6, 4, 8, 5, 2, 8, 7, 3, 8, 3, 5, 5, 6, 1, 7, 0, 1,
    ];
    let expected: [u32; 24] = [
        0, 4, 3, 1, 2, 5, 0, 1, 6, 0, 6, 4, 8, 5, 2, 8, 0, 3, 8, 3, 5, 5, 6, 1,
    ];

    let (result, _) = run_simplify(&ib, &vb, 12, 3, 1e-3, 0);
    assert_eq!(result, expected);
}

/// simplify_scale returns the largest extent of the position bounding box.
#[test]
fn simplify_scale_matches() {
    let vb = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0];
    assert_eq!(simplify_scale(&vb, 4, 12), 3.0);
}

/// Degenerate triangles that fabricate a reverse edge still let the rest of the
/// mesh simplify to the expected result.
#[test]
fn simplify_degenerate() {
    let vb: [f32; 18] = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0,
    ];

    // 0 1 2
    // 3 5
    // 4
    let ib: [u32; 18] = [
        0, 1, 3, 3, 1, 5, 1, 2, 5, 3, 5, 4,
        // These two degenerate triangles create a fake reverse edge, which
        // breaks border classification.
        1, 0, 1, 0, 3, 0,
    ];
    let expected: [u32; 6] = [0, 1, 4, 4, 1, 2];

    let (result, _) = run_simplify(&ib, &vb, 12, 3, 1e-3, 0);
    assert_eq!(result, expected);
}

/// A 3x3 grid mesh used by the border-lock tests.
const GRID3_VB: [f32; 27] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, 0.0, 2.0,
    0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0,
];
const GRID3_IB: [u32; 24] = [
    0, 1, 3, 3, 1, 4, 1, 2, 4, 4, 2, 5, 3, 4, 6, 6, 4, 7, 4, 5, 7, 7, 5, 8,
];
const GRID3_EXPECTED: [u32; 18] = [0, 1, 3, 1, 2, 3, 3, 2, 5, 6, 3, 7, 3, 5, 7, 7, 5, 8];

/// With border locking, only the interior of the grid collapses and the
/// perimeter is preserved.
#[test]
fn simplify_lock_border() {
    let (result, _) = run_simplify(&GRID3_IB, &GRID3_VB, 12, 3, 1e-3, SIMPLIFY_LOCK_BORDER);
    assert_eq!(result, GRID3_EXPECTED);
}

/// Attribute-aware simplification preserves the color gradient boundary, with
/// and without the green channel weighted.
#[test]
fn simplify_attr() {
    for skip_g in [false, true] {
        // First four rows are a yellow gradient, next four a blue gradient.
        let mut vb = [[0f32; 6]; 8 * 3];
        for y in 0..8 {
            let (r, g, b) = if y < 4 {
                (0.8 + y as f32 * 0.05, 0.8 + y as f32 * 0.05, 0.0)
            } else {
                (0.0, 0.0, 0.8 + (7 - y) as f32 * 0.05)
            };
            for x in 0..3 {
                vb[y * 3 + x] = [
                    x as f32,
                    y as f32,
                    0.03 * x as f32
                        + 0.03 * (y % 2) as f32
                        + if x == 2 && y == 7 { 0.03 } else { 0.0 },
                    r,
                    g,
                    b,
                ];
            }
        }
        let flat: Vec<f32> = vb.iter().flatten().copied().collect();

        let mut ib = [0u32; 7 * 2 * 6];
        for y in 0..7u32 {
            for x in 0..2u32 {
                let quad = ((y * 2 + x) * 6) as usize;
                ib[quad] = y * 3 + x;
                ib[quad + 1] = y * 3 + x + 1;
                ib[quad + 2] = (y + 1) * 3 + x;
                ib[quad + 3] = (y + 1) * 3 + x;
                ib[quad + 4] = y * 3 + x + 1;
                ib[quad + 5] = (y + 1) * 3 + x + 1;
            }
        }

        let attr_weights = [0.5f32, if skip_g { 0.0 } else { 0.5 }, 0.5];

        // *0  1   *2
        //  3  4    5
        //  6  7    8
        // *9  10 *11
        // *12 13 *14
        //  15 16  17
        //  18 19  20
        // *21 22 *23
        let expected: [u32; 18] = [
            0, 2, 11, 0, 11, 9, 9, 11, 12, 12, 11, 14, 12, 14, 23, 12, 23, 21,
        ];

        let data = VertexData {
            positions: &flat,
            count: 24,
            stride: 24,
        };
        let attributes = Attributes {
            data: &flat[3..],
            stride: 24,
            weights: &attr_weights,
            count: 3,
        };

        let mut result = vec![0u32; ib.len()];
        let (count, _) = simplify_with_attributes(
            &mut result,
            &ib,
            &data,
            &attributes,
            None,
            &target(6 * 3, 1e-2, 0),
        );
        assert_eq!(count, 18, "skip_g={skip_g}");
        assert_eq!(result[..18], expected, "skip_g={skip_g}");
    }
}

/// Runs the attribute simplifier with no attribute channels and an optional
/// lock array, returning only the surviving index count.
fn attr_lock_run(
    ib: &[u32],
    vb: &[f32],
    lock: Option<&[u8]>,
    target_count: usize,
    error: f32,
) -> usize {
    let mut result = vec![0u32; ib.len()];
    let data = vertices(vb, 12);
    let attributes = Attributes {
        data: &[],
        stride: 0,
        weights: &[],
        count: 0,
    };
    let (count, _) = simplify_with_attributes(
        &mut result,
        ib,
        &data,
        &attributes,
        lock,
        &target(target_count, error, 0),
    );
    count
}

/// A per-vertex lock array that pins all but the center vertex reproduces the
/// border-lock result.
#[test]
fn simplify_lock_flags() {
    let lock = [1u8, 1, 1, 1, 0, 1, 1, 1, 1];

    let mut result = vec![0u32; GRID3_IB.len()];
    let data = vertices(&GRID3_VB, 12);
    let attributes = Attributes {
        data: &[],
        stride: 0,
        weights: &[],
        count: 0,
    };
    let (count, _) = simplify_with_attributes(
        &mut result,
        &GRID3_IB,
        &data,
        &attributes,
        Some(&lock),
        &target(3, 1e-3, 0),
    );
    assert_eq!(count, 18);
    assert_eq!(result[..18], GRID3_EXPECTED);
}

/// Lock placement around a seam controls how much of a two-sided mesh
/// collapses, spanning everything down to nothing as the locks tighten.
#[test]
fn simplify_lock_flags_seam() {
    let vb: [f32; 36] = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0,
    ];

    let lock0 = [1u8, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1];
    let lock1 = [1u8, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1];
    let lock2 = [1u8, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1];
    let lock3 = [1u8, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1];

    // 0 1-2 3
    // 4 5-6 7
    // 8 9-10 11
    let ib: [u32; 24] = [
        0, 1, 4, 4, 1, 5, 4, 5, 8, 8, 5, 9, 2, 3, 6, 6, 3, 7, 6, 7, 10, 10, 7, 11,
    ];

    // No locks: everything collapses (the seam vertices anchor the rest).
    assert_eq!(attr_lock_run(&ib, &vb, None, 0, 1.0), 0);
    // Corners locked: two quads remain.
    assert_eq!(attr_lock_run(&ib, &vb, Some(&lock0), 0, 1.0), 12);
    // Both sides locked: only the seam spine collapses.
    assert_eq!(attr_lock_run(&ib, &vb, Some(&lock1), 0, 1.0), 18);
    // Seam spine locked (either side of it): nothing collapses.
    assert_eq!(attr_lock_run(&ib, &vb, Some(&lock2), 0, 1.0), 24);
    assert_eq!(attr_lock_run(&ib, &vb, Some(&lock3), 0, 1.0), 24);
}

/// Sparse simplification over a small index subset: a geometry crease and an
/// attribute crease steer the collapses in opposite directions.
#[test]
fn simplify_sparse() {
    let vb: [f32; 27] = [
        0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 2.0, 100.0, 1.0, 0.0, 0.1, 1.0, 1.0, 0.1, 1.0, 2.0,
        0.1, 2.0, 0.0, 100.0, 2.0, 1.0, 0.0, 2.0, 2.0, 100.0,
    ];
    let vba: [f32; 9] = [100.0, 0.5, 100.0, 0.5, 0.5, 0.0, 100.0, 0.5, 100.0];
    let aw = [0.5f32];
    let lock = [8u8, 1, 8, 1, 0, 1, 8, 1, 8];

    //   1
    // 3 4 5
    //   7
    let ib: [u32; 12] = [3, 1, 4, 1, 5, 4, 3, 4, 7, 4, 5, 7];

    // The elevated Z of 3-4-5 guides geometry-only collapses.
    let expected: [u32; 6] = [1, 5, 3, 3, 5, 7];
    let (result, _) = run_simplify(&ib, &vb, 12, 6, 1e-3, SIMPLIFY_SPARSE);
    assert_eq!(result, expected);

    // The attribute crease at 1-4-7 guides collapses the opposite way.
    let expecteda: [u32; 6] = [3, 1, 7, 1, 5, 7];
    let data = vertices(&vb, 12);
    let attributes = Attributes {
        data: &vba,
        stride: 4,
        weights: &aw,
        count: 1,
    };
    let mut result = vec![0u32; ib.len()];
    let (count, _) = simplify_with_attributes(
        &mut result,
        &ib,
        &data,
        &attributes,
        Some(&lock),
        &target(6, 1e-1, SIMPLIFY_SPARSE),
    );
    assert_eq!(count, 6);
    assert_eq!(result[..6], expecteda);
}

/// With absolute error reporting the returned error is in world units rather
/// than normalized by the mesh scale.
#[test]
fn simplify_error_absolute() {
    let vb: [f32; 27] = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0,
        2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0,
    ];

    let (result, error) = run_simplify(
        &GRID3_IB,
        &vb,
        12,
        18,
        2.0,
        SIMPLIFY_LOCK_BORDER | SIMPLIFY_ERROR_ABSOLUTE,
    );
    assert_eq!(result.len(), 18);
    assert!((error - 0.85).abs() < 0.01);
}

/// A height seam locks its vertices and the reported error reflects the height
/// gap; a constant attribute across the seam gives the same collapse and error.
#[test]
fn simplify_seam() {
    // xyz + attr per vertex.
    let vb: [f32; 64] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 1.0, 0.3, 0.0, 1.0, 1.0, 0.3, 1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0,
        2.0, 1.0, 0.1, 0.0, 2.0, 1.0, 0.1, 1.0, 2.0, 2.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 3.0, 1.0,
        0.0, 0.0, 3.0, 1.0, 0.0, 1.0, 3.0, 2.0, 0.0, 1.0,
    ];

    // 0   1-2   3
    // 4   5-6   7
    // 8   9-10 11
    // 12 13-14 15
    let ib: [u32; 36] = [
        0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7, 4, 5, 8, 8, 5, 9, 6, 7, 10, 10, 7, 11, 8, 9, 12, 12, 9,
        13, 10, 11, 14, 14, 11, 15,
    ];

    // Vertices 1-2 and 13-14 are locked (seam + border).
    let expected: [u32; 12] = [0, 1, 13, 2, 3, 14, 0, 13, 12, 14, 3, 15];

    let (result, error) = run_simplify(&ib, &vb, 16, 12, 1.0, 0);
    assert_eq!(result, expected);
    // Not zero: the seam vertices differ in height.
    assert!((error - 0.1).abs() < 0.01);

    let aw = [1.0f32];
    let data = vertices(&vb, 16);
    let attributes = Attributes {
        data: &vb[3..],
        stride: 16,
        weights: &aw,
        count: 1,
    };
    let mut result = vec![0u32; ib.len()];
    let (count, error) = simplify_with_attributes(
        &mut result,
        &ib,
        &data,
        &attributes,
        None,
        &target(12, 2.0, 0),
    );
    assert_eq!(count, 12);
    assert_eq!(result[..12], expected);
    // Same error: the attribute is constant on either side of the seam.
    assert!((error - 0.1).abs() < 0.01);
}

/// An attribute-only difference must not be treated as a geometric seam, so
/// the mesh stays uncollapsed.
#[test]
fn simplify_seam_fake() {
    // Attribute-only differences must not create a real seam.
    let vb: [f32; 16] = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0,
    ];
    let ib: [u32; 6] = [0, 1, 2, 2, 1, 3];

    assert_eq!(run_simplify(&ib, &vb, 16, 0, 1.0, 0).0.len(), 6);
}

/// Attribute-weighted simplification with border locking keeps the seam and
/// border vertices and reports the attribute-driven error.
#[test]
fn simplify_seam_attr() {
    let vb: [f32; 48] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 4.0, 0.0, 0.0, 2.0,
        4.0, 1.0, 0.0, 2.0, 4.0, 1.0, 0.0, 2.0, 4.0, 2.0, 0.0, 2.0,
    ];

    // 0   1-2   3
    // 4   5-6   7
    // 8   9-10 11
    let ib: [u32; 24] = [
        0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7, 4, 5, 8, 8, 5, 9, 6, 7, 10, 10, 7, 11,
    ];

    // Vertices 1-2 and 9-10 are locked (seam + border).
    let expected: [u32; 18] = [0, 1, 4, 2, 3, 7, 4, 1, 8, 8, 1, 9, 2, 7, 10, 10, 7, 11];

    let aw = [1.0f32];
    let data = vertices(&vb, 16);
    let attributes = Attributes {
        data: &vb[3..],
        stride: 16,
        weights: &aw,
        count: 1,
    };
    let mut result = vec![0u32; ib.len()];
    let (count, error) = simplify_with_attributes(
        &mut result,
        &ib,
        &data,
        &attributes,
        None,
        &target(12, 2.0, SIMPLIFY_LOCK_BORDER),
    );
    assert_eq!(count, 18);
    assert_eq!(result[..18], expected);
    assert!((error - 0.35).abs() < 0.01);
}

/// The internal debug flag tags each surviving index with its vertex-kind
/// classification in the high bits.
#[test]
fn simplify_debug() {
    // The internal debug flag tags result indices with their vertex kind.
    const SIMPLIFY_INTERNAL_DEBUG: u32 = 1 << 30;

    let expected: [u32; 3] = [9 << 28, 5 | (9 << 28), 3 | (9 << 28)];

    let (result, error) = run_simplify(
        &PYRAMID_IB,
        &PYRAMID_VB,
        12,
        3,
        1e-2,
        SIMPLIFY_INTERNAL_DEBUG,
    );
    assert!(error < 1e-4);
    assert_eq!(result, expected);
}

/// The prune option drops disconnected components during simplification, and
/// still works when run over a sparse index subset.
#[test]
fn simplify_prune_option() {
    let ib: [u32; 15] = [3, 2, 4, 0, 2, 1, 1, 2, 3, 2, 5, 4, 6, 7, 8];
    let vb: [f32; 27] = [
        0.0, 4.0, 0.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let expected: [u32; 3] = [0, 5, 3];

    let (result, error) = run_simplify(&ib, &vb, 12, 3, 1e-2, SIMPLIFY_PRUNE);
    assert!(error < 1e-4);
    assert_eq!(result, expected);

    // Prune on a small subset, with and without sparsity, exercises the
    // component code on sparse subsets.
    let (result, _) = run_simplify(&expected, &vb, 12, 3, 1e-2, SIMPLIFY_PRUNE);
    assert_eq!(result.len(), 3);
    let (result, _) = run_simplify(
        &expected,
        &vb,
        12,
        3,
        1e-2,
        SIMPLIFY_PRUNE | SIMPLIFY_SPARSE,
    );
    assert_eq!(result, expected);
}

const PRUNE_IB: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
const PRUNE_VB: [f32; 27] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 0.0, 1.0, 0.0,
    0.0, 2.0, 0.0, 4.0, 2.0, 4.0, 0.0, 2.0,
];

/// Border-locked pruning removes the smaller floating components and keeps the
/// largest triangle.
#[test]
fn simplify_prune_cleanup() {
    let (result, error) = run_simplify(
        &PRUNE_IB,
        &PRUNE_VB,
        12,
        3,
        1.0,
        SIMPLIFY_LOCK_BORDER | SIMPLIFY_PRUNE,
    );
    assert!((error - 0.37).abs() < 0.01);
    assert_eq!(result, [6, 7, 8]);
}

/// simplify_prune drops components below the size threshold without otherwise
/// simplifying, keeping the largest triangle.
#[test]
fn simplify_prune_func() {
    let mut result = vec![0u32; PRUNE_IB.len()];
    let count = simplify_prune(&mut result, &PRUNE_IB, &vertices(&PRUNE_VB, 12), 0.5);
    assert_eq!(count, 3);
    assert_eq!(result[..3], [6, 7, 8]);
}

const UPDATE_VB: [f32; 20] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.9, 0.2, 0.1, 0.2, 1.1, 0.2, 0.1,
    0.1,
];

//     1
//    3 4
// 0       2
const UPDATE_IB: [u32; 15] = [0, 1, 3, 3, 1, 4, 4, 1, 2, 0, 3, 2, 3, 4, 2];
const UPDATE_EXPECTED: [u32; 9] = [0, 1, 3, 3, 1, 2, 0, 3, 2];

/// Runs the in-place updating simplifier on the fixed update mesh, returning
/// the surviving indices and the rewritten position array (with the solved
/// attribute folded into each vertex's fourth slot).
fn run_update(lock: Option<&[u8]>, options: u32) -> (Vec<u32>, Vec<f32>) {
    let mut ib = UPDATE_IB.to_vec();
    let mut positions = UPDATE_VB.to_vec();
    let mut attr = UPDATE_VB.to_vec();
    let weights = [1.0f32];

    let count = {
        let mut data = VertexDataMut {
            positions: &mut positions,
            count: 5,
            stride: 16,
        };
        let mut attributes = AttributesMut {
            data: &mut attr[3..],
            stride: 16,
            weights: &weights,
            count: 1,
        };
        let (count, _) = simplify_with_update(
            &mut ib,
            &mut data,
            &mut attributes,
            lock,
            &target(9, 1.0, options),
        );
        count
    };
    ib.truncate(count);

    // Copy the solved attribute channel back into each vertex's fourth position
    // slot, the layout the assertions below read.
    for v in 0..5 {
        positions[v * 4 + 3] = attr[3 + v * 4];
    }
    (ib, positions)
}

/// The updating simplifier rewrites surviving positions in place: border
/// vertices barely move and the surviving center vertex is re-solved.
#[test]
fn simplify_update() {
    let (ib, vb) = run_update(None, 0);
    assert_eq!(ib, UPDATE_EXPECTED);

    // Border vertices may only drift within float tolerance.
    for v in 0..3 {
        assert!(vb[v * 4 + 3].abs() < 1e-6);
    }

    // The surviving center vertex was re-solved.
    assert!((vb[3 * 4] - 0.88).abs() < 1e-2);
    assert!((vb[3 * 4 + 1] - 0.19).abs() < 1e-2);
    assert!((vb[3 * 4 + 2] - 0.11).abs() < 1e-2);
    assert!((vb[3 * 4 + 3] - 0.18).abs() < 1e-2);
}

/// Locking the center vertex makes the updating simplifier keep its exact
/// original position and attribute, with and without sparsity.
#[test]
fn simplify_update_locked() {
    for options in [0, SIMPLIFY_SPARSE] {
        let lock = [0u8, 0, 0, 1, 0];
        let (ib, vb) = run_update(Some(&lock), options);
        assert_eq!(ib, UPDATE_EXPECTED);

        for v in 0..3 {
            assert!(vb[v * 4 + 3].abs() < 1e-6);
        }

        // Locking keeps the exact original values.
        assert_eq!(vb[3 * 4], 0.9);
        assert_eq!(vb[3 * 4 + 1], 0.2);
        assert_eq!(vb[3 * 4 + 2], 0.1);
        assert_eq!(vb[3 * 4 + 3], 0.2);
    }
}
