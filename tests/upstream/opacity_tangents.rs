//! Opacity micromap tests (measure/rasterize/compact over a circular alpha
//! texture) and tangent generation tests.

use optimesh::opacitymap::{
    opacity_map_compact, opacity_map_entry_size, opacity_map_measure, opacity_map_rasterize,
    MeasureOptions, Texture,
};
use optimesh::quantization::quantize_unorm;
use optimesh::tangentspace::{generate_tangents, VertexStream, TANGENT_COMPATIBLE};

const TEXTURE_SIZE: u32 = 32;

/// A circular alpha blob: opaque inside radius 10, transparent outside.
fn circle_texture() -> Vec<u8> {
    let center = TEXTURE_SIZE as f32 * 0.5;
    let radius = 10.0f32;

    let mut texture = vec![0u8; (TEXTURE_SIZE * TEXTURE_SIZE) as usize];
    for y in 0..TEXTURE_SIZE {
        for x in 0..TEXTURE_SIZE {
            let dx = x as f32 + 0.5 - center;
            let dy = y as f32 + 0.5 - center;
            let dc = radius - (dx * dx + dy * dy).sqrt();
            texture[(y * TEXTURE_SIZE + x) as usize] = quantize_unorm(dc + 0.5, 8) as u8;
        }
    }
    texture
}

/// Wraps a raw alpha byte slice as a [`Texture`] with the fixed 32x32 test
/// dimensions, unit stride, and one byte per row.
fn texture_view(data: &[u8]) -> Texture<'_> {
    Texture {
        data,
        stride: 1,
        pitch: TEXTURE_SIZE as usize,
        width: TEXTURE_SIZE,
        height: TEXTURE_SIZE,
    }
}

/// Runs the measure, rasterize, and compact pipeline over a circular alpha
/// texture, checking the chosen per-triangle levels, that identical triangles
/// (even the oppositely wound center pair) collapse to one compacted entry, and
/// that the 2-state opacity histogram folds into the 4-state pairs.
#[test]
fn opacity_map() {
    const TRIANGLE_COUNT: usize = 6;

    let indices: [u32; TRIANGLE_COUNT * 3] = [
        // Four corner triangles.
        0, 4, 7, 1, 5, 4, 2, 6, 5, 3, 7, 6,
        // Two center triangles (2x larger); the first is flipped from its
        // correct orientation to produce the same OMM, testing compaction.
        4, 6, 5, 4, 6, 7,
    ];

    let uvs: [f32; 16] = [
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.5,
    ];

    let texture = circle_texture();

    let mut histogram = [[0i64; 4]; 2];

    for (k, states) in [2i32, 4].into_iter().enumerate() {
        let mut levels = [0u8; TRIANGLE_COUNT];
        let mut sources = [0u32; TRIANGLE_COUNT];
        let mut omm_indices = [0i32; TRIANGLE_COUNT];

        let options = MeasureOptions {
            texture_width: TEXTURE_SIZE,
            texture_height: TEXTURE_SIZE,
            max_level: 4,
            target_edge: 2.5,
        };
        let omm_count = opacity_map_measure(
            &mut levels,
            &mut sources,
            &mut omm_indices,
            &indices,
            &uvs,
            8,
            &options,
        );
        assert!(omm_count <= TRIANGLE_COUNT);

        // Expected levels depend on the test data (implementation-specific).
        assert_eq!(levels[..4], [2, 2, 2, 2]);
        assert_eq!(levels[4..6], [3, 3]);

        let mut offsets = vec![0u32; omm_count];
        let mut data_size = 0usize;
        for i in 0..omm_count {
            offsets[i] = data_size as u32;
            data_size += opacity_map_entry_size(levels[i] as i32, states);
        }

        let mut data = vec![0u8; data_size];

        for i in 0..omm_count {
            let tri = sources[i] as usize;
            assert!(tri < TRIANGLE_COUNT);

            let uv = |corner: usize| {
                let v = indices[tri * 3 + corner] as usize;
                [uvs[v * 2], uvs[v * 2 + 1]]
            };

            let entry = opacity_map_entry_size(levels[i] as i32, states);
            opacity_map_rasterize(
                &mut data[offsets[i] as usize..offsets[i] as usize + entry],
                levels[i] as i32,
                states,
                uv(0),
                uv(1),
                uv(2),
                &texture_view(&texture),
            );

            let micro_triangle_count = 1usize << (levels[i] * 2);
            for j in 0..micro_triangle_count {
                let byte = data[offsets[i] as usize + (j >> if states == 2 { 3 } else { 2 })];
                let state = (byte >> if states == 2 { j & 7 } else { (j & 3) * 2 })
                    & (states as usize - 1) as u8;
                histogram[k][state as usize] += 1;
            }
        }

        // Compaction dedups identical OMMs and assigns special indices.
        let compact_count = opacity_map_compact(
            &mut data,
            &mut levels,
            &mut offsets,
            omm_count,
            &mut omm_indices,
            TRIANGLE_COUNT,
            states,
        );
        assert!(compact_count <= omm_count);

        for &omm in &omm_indices {
            assert!(omm < 0 || (omm as usize) < compact_count);
        }

        // Only the 3-level OMMs survive; corners resolve to special indices,
        // and the two center triangles share one OMM despite opposite
        // orientations.
        assert_eq!(levels[..2], [3, 3]);
        assert_eq!(omm_indices[..4], [-1, -1, -1, -1]);
        assert_eq!(compact_count, 1);
        assert_eq!(omm_indices[4..6], [0, 0]);
    }

    // The 2-state histogram folds into pairs of the 4-state histogram.
    assert_eq!(histogram[0][0], histogram[1][0] + histogram[1][2]);
    assert_eq!(histogram[0][1], histogram[1][1] + histogram[1][3]);

    let opaque = histogram[0][1] as f32 / (histogram[0][0] + histogram[0][1]) as f32;
    let known = (histogram[1][0] + histogram[1][1]) as f32
        / (histogram[1][0] + histogram[1][1] + histogram[1][2] + histogram[1][3]) as f32;

    assert!((opaque - 0.36).abs() < 1e-2);
    assert!((known - 0.76).abs() < 1e-2);
}

/// Rasterizes single level-0 micro triangles at known spots on the circular
/// texture and checks the resulting 4-state codes (transparent,
/// unknown-transparent, unknown-opaque).
#[test]
fn opacity_map_rasterize_level0() {
    let texture = circle_texture();

    let uv0 = [0.0f32, 0.0];
    let uv1 = [1.0f32, 0.0];
    let uv2 = [0.0f32, 1.0];
    let uv3 = [0.5f32, 0.0];
    let uv4 = [0.0f32, 0.5];
    let uv5 = [0.5f32, 0.5];

    let mut r0 = [0u8; 1];
    let mut r1 = [0u8; 1];
    let mut r2 = [0u8; 1];
    opacity_map_rasterize(&mut r0, 0, 4, uv0, uv1, uv2, &texture_view(&texture));
    opacity_map_rasterize(&mut r1, 0, 4, uv0, uv3, uv4, &texture_view(&texture));
    opacity_map_rasterize(&mut r2, 0, 4, uv5, uv3, uv4, &texture_view(&texture));

    assert_eq!(r0[0], 2); // unknown-transparent
    assert_eq!(r1[0], 0); // transparent
    assert_eq!(r2[0], 3); // unknown-opaque
}

/// Compacts a single uniform-value OMM and returns the special index it
/// resolves to.
fn special_index(level: i32, states: i32, value: u8) -> i32 {
    let mut data = vec![value; opacity_map_entry_size(level, states)];
    let mut levels = [level as u8];
    let mut offsets = [0u32];
    let mut omm_indices = [0i32];

    let compact_count = opacity_map_compact(
        &mut data,
        &mut levels,
        &mut offsets,
        1,
        &mut omm_indices,
        1,
        states,
    );
    assert_eq!(compact_count, 0);
    omm_indices[0]
}

/// A uniform-valued entry compacts to zero stored entries and resolves to the
/// special index matching its state value, checked across levels 0 through 2
/// for both the 2- and 4-state formats.
#[test]
fn opacity_map_special() {
    for level in 0..=2 {
        assert_eq!(special_index(level, 2, 0x00), -1);
        assert_eq!(special_index(level, 2, 0xff), -2);

        assert_eq!(special_index(level, 4, 0x00), -1);
        assert_eq!(special_index(level, 4, 0x55), -2);
        assert_eq!(special_index(level, 4, 0xaa), -3);
        assert_eq!(special_index(level, 4, 0xff), -4);
    }
}

/// px, py, pz, nx, ny, nz, tx, ty per vertex (32-byte stride).
fn tangent_vertices(rows: &[[f32; 8]]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

/// Generates tangents for an unindexed quad and checks they are the (1, 0, 0)
/// direction reprojected onto the tilted normals, with corners that share a
/// vertex getting bit-identical results.
#[test]
fn tangents_basic() {
    // An unindexed quad whose shared-diagonal corners carry matching data.
    let vertices = tangent_vertices(&[
        [0.0, 0.0, 0.0, -0.28, 0.0, 0.96, 0.0, 0.0], // diag 1
        [1.0, 0.0, 0.0, 0.28, 0.0, 0.96, 1.0, 0.0],
        [1.0, 1.0, 0.0, 0.28, 0.0, 0.96, 1.0, 1.0], // diag 2
        [0.0, 0.0, 0.0, -0.28, 0.0, 0.96, 0.0, 0.0], // diag 1
        [1.0, 1.0, 0.0, 0.28, 0.0, 0.96, 1.0, 1.0], // diag 2
        [0.0, 1.0, 0.0, -0.28, 0.0, 0.96, 0.0, 1.0],
    ]);

    // Unindexed input: no indices, vertex count equals corner count.
    let mut tangents = [0f32; 6 * 4];
    generate_tangents(
        &mut tangents,
        None,
        VertexStream {
            data: &vertices,
            stride: 32,
        },
        VertexStream {
            data: &vertices[3..],
            stride: 32,
        },
        VertexStream {
            data: &vertices[6..],
            stride: 32,
        },
        6,
        0,
    );

    // (1, 0, 0) reprojected onto the tilted normals.
    let left = [0.96f32, 0.0, 0.28, 1.0];
    let right = [0.96f32, 0.0, -0.28, 1.0];
    let expected = [left, right, right, left, right, left];

    for (i, exp) in expected.iter().enumerate() {
        for k in 0..4 {
            assert!(
                (tangents[i * 4 + k] - exp[k]).abs() < 1e-3,
                "corner {i} component {k}"
            );
        }
    }

    // Shared vertices get bit-identical tangents.
    for k in 0..4 {
        assert_eq!(tangents[k], tangents[3 * 4 + k]); // diag 1
        assert_eq!(tangents[2 * 4 + k], tangents[4 * 4 + k]); // diag 2
    }
}

/// An indexed mesh with a UV-degenerate inner triangle and an oppositely wound
/// outer triangle: checks that orientation propagates into the degenerate face
/// and that vertices shared across the winding flip split into separate groups.
#[test]
fn tangent_degenerate() {
    let vertices = tangent_vertices(&[
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0],
        [-1.0, -2.0, 1.0, 0.0, 0.0, 1.0, 0.0, -2.0],
        [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
    ]);

    let indices: [u32; 12] = [
        // Outer, positive.
        0, 3, 1, // Inner, degenerate UVs.
        0, 1, 2, // Outer, positive.
        1, 4, 2, // Outer, negative.
        2, 5, 0,
    ];

    let mut tangents = [0f32; 12 * 4];
    generate_tangents(
        &mut tangents,
        Some(&indices),
        VertexStream {
            data: &vertices,
            stride: 32,
        },
        VertexStream {
            data: &vertices[3..],
            stride: 32,
        },
        VertexStream {
            data: &vertices[6..],
            stride: 32,
        },
        6,
        TANGENT_COMPATIBLE,
    );

    let vx = 0.0836f32;
    let vy = 0.9965f32;
    let expected: [[f32; 4]; 12] = [
        // Outer, positive.
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [vx, vy, 0.0, 1.0],
        // Inner, degenerate UVs.
        [1.0, 0.0, 0.0, 1.0],
        [vx, vy, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        // Outer, positive.
        [vx, vy, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        // Outer, negative (vertices 2 and 0 split).
        [-1.0, 0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0, -1.0],
    ];

    for (i, exp) in expected.iter().enumerate() {
        for k in 0..4 {
            assert!(
                (tangents[i * 4 + k] - exp[k]).abs() < 1e-3,
                "corner {i} component {k}"
            );
        }
    }
}
