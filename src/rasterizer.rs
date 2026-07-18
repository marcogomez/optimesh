//! Software rasterization of a mesh from three axis-aligned views, used to
//! estimate overdraw and screen coverage.
//!
//! The mesh is scaled into a fixed viewport and rendered with a fixed-point
//! half-space rasterizer that keeps a per-pixel depth and an overdraw counter,
//! once down each principal axis. The rasterizer follows Nicolas Capens,
//! "Advanced Rasterization" (2004).

/// Side length in pixels of the square viewport the mesh is rasterized into.
const VIEWPORT: usize = 256;

/// How much an index buffer redraws pixels that are already covered.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OverdrawStatistics {
    /// Number of pixels touched by at least one triangle, summed over the three
    /// views.
    pub pixels_covered: u32,
    /// Number of triangle-pixel writes, summed over the three views.
    pub pixels_shaded: u32,
    /// Shaded pixels per covered pixel. Best case 1.0.
    pub overdraw: f32,
}

/// How much of the viewport the mesh covers from each of the three axis views.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CoverageStatistics {
    /// Fraction of viewport pixels covered, one per principal axis.
    pub coverage: [f32; 3],
    /// Viewport side length expressed in mesh coordinate units.
    pub extent: f32,
}

/// Per-pixel depth and overdraw counters for both winding directions.
///
/// Front-facing and back-facing triangles write to separate layers (`sign` 0
/// and 1), so a pixel can be covered once from each side. Each layer keeps the
/// nearest depth seen and how many triangles have reached it.
struct OverdrawBuffer {
    depth: Vec<f32>,
    overdraw: Vec<u32>,
}

impl OverdrawBuffer {
    /// Allocates a cleared buffer sized for the viewport and both layers.
    fn new() -> Self {
        OverdrawBuffer {
            depth: vec![0.0; VIEWPORT * VIEWPORT * 2],
            overdraw: vec![0; VIEWPORT * VIEWPORT * 2],
        }
    }

    /// Resets every pixel to zero depth and zero overdraw.
    fn clear(&mut self) {
        self.depth.fill(0.0);
        self.overdraw.fill(0);
    }

    /// Flat index of pixel `(x, y)` in layer `sign`.
    fn index(x: usize, y: usize, sign: usize) -> usize {
        (y * VIEWPORT + x) * 2 + sign
    }
}

/// Solves for the depth gradients across a triangle and returns them with the
/// edge determinant.
///
/// `dz/dx` and `dz/dy` come from Cramer's rule on the two edge equations; the
/// returned determinant is twice the signed screen area, whose sign tells facing
/// direction. A zero determinant (degenerate triangle) yields zero gradients.
fn compute_depth_gradients(p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> (f32, f32, f32) {
    let det = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]);
    let inv_det = if det == 0.0 { 0.0 } else { 1.0 / det };

    let dz_dx = ((p2[2] - p1[2]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[2] - p1[2])) * inv_det;
    let dz_dy = ((p2[0] - p1[0]) * (p3[2] - p1[2]) - (p2[2] - p1[2]) * (p3[0] - p1[0])) * inv_det;

    (det, dz_dx, dz_dy)
}

/// Rasterizes one triangle into the buffer, accumulating depth and overdraw.
///
/// Vertices arrive as `[x, y, depth]` in viewport space. Back-facing triangles
/// (positive determinant) are flipped and written to the second layer with
/// reversed depth so both facings can be measured. Coverage uses 28.4
/// fixed-point edge functions with a top-left fill rule, and a pixel is shaded
/// only when its interpolated depth is at least the depth already stored.
fn rasterize(buffer: &mut OverdrawBuffer, mut v1: [f32; 3], mut v2: [f32; 3], mut v3: [f32; 3]) {
    let (det, mut dz_dx, mut dz_dy) = compute_depth_gradients(v1, v2, v3);
    let sign = (det > 0.0) as usize;

    if sign == 1 {
        // the swap flips winding so this back-facing triangle rasterizes as a
        // front-facing one; the gradients need no recompute (anchored at v1,
        // and v2z/v3z go unused below). reflecting v1z and negating the
        // gradients puts reverse depth in the second layer
        std::mem::swap(&mut v2[0], &mut v3[0]);
        std::mem::swap(&mut v2[1], &mut v3[1]);
        v1[2] = VIEWPORT as f32 - v1[2];
        dz_dx = -dz_dx;
        dz_dy = -dz_dy;
    }

    // vertex coordinates in 28.4 fixed point
    let x1 = (16.0 * v1[0] + 0.5) as i32;
    let x2 = (16.0 * v2[0] + 0.5) as i32;
    let x3 = (16.0 * v3[0] + 0.5) as i32;
    let y1 = (16.0 * v1[1] + 0.5) as i32;
    let y2 = (16.0 * v2[1] + 0.5) as i32;
    let y3 = (16.0 * v3[1] + 0.5) as i32;

    // bounding box in pixels, rounded so only pixels with covered centers are
    // visited, then clipped to the viewport
    let minx = ((x1.min(x2).min(x3) + 7) >> 4).max(0);
    let miny = ((y1.min(y2).min(y3) + 7) >> 4).max(0);
    let maxx = ((x1.max(x2).max(x3) + 7) >> 4).min(VIEWPORT as i32);
    let maxy = ((y1.max(y2).max(y3) + 7) >> 4).min(VIEWPORT as i32);

    // edge deltas in 28.4 fixed point
    let dx12 = x1 - x2;
    let dx23 = x2 - x3;
    let dx31 = x3 - x1;
    let dy12 = y1 - y2;
    let dy23 = y2 - y3;
    let dy31 = y3 - y1;

    // top-left fill rule bias, so shared edges are owned by exactly one triangle
    let tl1 = (dy12 < 0 || (dy12 == 0 && dx12 > 0)) as i32;
    let tl2 = (dy23 < 0 || (dy23 == 0 && dx23 > 0)) as i32;
    let tl3 = (dy31 < 0 || (dy31 == 0 && dx31 > 0)) as i32;

    // half-edge functions evaluated at the first pixel center, offset by half a
    // pixel; values stay non-negative inside the triangle
    let fx = (minx << 4) + 8;
    let fy = (miny << 4) + 8;
    let mut cy1 = dx12 * (fy - y1) - dy12 * (fx - x1) + tl1 - 1;
    let mut cy2 = dx23 * (fy - y2) - dy23 * (fx - x2) + tl2 - 1;
    let mut cy3 = dx31 * (fy - y3) - dy31 * (fx - x3) + tl3 - 1;
    let mut zy = v1[2] + (dz_dx * (fx - x1) as f32 + dz_dy * (fy - y1) as f32) * (1.0 / 16.0);

    for y in miny..maxy {
        let mut cx1 = cy1;
        let mut cx2 = cy2;
        let mut cx3 = cy3;
        let mut zx = zy;

        for x in minx..maxx {
            // inside the triangle when all three edge functions are non-negative
            if (cx1 | cx2 | cx3) >= 0 {
                let pixel = OverdrawBuffer::index(x as usize, y as usize, sign);
                if zx >= buffer.depth[pixel] {
                    buffer.depth[pixel] = zx;
                    buffer.overdraw[pixel] = buffer.overdraw[pixel].wrapping_add(1);
                }
            }

            cx1 -= dy12 << 4;
            cx2 -= dy23 << 4;
            cx3 -= dy31 << 4;
            zx += dz_dx;
        }

        cy1 += dx12 << 4;
        cy2 += dx23 << 4;
        cy3 += dx31 << 4;
        zy += dz_dy;
    }
}

/// Scales the mesh into the viewport and writes one `[x, y, z]` per index.
///
/// The mesh is fit so its largest axis spans the viewport, preserving aspect
/// ratio. Returns the world-space extent that one viewport spans, which is the
/// reported coverage extent.
fn transform_triangles(
    triangles: &mut [f32],
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_stride_float: usize,
) -> f32 {
    let mut min = [f32::MAX; 3];
    let mut max = [-f32::MAX; 3];

    for vertex in 0..vertex_count {
        let base = vertex * vertex_stride_float;
        for axis in 0..3 {
            let value = vertex_positions[base + axis];
            min[axis] = if min[axis] > value { value } else { min[axis] };
            max[axis] = if max[axis] < value { value } else { max[axis] };
        }
    }

    let mut extent = 0.0f32;
    extent = if (max[0] - min[0]) < extent {
        extent
    } else {
        max[0] - min[0]
    };
    extent = if (max[1] - min[1]) < extent {
        extent
    } else {
        max[1] - min[1]
    };
    extent = if (max[2] - min[2]) < extent {
        extent
    } else {
        max[2] - min[2]
    };

    let scale = if extent == 0.0 {
        0.0
    } else {
        VIEWPORT as f32 / extent
    };

    for (corner, &index) in indices.iter().enumerate() {
        let base = index as usize * vertex_stride_float;
        triangles[corner * 3] = (vertex_positions[base] - min[0]) * scale;
        triangles[corner * 3 + 1] = (vertex_positions[base + 1] - min[1]) * scale;
        triangles[corner * 3 + 2] = (vertex_positions[base + 2] - min[2]) * scale;
    }

    extent
}

/// Rasterizes every triangle for one principal axis, permuting coordinates so
/// the chosen axis becomes depth.
fn rasterize_triangles(buffer: &mut OverdrawBuffer, triangles: &[f32], axis: usize) {
    let project = |vertex: &[f32]| -> [f32; 3] {
        match axis {
            0 => [vertex[2], vertex[1], vertex[0]],
            1 => [vertex[0], vertex[2], vertex[1]],
            _ => [vertex[1], vertex[0], vertex[2]],
        }
    };

    for triangle in triangles.chunks_exact(9) {
        rasterize(
            buffer,
            project(&triangle[0..3]),
            project(&triangle[3..6]),
            project(&triangle[6..9]),
        );
    }
}

/// Estimates overdraw by rasterizing the mesh down all three axes.
///
/// `indices` is the triangle list (length a multiple of 3). `vertex_positions`
/// holds positions with a stride of `vertex_positions_stride` bytes (in
/// `12..=256` and a multiple of 4). `vertex_count` is the number of vertices.
pub fn analyze_overdraw(
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) -> OverdrawStatistics {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));

    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();

    let mut triangles = vec![0.0f32; indices.len() * 3];
    transform_triangles(
        &mut triangles,
        indices,
        vertex_positions,
        vertex_count,
        vertex_stride_float,
    );

    let mut buffer = OverdrawBuffer::new();
    let mut pixels_covered = 0u32;
    let mut pixels_shaded = 0u32;

    for axis in 0..3 {
        buffer.clear();
        rasterize_triangles(&mut buffer, &triangles, axis);

        for &overdraw in &buffer.overdraw {
            pixels_covered = pixels_covered.wrapping_add((overdraw > 0) as u32);
            pixels_shaded = pixels_shaded.wrapping_add(overdraw);
        }
    }

    let overdraw = if pixels_covered != 0 {
        pixels_shaded as f32 / pixels_covered as f32
    } else {
        0.0
    };

    OverdrawStatistics {
        pixels_covered,
        pixels_shaded,
        overdraw,
    }
}

/// Estimates per-axis screen coverage by rasterizing the mesh down all three
/// axes. Arguments match [`analyze_overdraw`].
pub fn analyze_coverage(
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) -> CoverageStatistics {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));

    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();

    let mut triangles = vec![0.0f32; indices.len() * 3];
    let extent = transform_triangles(
        &mut triangles,
        indices,
        vertex_positions,
        vertex_count,
        vertex_stride_float,
    );

    let mut buffer = OverdrawBuffer::new();
    let mut coverage = [0.0f32; 3];

    for (axis, coverage_axis) in coverage.iter_mut().enumerate() {
        buffer.clear();
        rasterize_triangles(&mut buffer, &triangles, axis);

        let mut covered = 0u32;
        for pixel in buffer.overdraw.chunks_exact(2) {
            covered = covered.wrapping_add(((pixel[0] | pixel[1]) > 0) as u32);
        }
        *coverage_axis = covered as f32 / (VIEWPORT * VIEWPORT) as f32;
    }

    CoverageStatistics { coverage, extent }
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[repr(C)]
    struct COverdrawStatistics {
        pixels_covered: u32,
        pixels_shaded: u32,
        overdraw: f32,
    }

    #[repr(C)]
    struct CCoverageStatistics {
        coverage: [f32; 3],
        extent: f32,
    }

    extern "C" {
        fn meshopt_analyzeOverdraw(
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        ) -> COverdrawStatistics;
        fn meshopt_analyzeCoverage(
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        ) -> CCoverageStatistics;
    }

    /// Builds a random mesh with a random stride, returning its indices,
    /// positions, vertex count, and byte stride.
    fn random_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, Vec<f32>, usize, usize) {
        let vertex_count = rng.gen_range(3usize..=200);
        let stride_floats = rng.gen_range(3usize..=8);
        let mut positions = vec![0.0f32; stride_floats * vertex_count];
        for value in &mut positions {
            *value = rng.gen_range(-10.0f32..10.0);
        }
        let triangle_count = rng.gen_range(1usize..=200);
        let indices: Vec<u32> = (0..triangle_count * 3)
            .map(|_| rng.gen_range(0..vertex_count) as u32)
            .collect();
        (indices, positions, vertex_count, stride_floats * 4)
    }

    /// Checks `analyze_overdraw` against the C reference over random meshes,
    /// comparing covered and shaded pixel counts and the overdraw ratio bits.
    #[test]
    fn analyze_overdraw_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(80);
        for _ in 0..400 {
            let (indices, positions, vertex_count, stride) = random_mesh(&mut rng);
            let got = analyze_overdraw(&indices, &positions, vertex_count, stride);
            let want = unsafe {
                meshopt_analyzeOverdraw(
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_eq!(got.pixels_covered, want.pixels_covered);
            assert_eq!(got.pixels_shaded, want.pixels_shaded);
            assert_eq!(got.overdraw.to_bits(), want.overdraw.to_bits());
        }
    }

    /// Checks `analyze_coverage` against the C reference over random meshes,
    /// comparing the per-axis coverage fractions and the extent bits.
    #[test]
    fn analyze_coverage_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(81);
        for _ in 0..400 {
            let (indices, positions, vertex_count, stride) = random_mesh(&mut rng);
            let got = analyze_coverage(&indices, &positions, vertex_count, stride);
            let want = unsafe {
                meshopt_analyzeCoverage(
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            for axis in 0..3 {
                assert_eq!(got.coverage[axis].to_bits(), want.coverage[axis].to_bits());
            }
            assert_eq!(got.extent.to_bits(), want.extent.to_bits());
        }
    }
}
