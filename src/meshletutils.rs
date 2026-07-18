//! Bounding data for meshlet clusters (a bounding sphere plus a backface
//! culling normal cone), and in-place meshlet optimization and local index
//! extraction.
//!
//! The bounding sphere uses the extremum-pair seeding of Larsson, "Fast and
//! Tight Fitting Bounding Spheres" (2008), refined by Ritter's pass, "An
//! Efficient Bounding Sphere" (1990); the normal cone follows Chajdas,
//! "GeometryFX 1.2 Cluster Culling" (2016).

use crate::quantization::quantize_snorm;

/// Largest number of vertices a meshlet may reference (local indices are bytes).
const MESHLET_MAX_VERTICES: usize = 256;
/// Largest number of triangles a meshlet may hold.
const MESHLET_MAX_TRIANGLES: usize = 512;

/// Bounding sphere and backface culling cone for a cluster of triangles.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Bounds {
    /// Bounding sphere center.
    pub center: [f32; 3],
    /// Bounding sphere radius.
    pub radius: f32,
    /// Normal cone apex.
    pub cone_apex: [f32; 3],
    /// Normal cone axis (unit length).
    pub cone_axis: [f32; 3],
    /// Normal cone cutoff, `cos(angle / 2)`.
    pub cone_cutoff: f32,
    /// Cone axis quantized to 8-bit snorm; decode as `x / 127.0`.
    pub cone_axis_s8: [i8; 3],
    /// Cone cutoff quantized to 8-bit snorm.
    pub cone_cutoff_s8: i8,
}

/// The seven projection axes used to seed the bounding sphere: the three
/// coordinate axes and the four cube diagonals, normalized.
const AXES: [[f32; 3]; 7] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.57735026, 0.57735026, 0.57735026],
    [-0.57735026, 0.57735026, 0.57735026],
    [0.57735026, -0.57735026, 0.57735026],
    [0.57735026, 0.57735026, -0.57735026],
];

/// A float buffer with a per-element stride (in floats). A stride of 0 reads a
/// single shared value.
struct Strided<'a> {
    data: &'a [f32],
    stride: usize,
}

/// Computes a bounding sphere for a set of (optionally indexed) points, each
/// with a radius, writing `[cx, cy, cz, radius]` to `result`.
///
/// Extremum points are found along `axis_count` axes, the widest pair seeds the
/// sphere, and a refinement pass grows it to enclose every point. `indices`,
/// when present, selects which points participate.
fn compute_bounding_sphere(
    result: &mut [f32; 4],
    points: Strided,
    count: usize,
    radii: Strided,
    axis_count: usize,
    indices: Option<&[u32]>,
) {
    let vertex = |i: usize| -> usize {
        match indices {
            Some(indices) => indices[i] as usize,
            None => i,
        }
    };
    let position = |v: usize| -> [f32; 3] {
        let base = v * points.stride;
        [
            points.data[base],
            points.data[base + 1],
            points.data[base + 2],
        ]
    };
    let radius_of = |v: usize| -> f32 { radii.data[v * radii.stride] };

    let mut point_min = [0usize; 7];
    let mut point_max = [0usize; 7];
    let mut t_min = [f32::MAX; 7];
    let mut t_max = [-f32::MAX; 7];

    for i in 0..count {
        let v = vertex(i);
        let p = position(v);
        let r = radius_of(v);

        for axis in 0..axis_count {
            let ax = AXES[axis];
            let projection = ax[0] * p[0] + ax[1] * p[1] + ax[2] * p[2];
            let low = projection - r;
            let high = projection + r;

            if low < t_min[axis] {
                point_min[axis] = v;
                t_min[axis] = low;
            }
            if high > t_max[axis] {
                point_max[axis] = v;
                t_max[axis] = high;
            }
        }
    }

    // pick the axis whose extremum pair is farthest apart, radii included
    let mut best_axis = 0;
    let mut best_span = 0.0f32;
    for axis in 0..axis_count {
        let p1 = position(point_min[axis]);
        let p2 = position(point_max[axis]);
        let r1 = radius_of(point_min[axis]);
        let r2 = radius_of(point_max[axis]);

        let d2 = (p2[0] - p1[0]) * (p2[0] - p1[0])
            + (p2[1] - p1[1]) * (p2[1] - p1[1])
            + (p2[2] - p1[2]) * (p2[2] - p1[2]);
        let span = d2.sqrt() + r1 + r2;
        if span > best_span {
            best_span = span;
            best_axis = axis;
        }
    }

    let p1 = position(point_min[best_axis]);
    let p2 = position(point_max[best_axis]);
    let r1 = radius_of(point_min[best_axis]);
    let r2 = radius_of(point_max[best_axis]);

    let segment = ((p2[0] - p1[0]) * (p2[0] - p1[0])
        + (p2[1] - p1[1]) * (p2[1] - p1[1])
        + (p2[2] - p1[2]) * (p2[2] - p1[2]))
        .sqrt();
    let along = if segment > 0.0 {
        (segment + r2 - r1) / (2.0 * segment)
    } else {
        0.0
    };

    let mut center = [
        p1[0] + (p2[0] - p1[0]) * along,
        p1[1] + (p2[1] - p1[1]) * along,
        p1[2] + (p2[2] - p1[2]) * along,
    ];
    let mut radius = best_span / 2.0;

    for i in 0..count {
        let v = vertex(i);
        let p = position(v);
        let r = radius_of(v);

        let d2 = (p[0] - center[0]) * (p[0] - center[0])
            + (p[1] - center[1]) * (p[1] - center[1])
            + (p[2] - center[2]) * (p[2] - center[2]);
        let d = d2.sqrt();

        if d + r > radius {
            let k = if d > 0.0 {
                (d + r - radius) / (2.0 * d)
            } else {
                0.0
            };
            center[0] += k * (p[0] - center[0]);
            center[1] += k * (p[1] - center[1]);
            center[2] += k * (p[2] - center[2]);
            radius = (radius + d + r) / 2.0;
        }
    }

    *result = [center[0], center[1], center[2], radius];
}

/// Computes the bounding sphere and normal cone for a cluster.
///
/// `indices` is the cluster's triangle list expanded to absolute vertex
/// indices; `corners` lists the cluster's unique vertices for the position
/// sphere. The cone is built by fitting a sphere to the triangle normals to find
/// its axis, measuring the tightest opening, and placing the apex.
fn cluster_bounds(
    indices: &[u32],
    corners: &[u32],
    vertex_positions: &[f32],
    vertex_stride: usize,
) -> Bounds {
    let position = |v: usize| -> [f32; 3] {
        let base = v * vertex_stride;
        [
            vertex_positions[base],
            vertex_positions[base + 1],
            vertex_positions[base + 2],
        ]
    };

    let mut normals = [0.0f32; MESHLET_MAX_TRIANGLES * 4];
    let mut triangle_count = 0usize;

    for triangle in indices.chunks_exact(3) {
        let p0 = position(triangle[0] as usize);
        let p1 = position(triangle[1] as usize);
        let p2 = position(triangle[2] as usize);

        let edge1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let edge2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let mut nx = edge1[1] * edge2[2] - edge1[2] * edge2[1];
        let mut ny = edge1[2] * edge2[0] - edge1[0] * edge2[2];
        let mut nz = edge1[0] * edge2[1] - edge1[1] * edge2[0];

        let area = (nx * nx + ny * ny + nz * nz).sqrt();
        // degenerate triangles are invisible, so they do not constrain the cone
        if area == 0.0 {
            continue;
        }

        nx /= area;
        ny /= area;
        nz /= area;

        let base = triangle_count * 4;
        normals[base] = nx;
        normals[base + 1] = ny;
        normals[base + 2] = nz;
        normals[base + 3] = -(nx * p0[0] + ny * p0[1] + nz * p0[2]);
        triangle_count += 1;
    }

    let mut bounds = Bounds::default();
    if triangle_count == 0 {
        return bounds;
    }

    let radius_zero = [0.0f32];

    let mut position_sphere = [0.0f32; 4];
    compute_bounding_sphere(
        &mut position_sphere,
        Strided {
            data: vertex_positions,
            stride: vertex_stride,
        },
        corners.len(),
        Strided {
            data: &radius_zero,
            stride: 0,
        },
        7,
        Some(corners),
    );
    let center = [position_sphere[0], position_sphere[1], position_sphere[2]];

    // fitting a sphere to the triangle normals gives the best cone axis
    let mut normal_sphere = [0.0f32; 4];
    compute_bounding_sphere(
        &mut normal_sphere,
        Strided {
            data: &normals,
            stride: 4,
        },
        triangle_count,
        Strided {
            data: &radius_zero,
            stride: 0,
        },
        3,
        None,
    );

    let mut axis = [normal_sphere[0], normal_sphere[1], normal_sphere[2]];
    let axis_length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let inv_axis_length = if axis_length == 0.0 {
        0.0
    } else {
        1.0 / axis_length
    };
    axis[0] *= inv_axis_length;
    axis[1] *= inv_axis_length;
    axis[2] *= inv_axis_length;

    // tightest cosine of any normal against the axis (half the cone opening)
    let mut min_dot = 1.0f32;
    for i in 0..triangle_count {
        let base = i * 4;
        let dot =
            normals[base] * axis[0] + normals[base + 1] * axis[1] + normals[base + 2] * axis[2];
        if dot < min_dot {
            min_dot = dot;
        }
    }

    bounds.center = center;
    bounds.radius = position_sphere[3];

    // a cone wider than ~168 degrees is not worth testing, so accept everything
    if min_dot <= 0.1 {
        bounds.cone_cutoff = 1.0;
        bounds.cone_cutoff_s8 = 127;
        return bounds;
    }

    // push the apex back along the axis until it is behind every triangle plane
    let mut max_t = 0.0f32;
    for i in 0..triangle_count {
        let base = i * 4;
        let to_center = center[0] * normals[base]
            + center[1] * normals[base + 1]
            + center[2] * normals[base + 2]
            + normals[base + 3];
        let along_axis =
            axis[0] * normals[base] + axis[1] * normals[base + 1] + axis[2] * normals[base + 2];
        debug_assert!(along_axis > 0.0);
        let t = to_center / along_axis;
        if t > max_t {
            max_t = t;
        }
    }

    bounds.cone_apex = [
        center[0] - axis[0] * max_t,
        center[1] - axis[1] * max_t,
        center[2] - axis[2] * max_t,
    ];
    bounds.cone_axis = axis;
    // widen by 90 degrees on each side and invert: -cos(a + 90) = sin(a)
    bounds.cone_cutoff = (1.0 - min_dot * min_dot).sqrt();

    bounds.cone_axis_s8 = [
        quantize_snorm(axis[0], 8) as i8,
        quantize_snorm(axis[1], 8) as i8,
        quantize_snorm(axis[2], 8) as i8,
    ];

    // widen the quantized cutoff by the axis quantization error so the 8-bit
    // test stays conservative, rounding up
    let error_0 = (bounds.cone_axis_s8[0] as f32 / 127.0 - axis[0]).abs();
    let error_1 = (bounds.cone_axis_s8[1] as f32 / 127.0 - axis[1]).abs();
    let error_2 = (bounds.cone_axis_s8[2] as f32 / 127.0 - axis[2]).abs();
    let cutoff_s8 = (127.0 * (bounds.cone_cutoff + error_0 + error_1 + error_2) + 1.0) as i32;
    bounds.cone_cutoff_s8 = if cutoff_s8 > 127 {
        127
    } else {
        cutoff_s8 as i8
    };

    bounds
}

/// Computes bounds for a cluster given an absolute index buffer.
///
/// `indices` is the triangle list (length a multiple of 3, at most 512
/// triangles). `vertex_positions` holds positions with
/// a stride of `vertex_positions_stride` bytes.
pub fn compute_cluster_bounds(
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) -> Bounds {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!(indices.len() / 3 <= MESHLET_MAX_TRIANGLES);
    let _ = vertex_count;

    // a small direct-mapped cache collects the cluster's distinct vertices
    let mut cache = [u32::MAX; 512];
    let mut corners = Vec::with_capacity(indices.len() + 1);
    for &v in indices {
        let slot = (v as usize) & (cache.len() - 1);
        if cache[slot] != v {
            corners.push(v);
        }
        cache[slot] = v;
    }

    cluster_bounds(
        indices,
        &corners,
        vertex_positions,
        vertex_positions_stride / 4,
    )
}

/// Computes bounds for a meshlet given its local index buffers.
///
/// `meshlet_vertices` is the vertex indirection table and `meshlet_triangles`
/// is `triangle_count * 3` local indices into it. Position arguments match
/// [`compute_cluster_bounds`].
pub fn compute_meshlet_bounds(
    meshlet_vertices: &[u32],
    meshlet_triangles: &[u8],
    triangle_count: usize,
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) -> Bounds {
    debug_assert!(triangle_count <= MESHLET_MAX_TRIANGLES);
    let _ = vertex_count;

    let mut indices = vec![0u32; triangle_count * 3];
    let mut corner_count = 0usize;
    for (i, &local) in meshlet_triangles[..triangle_count * 3].iter().enumerate() {
        indices[i] = meshlet_vertices[local as usize];
        corner_count = if local as usize >= corner_count {
            local as usize + 1
        } else {
            corner_count
        };
    }

    cluster_bounds(
        &indices,
        &meshlet_vertices[..corner_count],
        vertex_positions,
        vertex_positions_stride / 4,
    )
}

/// Computes a bounding sphere around a set of points or spheres.
///
/// `positions` holds points with a stride of `positions_stride` bytes. `radii`
/// is optional; when present it gives a per-point radius with a stride of
/// `radii_stride` bytes. Only the sphere fields of the result are set.
pub fn compute_sphere_bounds(
    positions: &[f32],
    count: usize,
    positions_stride: usize,
    radii: Option<&[f32]>,
    radii_stride: usize,
) -> Bounds {
    let mut bounds = Bounds::default();
    if count == 0 {
        return bounds;
    }

    let radius_zero = [0.0f32];
    let (radii_slice, radii_stride_float) = match radii {
        Some(radii) => (radii, radii_stride / 4),
        None => (&radius_zero[..], 0),
    };

    let mut sphere = [0.0f32; 4];
    compute_bounding_sphere(
        &mut sphere,
        Strided {
            data: positions,
            stride: positions_stride / 4,
        },
        count,
        Strided {
            data: radii_slice,
            stride: radii_stride_float,
        },
        7,
        None,
    );

    bounds.center = [sphere[0], sphere[1], sphere[2]];
    bounds.radius = sphere[3];
    bounds
}

/// Reorders a meshlet's triangles and vertices in place for locality and
/// compression, at a given effort `level` (0..=9).
///
/// Triangles are greedily ordered so each shares edges with recent ones (using
/// a small cache and, for `level > 0`, vertex valence), then at `level >= 1`
/// rotated for compressibility, and finally the vertex table is reordered to
/// match first-use order.
pub fn optimize_meshlet_level(
    meshlet_vertices: &mut [u32],
    vertex_count: usize,
    meshlet_triangles: &mut [u8],
    triangle_count: usize,
    level: i32,
) {
    debug_assert!(triangle_count <= MESHLET_MAX_TRIANGLES);
    debug_assert!(vertex_count <= MESHLET_MAX_VERTICES);
    debug_assert!((0..=9).contains(&level));

    let indices = meshlet_triangles;

    let mut cache = [0u8; MESHLET_MAX_VERTICES];
    // start past the cache window so all vertices read as uncached
    let mut cache_last = 128u8;
    const CACHE_CUTOFF: u8 = 3;

    // 8-bit valence counters; outliers above 255 wrap, perturbing only the
    // heuristic
    let mut valence = [0u8; MESHLET_MAX_VERTICES];
    for i in 0..triangle_count {
        for k in 0..3 {
            let v = indices[i * 3 + k] as usize;
            valence[v] = valence[v].wrapping_add(1);
        }
    }

    for i in 0..triangle_count {
        let mut next = -1i32;
        let mut next_score = -1i32;
        let mut edges = 0;

        for j in i..triangle_count {
            let a = indices[j * 3] as usize;
            let b = indices[j * 3 + 1] as usize;
            let c = indices[j * 3 + 2] as usize;

            // cache distance via wrapping subtraction handles timestamp overflow
            let ad = cache_last.wrapping_sub(cache[a]);
            let bd = cache_last.wrapping_sub(cache[b]);
            let cd = cache_last.wrapping_sub(cache[c]);
            let matches = (ad < CACHE_CUTOFF) as i32
                + (bd < CACHE_CUTOFF) as i32
                + (cd < CACHE_CUTOFF) as i32;

            if level != 0 {
                let valence_min = valence[a].min(valence[b]).min(valence[c]) as i32;
                let score = matches * 1024 + (1023 - ad as i32 - bd as i32 - cd as i32);
                let score = score * 256 + (255 - valence_min);

                if score > next_score {
                    next = j as i32;
                    next_score = score;
                }
                if matches >= 2 {
                    edges += 1;
                    if edges >= level {
                        break;
                    }
                }
            } else {
                let score = matches;
                if score > next_score {
                    next = j as i32;
                    next_score = score;
                }
                if matches >= 2 {
                    break;
                }
            }
        }

        let next = next as usize;
        let a = indices[next * 3];
        let b = indices[next * 3 + 1];
        let c = indices[next * 3 + 2];

        // shift the triangles in [i, next) forward by one, keeping the partition
        // ordered, then place the chosen triangle at i
        indices.copy_within(i * 3..next * 3, (i + 1) * 3);
        indices[i * 3] = a;
        indices[i * 3 + 1] = b;
        indices[i * 3 + 2] = c;

        cache_last = cache_last.wrapping_add(1);
        cache[a as usize] = cache_last;
        cache[b as usize] = cache_last;
        cache[c as usize] = cache_last;

        valence[a as usize] = valence[a as usize].wrapping_sub(1);
        valence[b as usize] = valence[b as usize].wrapping_sub(1);
        valence[c as usize] = valence[c as usize].wrapping_sub(1);
    }

    if level >= 1 {
        cache[..vertex_count].fill(0);

        for i in 0..triangle_count {
            let mut a = indices[i * 3];
            let mut b = indices[i * 3 + 1];
            let mut c = indices[i * 3 + 2];

            if cache[a as usize] == 0 && cache[b as usize] != 0 && cache[c as usize] == 0 {
                // only the middle vertex is used: rotate so new vertices stay
                // sequential
                (a, b, c) = (b, c, a);
            } else if cache[a as usize] == 0 && cache[b as usize] == 0 && cache[c as usize] == 0 {
                // a fresh triangle: rotate so a reusable edge faces the triangles
                // that will need it
                let (mut need_ab, mut need_bc, mut need_ca) = (false, false, false);
                let mut j = i + 1;
                while j < triangle_count && j <= i + CACHE_CUTOFF as usize {
                    let oa = indices[j * 3];
                    let ob = indices[j * 3 + 1];
                    let oc = indices[j * 3 + 2];
                    // reused edges are flipped, so the comparisons are reversed
                    need_ab |= (oa == b && ob == a) || (ob == b && oc == a) || (oc == b && oa == a);
                    need_bc |= (oa == c && ob == b) || (ob == c && oc == b) || (oc == c && oa == b);
                    need_ca |= (oa == a && ob == c) || (ob == a && oc == c) || (oc == a && oa == c);
                    j += 1;
                }

                if need_ab && !need_bc {
                    (a, b, c) = (b, c, a);
                } else if (need_ab || need_bc) && !need_ca {
                    (a, b, c) = (c, a, b);
                }
            }

            indices[i * 3] = a;
            indices[i * 3 + 1] = b;
            indices[i * 3 + 2] = c;
            cache[a as usize] = 1;
            cache[b as usize] = 1;
            cache[c as usize] = 1;
        }
    }

    // reorder the vertex table so it is referenced in scan order
    let mut order = [0u32; MESHLET_MAX_VERTICES];
    let mut remap = [-1i16; MESHLET_MAX_VERTICES];
    let mut vertex_offset = 0usize;

    for slot in &mut indices[..triangle_count * 3] {
        let local = *slot as usize;
        if remap[local] < 0 {
            remap[local] = vertex_offset as i16;
            order[vertex_offset] = meshlet_vertices[local];
            vertex_offset += 1;
        }
        *slot = remap[local] as u8;
    }

    meshlet_vertices[..vertex_offset].copy_from_slice(&order[..vertex_offset]);
}

/// Reorders a meshlet's triangles and vertices in place at the default effort.
/// Convenience for [`optimize_meshlet_level`] with level 0.
pub fn optimize_meshlet(
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    triangle_count: usize,
    vertex_count: usize,
) {
    optimize_meshlet_level(
        meshlet_vertices,
        vertex_count,
        meshlet_triangles,
        triangle_count,
        0,
    );
}

/// Builds meshlet-local vertex and triangle index buffers from absolute cluster
/// indices.
///
/// Fills `vertices` and `triangles` so that `vertices[triangles[i]] ==
/// indices[i]`, and returns the number of unique vertices. `vertices` must hold
/// up to 256 entries and `triangles` must hold `indices.len()` entries.
pub fn extract_meshlet_indices(
    vertices: &mut [u32],
    triangles: &mut [u8],
    indices: &[u32],
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!(indices.len() / 3 <= MESHLET_MAX_TRIANGLES);

    let mut unique = 0usize;
    // direct-mapped cache on the low index bits for fast lookups
    let mut cache = [-1i16; 1024];

    for (i, &v) in indices.iter().enumerate() {
        let key = (v as usize) & (cache.len() - 1);
        let cached = cache[key];

        if cached >= 0 && vertices[cached as usize] == v {
            triangles[i] = cached as u8;
            continue;
        }

        if cached < 0 {
            cache[key] = unique as i16;
            triangles[i] = unique as u8;
            vertices[unique] = v;
            unique += 1;
            continue;
        }

        // collision with a different vertex: search the whole table
        let mut pos = match vertices[..unique].iter().position(|&x| x == v) {
            Some(j) => j as i32,
            None => -1,
        };
        if pos < 0 {
            pos = unique as i32;
            vertices[unique] = v;
            unique += 1;
        }

        cache[key] = pos as i16;
        triangles[i] = pos as u8;
    }

    unique
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// Bounds in the C ABI layout, for bit-exact comparison with the oracle.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CBounds {
        center: [f32; 3],
        radius: f32,
        cone_apex: [f32; 3],
        cone_axis: [f32; 3],
        cone_cutoff: f32,
        cone_axis_s8: [i8; 3],
        cone_cutoff_s8: i8,
    }

    extern "C" {
        fn meshopt_computeClusterBounds(
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        ) -> CBounds;
        fn meshopt_computeMeshletBounds(
            meshlet_vertices: *const u32,
            meshlet_triangles: *const u8,
            triangle_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        ) -> CBounds;
        fn meshopt_computeSphereBounds(
            positions: *const f32,
            count: usize,
            positions_stride: usize,
            radii: *const f32,
            radii_stride: usize,
        ) -> CBounds;
        fn meshopt_optimizeMeshletLevel(
            meshlet_vertices: *mut u32,
            vertex_count: usize,
            meshlet_triangles: *mut u8,
            triangle_count: usize,
            level: i32,
        );
        fn meshopt_extractMeshletIndices(
            vertices: *mut u32,
            triangles: *mut u8,
            indices: *const u32,
            index_count: usize,
        ) -> usize;
    }

    /// Asserts two bounds are bit-identical across the sphere, cone, and
    /// quantized fields.
    fn assert_bounds_eq(got: &Bounds, want: &CBounds) {
        for c in 0..3 {
            assert_eq!(got.center[c].to_bits(), want.center[c].to_bits());
            assert_eq!(got.cone_apex[c].to_bits(), want.cone_apex[c].to_bits());
            assert_eq!(got.cone_axis[c].to_bits(), want.cone_axis[c].to_bits());
            assert_eq!(got.cone_axis_s8[c], want.cone_axis_s8[c]);
        }
        assert_eq!(got.radius.to_bits(), want.radius.to_bits());
        assert_eq!(got.cone_cutoff.to_bits(), want.cone_cutoff.to_bits());
        assert_eq!(got.cone_cutoff_s8, want.cone_cutoff_s8);
    }

    /// Builds a random position buffer with the given vertex count and float
    /// stride.
    fn random_positions(
        rng: &mut ChaCha8Rng,
        vertex_count: usize,
        stride_floats: usize,
    ) -> Vec<f32> {
        let mut positions = vec![0.0f32; stride_floats * vertex_count];
        for value in &mut positions {
            *value = rng.gen_range(-20.0f32..20.0);
        }
        positions
    }

    /// Cluster and meshlet bounds match the oracle over the same random
    /// triangles.
    #[test]
    fn compute_cluster_and_meshlet_bounds_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(140);
        for _ in 0..6000 {
            let vertex_count = rng.gen_range(3usize..=200);
            let stride_floats = rng.gen_range(3usize..=6);
            let stride = stride_floats * 4;
            let positions = random_positions(&mut rng, vertex_count, stride_floats);

            let triangle_count = rng.gen_range(1usize..=120);
            let indices: Vec<u32> = (0..triangle_count * 3)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();

            let got = compute_cluster_bounds(&indices, &positions, vertex_count, stride);
            let want = unsafe {
                meshopt_computeClusterBounds(
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_bounds_eq(&got, &want);

            // build a meshlet view of the same triangles
            let local_vertices: Vec<u32> = (0..vertex_count as u32).collect();
            let local_triangles: Vec<u8> = indices.iter().map(|&v| v as u8).collect();
            let mvgot = compute_meshlet_bounds(
                &local_vertices,
                &local_triangles,
                triangle_count,
                &positions,
                vertex_count,
                stride,
            );
            let mvwant = unsafe {
                meshopt_computeMeshletBounds(
                    local_vertices.as_ptr(),
                    local_triangles.as_ptr(),
                    triangle_count,
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_bounds_eq(&mvgot, &mvwant);
        }
    }

    /// Sphere bounds match the oracle, with and without per-point radii.
    #[test]
    fn compute_sphere_bounds_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(141);
        for _ in 0..8000 {
            let count = rng.gen_range(0usize..=200);
            let stride_floats = rng.gen_range(3usize..=6);
            let stride = stride_floats * 4;
            let positions = random_positions(&mut rng, count.max(1), stride_floats);

            let use_radii = rng.gen_bool(0.5);
            let radii: Vec<f32> = (0..count.max(1))
                .map(|_| rng.gen_range(0.0f32..5.0))
                .collect();

            let (got, want) = if use_radii {
                let g = compute_sphere_bounds(&positions, count, stride, Some(&radii), 4);
                let w = unsafe {
                    meshopt_computeSphereBounds(
                        positions.as_ptr(),
                        count,
                        stride,
                        radii.as_ptr(),
                        4,
                    )
                };
                (g, w)
            } else {
                let g = compute_sphere_bounds(&positions, count, stride, None, 0);
                let w = unsafe {
                    meshopt_computeSphereBounds(
                        positions.as_ptr(),
                        count,
                        stride,
                        std::ptr::null(),
                        0,
                    )
                };
                (g, w)
            };
            assert_bounds_eq(&got, &want);
        }
    }

    /// Meshlet optimization reproduces the oracle at every effort level.
    #[test]
    fn optimize_meshlet_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(142);
        for _ in 0..6000 {
            let vertex_count = rng.gen_range(1usize..=256);
            let triangle_count = rng.gen_range(0usize..=256);
            let level = rng.gen_range(0i32..=9);

            let triangles: Vec<u8> = (0..triangle_count * 3)
                .map(|_| rng.gen_range(0..vertex_count) as u8)
                .collect();
            let vertices: Vec<u32> = (0..vertex_count).map(|_| rng.gen()).collect();

            let mut gv = vertices.clone();
            let mut gt = triangles.clone();
            optimize_meshlet_level(&mut gv, vertex_count, &mut gt, triangle_count, level);

            let mut wv = vertices.clone();
            let mut wt = triangles.clone();
            unsafe {
                meshopt_optimizeMeshletLevel(
                    wv.as_mut_ptr(),
                    vertex_count,
                    wt.as_mut_ptr(),
                    triangle_count,
                    level,
                )
            };

            assert_eq!(gt, wt);
            assert_eq!(gv, wv);
        }
    }

    /// Local index extraction reproduces the oracle's vertex table and remap.
    #[test]
    fn extract_meshlet_indices_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(143);
        for _ in 0..6000 {
            let unique_count = rng.gen_range(1usize..=256);
            let pool: Vec<u32> = (0..unique_count).map(|_| rng.gen()).collect();
            let triangle_count = rng.gen_range(0usize..=256);
            let indices: Vec<u32> = (0..triangle_count * 3)
                .map(|_| pool[rng.gen_range(0..unique_count)])
                .collect();

            let mut gv = vec![0u32; 256];
            let mut gt = vec![0u8; indices.len()];
            let gn = extract_meshlet_indices(&mut gv, &mut gt, &indices);

            let mut wv = vec![0u32; 256];
            let mut wt = vec![0u8; indices.len()];
            let wn = unsafe {
                meshopt_extractMeshletIndices(
                    wv.as_mut_ptr(),
                    wt.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                )
            };

            assert_eq!(gn, wn);
            assert_eq!(gv[..gn], wv[..wn]);
            assert_eq!(gt, wt);
        }
    }
}
