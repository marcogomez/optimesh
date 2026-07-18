//! Per-corner tangent frame generation from positions, normals, and texture
//! coordinates.
//!
//! Each triangle's tangent is derived from how its texture coordinates change
//! across the face, then corners that share a welded vertex and a consistent
//! orientation are grouped and their tangents are blended with an
//! angle-and-area weighting. The method follows Morten Mikkelsen, "Simulation
//! of wrinkled surfaces revisited" (2008); welding uses the spatial hash of
//! Teschner et al., "Optimized Spatial Hashing for Collision Detection of
//! Deformable Objects" (2003); and the angle weight uses the fast arccosine
//! approximation from Hastings, "Approximations for digital computers" (1955).

/// Weight adjacent triangles equally regardless of area, instead of weighting
/// larger triangles more.
pub const TANGENT_COMPATIBLE: u32 = 1 << 0;
/// Leave the tangent of an isolated degenerate triangle as a zero vector
/// instead of substituting `(1, 0, 0)`.
pub const TANGENT_ZERO_FALLBACK: u32 = 1 << 1;

/// A vertex attribute buffer: tightly readable floats with a byte stride
/// between consecutive vertices.
pub struct VertexStream<'a> {
    /// The attribute data; vertex `i`'s values start at byte `i * stride`.
    pub data: &'a [f32],
    /// Distance in bytes between consecutive vertices. Must be a multiple of 4.
    pub stride: usize,
}

/// Internal view of an attribute buffer with the stride already converted to a
/// count of floats.
struct Stream<'a> {
    data: &'a [f32],
    stride_float: usize,
}

impl Stream<'_> {
    /// Reads one component of a vertex's attribute.
    fn get(&self, index: u32, component: usize) -> f32 {
        self.data[index as usize * self.stride_float + component]
    }

    /// Reads one component as its raw IEEE bit pattern, for hashing.
    fn bits(&self, index: u32, component: usize) -> u32 {
        self.get(index, component).to_bits()
    }
}

/// A face tangent: the tangent direction and a `w` sign that is `+1`, `-1`, or
/// `0` for a degenerate triangle.
#[derive(Clone, Copy, Default)]
struct Tangent {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

/// Returns the original vertex index of a corner, treating `None` indices as the
/// identity mapping (corner i refers to vertex i).
fn raw_vertex(indices: Option<&[u32]>, corner: usize) -> u32 {
    match indices {
        Some(indices) => indices[corner],
        None => corner as u32,
    }
}

/// Returns the welded vertex index of a corner, applying `remap` on top of the
/// original index.
fn welded_vertex(indices: Option<&[u32]>, remap: &[u32], corner: usize) -> u32 {
    remap[raw_vertex(indices, corner) as usize]
}

/// Computes one tangent per triangle from the texture coordinate gradient.
///
/// The tangent direction is the surface direction along which the first texture
/// coordinate increases, scaled by the orientation sign in `w`. Triangles that
/// are degenerate in UV space or in position get `w = 0`.
fn compute_face_tangents(
    result: &mut [Tangent],
    triangle_count: usize,
    indices: Option<&[u32]>,
    positions: &Stream,
    uvs: &Stream,
) {
    for (triangle, tangent) in result.iter_mut().enumerate().take(triangle_count) {
        let a = raw_vertex(indices, triangle * 3);
        let b = raw_vertex(indices, triangle * 3 + 1);
        let c = raw_vertex(indices, triangle * 3 + 2);

        let pa = [
            positions.get(a, 0),
            positions.get(a, 1),
            positions.get(a, 2),
        ];
        let pb = [
            positions.get(b, 0),
            positions.get(b, 1),
            positions.get(b, 2),
        ];
        let pc = [
            positions.get(c, 0),
            positions.get(c, 1),
            positions.get(c, 2),
        ];

        let ta = [uvs.get(a, 0), uvs.get(a, 1)];
        let tb = [uvs.get(b, 0), uvs.get(b, 1)];
        let tc = [uvs.get(c, 0), uvs.get(c, 1)];

        let edge1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let edge2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let duv1 = [tb[0] - ta[0], tb[1] - ta[1]];
        let duv2 = [tc[0] - ta[0], tc[1] - ta[1]];

        let rx = duv2[1] * edge1[0] - duv1[1] * edge2[0];
        let ry = duv2[1] * edge1[1] - duv1[1] * edge2[1];
        let rz = duv2[1] * edge1[2] - duv1[1] * edge2[2];

        let det = duv1[0] * duv2[1] - duv1[1] * duv2[0];
        let mut w = if det == 0.0 {
            0.0
        } else if det > 0.0 {
            1.0
        } else {
            -1.0
        };

        // a triangle with a repeated position has no area, so treat it as
        // degenerate even when its UVs differ
        if pa == pb || pa == pc || pb == pc {
            w = 0.0;
        }

        let length = (rx * rx + ry * ry + rz * rz).sqrt();
        let scale = if length != 0.0 { w / length } else { 0.0 };

        *tangent = Tangent {
            x: rx * scale,
            y: ry * scale,
            z: rz * scale,
            w,
        };
    }
}

/// Hashes and compares vertices by their position, normal, and texture
/// coordinate, so that distinct indices with identical attributes weld together.
struct VertexHasher<'a> {
    positions: &'a Stream<'a>,
    normals: &'a Stream<'a>,
    uvs: &'a Stream<'a>,
}

impl VertexHasher<'_> {
    /// Mixes the attribute bits of a vertex into a 32-bit hash, normalizing
    /// negative zero to zero so that `+0` and `-0` weld.
    fn hash(&self, index: u32) -> u32 {
        let canonical = |bits: u32| if bits == 0x8000_0000 { 0 } else { bits };

        let mut x = canonical(self.positions.bits(index, 0));
        let mut y = canonical(self.positions.bits(index, 1));
        let mut z = canonical(self.positions.bits(index, 2));

        // spread entropy down so that integer-valued coordinates still differ in
        // the low bits the bucket index uses
        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        let normal = |component: usize| {
            let bits = self.normals.bits(index, component);
            if bits == 0x8000_0000 {
                0
            } else {
                bits >> 15
            }
        };
        x ^= normal(0);
        y ^= normal(1);
        z ^= normal(2);

        let mut w = (self.uvs.bits(index, 0) ^ self.uvs.bits(index, 1)) & 0x7fff_ffff;
        w ^= w >> 13;

        x.wrapping_mul(73856093)
            ^ y.wrapping_mul(19349663)
            ^ z.wrapping_mul(83492791)
            ^ w.wrapping_mul(50331653)
    }

    /// Reports whether two vertices have identical position, normal, and texture
    /// coordinate values.
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        (0..3).all(|c| self.positions.get(lhs, c) == self.positions.get(rhs, c))
            && (0..3).all(|c| self.normals.get(lhs, c) == self.normals.get(rhs, c))
            && (0..2).all(|c| self.uvs.get(lhs, c) == self.uvs.get(rhs, c))
    }
}

/// Smallest power of two at least `count + count / 4` for `count` entries, which
/// keeps the open-addressed table around 80 percent full.
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

/// Finds the slot for `key` in the open-addressed table, returning the index of
/// either the matching entry or the first empty slot. Uses quadratic probing.
fn hash_lookup(table: &[u32], hasher: &VertexHasher, key: u32) -> usize {
    let hashmod = table.len() - 1;
    let mut bucket = hasher.hash(key) as usize & hashmod;

    for probe in 0..=hashmod {
        let entry = table[bucket];
        if entry == u32::MAX || hasher.equal(entry, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full");
}

/// Builds a vertex remap that points every vertex at the first vertex with the
/// same position, normal, and texture coordinate.
fn build_vertex_remap(remap: &mut [u32], hasher: &VertexHasher, vertex_count: usize) {
    let mut table = vec![u32::MAX; hash_buckets(vertex_count)];

    for (index, slot) in remap.iter_mut().enumerate().take(vertex_count) {
        let index = index as u32;
        let bucket = hash_lookup(&table, hasher, index);

        if table[bucket] == u32::MAX {
            table[bucket] = index;
        }
        *slot = table[bucket];
    }
}

/// Maps each welded vertex to the triangle corners that reference it, with the
/// corner number (0, 1, 2) packed into the low two bits of each entry.
struct CornerAdjacency {
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl CornerAdjacency {
    /// Builds the corner grouping in compressed-row form by counting, taking a
    /// prefix sum, then scattering each corner into its welded vertex's group in
    /// triangle order.
    fn build(
        indices: Option<&[u32]>,
        index_count: usize,
        remap: &[u32],
        vertex_count: usize,
    ) -> Self {
        let face_count = index_count / 3;

        let mut counts = vec![0u32; vertex_count];
        for corner in 0..index_count {
            counts[welded_vertex(indices, remap, corner) as usize] += 1;
        }

        let mut offsets = vec![0u32; vertex_count + 1];
        let mut offset = 0u32;
        for vertex in 0..vertex_count {
            offsets[vertex] = offset;
            offset += counts[vertex];
        }
        offsets[vertex_count] = offset;
        debug_assert_eq!(offset as usize, index_count);

        let mut data = vec![0u32; index_count];
        let mut cursor = offsets[..vertex_count].to_vec();
        for triangle in 0..face_count {
            for corner in 0..3u32 {
                let vertex = welded_vertex(indices, remap, triangle * 3 + corner as usize) as usize;
                data[cursor[vertex] as usize] = ((triangle as u32) << 2) | corner;
                cursor[vertex] += 1;
            }
        }

        CornerAdjacency { offsets, data }
    }
}

/// Finds the representative of `index` in a union-find forest, halving the path
/// as it climbs so later lookups are shorter.
fn find_root(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }
    index
}

/// The next corner within a triangle, indexed so that `NEXT_CORNER[c]` and
/// `NEXT_CORNER[c + 1]` give the two corners following corner `c`.
const NEXT_CORNER: [usize; 4] = [1, 2, 0, 1];

/// Unions the tangent groups of corners around one welded vertex when their
/// triangles share an edge and their orientations are compatible.
///
/// `data` is one vertex's corner list. Two corners merge when their triangles
/// are edge-adjacent and their orientation signs do not conflict; degenerate
/// triangles (sign 0) inherit a neighbor's orientation through a separate
/// per-face union-find so the merge can be confirmed.
fn merge_tangent_groups(
    groups: &mut [u32],
    facegroups: &mut [u32],
    facesign: &mut [u8],
    data: &[u32],
    indices: Option<&[u32]>,
    remap: &[u32],
) {
    for i in 0..data.len() {
        let ti = data[i] >> 2;
        let ci = (data[i] & 3) as usize;
        let i_next = welded_vertex(indices, remap, ti as usize * 3 + NEXT_CORNER[ci]);
        let i_prev = welded_vertex(indices, remap, ti as usize * 3 + NEXT_CORNER[ci + 1]);

        for j in (i + 1)..data.len() {
            let tj = data[j] >> 2;
            let cj = (data[j] & 3) as usize;
            let j_next = welded_vertex(indices, remap, tj as usize * 3 + NEXT_CORNER[cj]);
            let j_prev = welded_vertex(indices, remap, tj as usize * 3 + NEXT_CORNER[cj + 1]);

            // adjacent across the shared edge, and the orientations are not in
            // direct conflict (sign mask 3 means one is +1 and one is -1)
            let adjacent = j_next == i_prev || j_prev == i_next;
            if adjacent && (facesign[ti as usize] | facesign[tj as usize]) != 3 {
                // when at least one triangle is degenerate, resolve its
                // orientation through the per-face groups before merging
                if (facesign[ti as usize] & facesign[tj as usize]) == 0 {
                    let root_i = find_root(facegroups, ti);
                    let root_j = find_root(facegroups, tj);

                    if root_i != root_j {
                        if (facesign[root_i as usize] | facesign[root_j as usize]) == 3 {
                            continue;
                        }
                        facegroups[root_j as usize] = root_i;
                        facesign[root_i as usize] |= facesign[root_j as usize];
                    }
                }

                let group_i = find_root(groups, ti * 3 + (data[i] & 3));
                let group_j = find_root(groups, tj * 3 + (data[j] & 3));
                if group_i != group_j {
                    groups[group_j as usize] = group_i;
                }
            }
        }
    }
}

/// Fast arccosine approximation accurate to about 5e-4, with the input clamped
/// into `[-1, 1]`.
//
// The 3.1415926 literal is this approximation's own half-turn constant, not pi;
// substituting std::f32::consts::PI would change the result bits, so the lint is
// a false positive here.
#[allow(clippy::approx_constant)]
fn approx_acos(x: f32) -> f32 {
    let ax = x.abs();
    let ax = if ax > 1.0 { 1.0 } else { ax };
    let polynomial = 1.570337 + ax * (-0.2053972 + ax * 0.05147786);
    let r = polynomial * (1.0 - ax).sqrt();
    if x < 0.0 {
        3.1415926 - r
    } else {
        r
    }
}

/// Mesh data the tangent accumulation reads alongside the per-corner state.
struct MeshRefs<'a> {
    indices: Option<&'a [u32]>,
    remap: &'a [u32],
    positions: &'a Stream<'a>,
    normals: &'a Stream<'a>,
}

/// Blends each face tangent into its corner group, weighted by the corner angle
/// (and triangle area unless [`TANGENT_COMPATIBLE`] is set), after reprojecting
/// the tangent into the vertex's tangent plane (perpendicular to its normal).
fn accumulate_tangent_groups(
    result: &mut [f32],
    groups: &[u32],
    face_tangents: &[Tangent],
    mesh: &MeshRefs,
    options: u32,
) {
    let face_count = groups.len() / 3;

    for triangle in 0..face_count {
        let tangent = face_tangents[triangle];
        if tangent.w == 0.0 {
            continue;
        }

        for k in 0..3 {
            let group = groups[triangle * 3 + k] as usize;

            let a = welded_vertex(mesh.indices, mesh.remap, triangle * 3 + k);
            let b = welded_vertex(mesh.indices, mesh.remap, triangle * 3 + NEXT_CORNER[k]);
            let c = welded_vertex(mesh.indices, mesh.remap, triangle * 3 + NEXT_CORNER[k + 1]);

            let pa = [
                mesh.positions.get(a, 0),
                mesh.positions.get(a, 1),
                mesh.positions.get(a, 2),
            ];
            let pb = [
                mesh.positions.get(b, 0),
                mesh.positions.get(b, 1),
                mesh.positions.get(b, 2),
            ];
            let pc = [
                mesh.positions.get(c, 0),
                mesh.positions.get(c, 1),
                mesh.positions.get(c, 2),
            ];
            let n = [
                mesh.normals.get(a, 0),
                mesh.normals.get(a, 1),
                mesh.normals.get(a, 2),
            ];

            // remove the normal component of the tangent so it lies in the
            // tangent plane
            let along_normal = tangent.x * n[0] + tangent.y * n[1] + tangent.z * n[2];
            let sx = tangent.x - n[0] * along_normal;
            let sy = tangent.y - n[1] * along_normal;
            let sz = tangent.z - n[2] * along_normal;
            let s_length = (sx * sx + sy * sy + sz * sz).sqrt();

            // project the two edges into the tangent plane and measure the angle
            // between them as the corner's weight
            let mut e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let mut e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let e1n = e1[0] * n[0] + e1[1] * n[1] + e1[2] * n[2];
            let e2n = e2[0] * n[0] + e2[1] * n[1] + e2[2] * n[2];
            e1 = [e1[0] - n[0] * e1n, e1[1] - n[1] * e1n, e1[2] - n[2] * e1n];
            e2 = [e2[0] - n[0] * e2n, e2[1] - n[1] * e2n, e2[2] - n[2] * e2n];

            let e1_sq = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
            let e2_sq = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
            let area = (e1_sq * e2_sq).sqrt();

            let cos_angle = (e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2])
                * (if area == 0.0 { 0.0 } else { 1.0 / area });
            let angle = approx_acos(cos_angle);

            let mut weight = angle * (if s_length == 0.0 { 0.0 } else { 1.0 / s_length });
            if options & TANGENT_COMPATIBLE == 0 {
                weight *= area;
            }

            result[group * 4] += sx * weight;
            result[group * 4 + 1] += sy * weight;
            result[group * 4 + 2] += sz * weight;
        }
    }
}

/// Generates a 4-component tangent per index from positions, normals, and
/// texture coordinates.
///
/// `result` holds `index_count * 4` floats, one `(x, y, z, w)` tangent per
/// index, where `index_count` is `result.len() / 4`. `indices` is the triangle
/// list, or `None` for an unindexed mesh (then `index_count` must equal
/// `vertex_count`). `positions`, `normals`, and `uvs` are the attribute streams;
/// position and normal strides must be in `12..=256` and the uv stride in
/// `8..=256`, all multiples of 4. `vertex_count` is the number of vertices.
/// `options` is a bit mask of [`TANGENT_COMPATIBLE`] and
/// [`TANGENT_ZERO_FALLBACK`].
pub fn generate_tangents(
    result: &mut [f32],
    indices: Option<&[u32]>,
    positions: VertexStream,
    normals: VertexStream,
    uvs: VertexStream,
    vertex_count: usize,
    options: u32,
) {
    let index_count = result.len() / 4;
    debug_assert!(indices.is_some() || index_count == vertex_count);
    debug_assert!(index_count.is_multiple_of(3));
    debug_assert!((12..=256).contains(&positions.stride) && positions.stride.is_multiple_of(4));
    debug_assert!((12..=256).contains(&normals.stride) && normals.stride.is_multiple_of(4));
    debug_assert!((8..=256).contains(&uvs.stride) && uvs.stride.is_multiple_of(4));

    let float_size = std::mem::size_of::<f32>();
    let positions = Stream {
        data: positions.data,
        stride_float: positions.stride / float_size,
    };
    let normals = Stream {
        data: normals.data,
        stride_float: normals.stride / float_size,
    };
    let uvs = Stream {
        data: uvs.data,
        stride_float: uvs.stride / float_size,
    };

    let face_count = index_count / 3;

    let hasher = VertexHasher {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
    };
    let mut remap = vec![0u32; vertex_count];
    build_vertex_remap(&mut remap, &hasher, vertex_count);

    let adjacency = CornerAdjacency::build(indices, index_count, &remap, vertex_count);

    let mut face_tangents = vec![Tangent::default(); face_count];
    compute_face_tangents(&mut face_tangents, face_count, indices, &positions, &uvs);

    // each corner starts in its own tangent group; adjacency merges them
    let mut groups: Vec<u32> = (0..index_count as u32).collect();

    // each face starts in its own orientation group, with a sign bitmask:
    // bit 0 means a +1 orientation is present, bit 1 a -1 orientation
    let mut facegroups: Vec<u32> = (0..face_count as u32).collect();
    let mut facesign = vec![0u8; face_count];
    for (sign, tangent) in facesign.iter_mut().zip(&face_tangents) {
        *sign = (if tangent.w > 0.0 { 1 } else { 0 }) | (if tangent.w < 0.0 { 2 } else { 0 });
    }

    for vertex in 0..vertex_count {
        let begin = adjacency.offsets[vertex] as usize;
        let end = adjacency.offsets[vertex + 1] as usize;
        if begin != end {
            merge_tangent_groups(
                &mut groups,
                &mut facegroups,
                &mut facesign,
                &adjacency.data[begin..end],
                indices,
                &remap,
            );
        }
    }

    for corner in 0..index_count {
        let root = find_root(&mut groups, corner as u32);
        groups[corner] = root;
    }

    result.fill(0.0);
    let mesh = MeshRefs {
        indices,
        remap: &remap,
        positions: &positions,
        normals: &normals,
    };
    accumulate_tangent_groups(result, &groups, &face_tangents, &mesh, options);

    // assign each face its orientation sign, canonicalizing a degenerate face to
    // -1 for consistency
    for triangle in 0..face_count {
        let root = find_root(&mut facegroups, triangle as u32) as usize;
        let w = if facesign[root] & 1 != 0 { 1.0 } else { -1.0 };
        result[(triangle * 3) * 4 + 3] = w;
        result[(triangle * 3 + 1) * 4 + 3] = w;
        result[(triangle * 3 + 2) * 4 + 3] = w;
    }

    // normalize the accumulated tangent of each group root
    for (corner, &group) in groups.iter().enumerate() {
        if group as usize != corner {
            continue;
        }
        let base = corner * 4;
        let length = (result[base] * result[base]
            + result[base + 1] * result[base + 1]
            + result[base + 2] * result[base + 2])
            .sqrt();
        let scale = if length == 0.0 { 0.0 } else { 1.0 / length };
        result[base] *= scale;
        result[base + 1] *= scale;
        result[base + 2] *= scale;

        if options & TANGENT_ZERO_FALLBACK == 0 && scale == 0.0 {
            result[base] = 1.0;
        }
    }

    // copy each non-root corner's tangent direction from its group root
    for (corner, &group) in groups.iter().enumerate() {
        let root = group as usize;
        if root != corner {
            let source = [result[root * 4], result[root * 4 + 1], result[root * 4 + 2]];
            result[corner * 4] = source[0];
            result[corner * 4 + 1] = source[1];
            result[corner * 4 + 2] = source[2];
        }
    }
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_generateTangents(
            result: *mut f32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            vertex_normals: *const f32,
            vertex_normals_stride: usize,
            vertex_uvs: *const f32,
            vertex_uvs_stride: usize,
            options: u32,
        );
    }

    /// Builds three attribute streams for `vertex_count` vertices, occasionally
    /// copying an earlier vertex so that welding and group merging are exercised.
    fn random_vertices(
        rng: &mut ChaCha8Rng,
        vertex_count: usize,
        pos_floats: usize,
        norm_floats: usize,
        uv_floats: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut positions = vec![0.0f32; pos_floats * vertex_count];
        let mut normals = vec![0.0f32; norm_floats * vertex_count];
        let mut uvs = vec![0.0f32; uv_floats * vertex_count];

        for vertex in 0..vertex_count {
            if vertex > 0 && rng.gen_bool(0.3) {
                let source = rng.gen_range(0..vertex);
                for c in 0..3 {
                    positions[vertex * pos_floats + c] = positions[source * pos_floats + c];
                    normals[vertex * norm_floats + c] = normals[source * norm_floats + c];
                }
                for c in 0..2 {
                    uvs[vertex * uv_floats + c] = uvs[source * uv_floats + c];
                }
            } else {
                for c in 0..3 {
                    positions[vertex * pos_floats + c] = rng.gen_range(-5.0f32..5.0);
                    normals[vertex * norm_floats + c] = rng.gen_range(-1.0f32..1.0);
                }
                for c in 0..2 {
                    uvs[vertex * uv_floats + c] = rng.gen_range(-2.0f32..2.0);
                }
            }
        }

        (positions, normals, uvs)
    }

    /// Checks `generate_tangents` against the C reference over indexed and
    /// unindexed meshes with random strides, welded vertices, and option flags,
    /// comparing every tangent component bit for bit.
    #[test]
    fn generate_tangents_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(70);
        for _ in 0..3000 {
            let pos_floats = rng.gen_range(3usize..=8);
            let norm_floats = rng.gen_range(3usize..=8);
            let uv_floats = rng.gen_range(2usize..=8);

            let indexed = rng.gen_bool(0.7);
            // an unindexed mesh requires index_count == vertex_count, so the
            // vertex count must itself be a multiple of 3
            let vertex_count = if indexed {
                rng.gen_range(3usize..=200)
            } else {
                rng.gen_range(1usize..=70) * 3
            };
            let (positions, normals, uvs) =
                random_vertices(&mut rng, vertex_count, pos_floats, norm_floats, uv_floats);

            let (indices, index_count) = if indexed {
                let triangle_count = rng.gen_range(1usize..=200);
                let indices: Vec<u32> = (0..triangle_count * 3)
                    .map(|_| rng.gen_range(0..vertex_count) as u32)
                    .collect();
                let count = indices.len();
                (Some(indices), count)
            } else {
                (None, vertex_count)
            };

            let options = rng.gen_range(0u32..4);

            let mut got = vec![0.0f32; index_count * 4];
            generate_tangents(
                &mut got,
                indices.as_deref(),
                VertexStream {
                    data: &positions,
                    stride: pos_floats * 4,
                },
                VertexStream {
                    data: &normals,
                    stride: norm_floats * 4,
                },
                VertexStream {
                    data: &uvs,
                    stride: uv_floats * 4,
                },
                vertex_count,
                options,
            );

            let mut want = vec![0.0f32; index_count * 4];
            let indices_ptr = indices.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
            unsafe {
                meshopt_generateTangents(
                    want.as_mut_ptr(),
                    indices_ptr,
                    index_count,
                    positions.as_ptr(),
                    vertex_count,
                    pos_floats * 4,
                    normals.as_ptr(),
                    norm_floats * 4,
                    uvs.as_ptr(),
                    uv_floats * 4,
                    options,
                )
            };

            for (g, w) in got.iter().zip(&want) {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "options={options} indexed={indexed}"
                );
            }
        }
    }
}
