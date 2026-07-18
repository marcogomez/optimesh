//! Reordering of triangles to reduce overdraw while keeping the vertex cache
//! benefit of a prior cache optimization pass.
//!
//! The index buffer is split into clusters at points where the vertex cache
//! would naturally flush, and each cluster is further subdivided (bounded by
//! `threshold`) so its pieces reach a target cache-miss ratio. Those pieces are
//! sorted roughly front to back along their average facing direction and
//! concatenated in that order. Within a piece the original triangle order (and
//! its cache locality) is preserved. It is based on Sander, Nehab and Barczak,
//! "Fast Triangle Reordering for Vertex Locality and Reduced Overdraw" (2007).

use crate::quantization::quantize_unorm;

/// Number of bits the cluster sort key is quantized to, which also sizes the
/// counting-sort histogram.
const SORT_BITS: usize = 11;
/// Number of histogram buckets for the counting sort.
const HISTOGRAM_SIZE: usize = 1 << SORT_BITS;

/// Simulated vertex cache size used to decide where clusters break.
const CACHE_SIZE: u32 = 16;

/// Brings the three vertices of a triangle through the simulated cache and
/// returns how many of them were misses.
///
/// A vertex is a miss when its last-touch timestamp is older than the cache
/// window; touching it stamps it with the current clock and advances the clock.
/// The clock is shared state across calls, so it is taken by reference.
fn update_cache(
    a: u32,
    b: u32,
    c: u32,
    cache_size: u32,
    cache_timestamps: &mut [u32],
    timestamp: &mut u32,
) -> u32 {
    let mut misses = 0;
    for vertex in [a, b, c] {
        let vertex = vertex as usize;
        if (*timestamp).wrapping_sub(cache_timestamps[vertex]) > cache_size {
            cache_timestamps[vertex] = *timestamp;
            *timestamp = timestamp.wrapping_add(1);
            misses += 1;
        }
    }
    misses
}

/// Finds the hard cluster boundaries: triangles where all three vertices miss
/// the cache, which marks the start of a disconnected patch.
///
/// The first triangle always starts a cluster. `destination` receives the
/// triangle index that begins each cluster and must hold at least one entry per
/// triangle. Returns the number of clusters found.
fn generate_hard_boundaries(
    destination: &mut [u32],
    indices: &[u32],
    cache_size: u32,
    cache_timestamps: &mut [u32],
) -> usize {
    cache_timestamps.fill(0);
    let mut timestamp = cache_size + 1;

    let mut result = 0;
    for (triangle, vertices) in indices.chunks_exact(3).enumerate() {
        let misses = update_cache(
            vertices[0],
            vertices[1],
            vertices[2],
            cache_size,
            cache_timestamps,
            &mut timestamp,
        );

        if triangle == 0 || misses == 3 {
            destination[result] = triangle as u32;
            result += 1;
        }
    }

    result
}

/// Subdivides each hard cluster into smaller clusters that each reach a target
/// average cache miss ratio, so the later front-to-back sort has finer-grained
/// pieces to reorder.
///
/// `clusters` is the hard boundary list in triangle units. `threshold` scales
/// each hard cluster's own miss ratio into the target the subdivisions aim for.
/// `destination` receives the triangle index that begins each resulting cluster.
/// Returns the number of clusters produced.
fn generate_soft_boundaries(
    destination: &mut [u32],
    indices: &[u32],
    clusters: &[u32],
    cache_size: u32,
    threshold: f32,
    cache_timestamps: &mut [u32],
) -> usize {
    cache_timestamps.fill(0);
    let mut timestamp = 0u32;

    let face_count = indices.len() / 3;
    let cluster_count = clusters.len();
    let mut result = 0;

    for cluster in 0..cluster_count {
        let start = clusters[cluster] as usize;
        let end = if cluster + 1 < cluster_count {
            clusters[cluster + 1] as usize
        } else {
            face_count
        };

        // measure this hard cluster's overall miss ratio on a cold cache
        timestamp = timestamp.wrapping_add(cache_size + 1);
        let mut cluster_misses = 0u32;
        for triangle in start..end {
            cluster_misses += update_cache(
                indices[triangle * 3],
                indices[triangle * 3 + 1],
                indices[triangle * 3 + 2],
                cache_size,
                cache_timestamps,
                &mut timestamp,
            );
        }
        let cluster_threshold = threshold * (cluster_misses as f32 / (end - start) as f32);

        // the first subdivision always begins at the hard boundary
        destination[result] = start as u32;
        result += 1;

        // walk the cluster again, cutting a new subdivision each time the
        // running miss ratio drops to the target
        timestamp = timestamp.wrapping_add(cache_size + 1);
        let mut running_misses = 0u32;
        let mut running_faces = 0u32;
        for triangle in start..end {
            running_misses += update_cache(
                indices[triangle * 3],
                indices[triangle * 3 + 1],
                indices[triangle * 3 + 2],
                cache_size,
                cache_timestamps,
                &mut timestamp,
            );
            running_faces += 1;

            if running_misses as f32 / running_faces as f32 <= cluster_threshold {
                destination[result] = (triangle + 1) as u32;
                result += 1;
                timestamp = timestamp.wrapping_add(cache_size + 1);
                running_misses = 0;
                running_faces = 0;
            }
        }

        // the trailing subdivision tends to be a poor leftover, so fold it back
        // into the previous one by dropping the boundary just added; if the
        // cluster happened to end exactly on a cut, that added a boundary at
        // `end` which this also removes
        if destination[result - 1] != start as u32 {
            result -= 1;
        }
    }

    result
}

/// Computes the front-to-back sort value for each cluster.
///
/// Each cluster gets an area-weighted centroid and an average face normal; the
/// sort value is the signed distance of that centroid from the mesh centroid
/// along the normal, so clusters facing outward from the mesh center sort
/// differently from those facing inward. `vertex_stride_float` is the per-vertex
/// position stride in floats.
fn calculate_sort_data(
    sort_data: &mut [f32],
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_stride_float: usize,
    clusters: &[u32],
) {
    let position = |vertex: usize| -> [f32; 3] {
        let base = vertex_stride_float * vertex;
        [
            vertex_positions[base],
            vertex_positions[base + 1],
            vertex_positions[base + 2],
        ]
    };

    let mut mesh_centroid = [0.0f32; 3];
    for vertex in 0..vertex_count {
        let p = position(vertex);
        mesh_centroid[0] += p[0];
        mesh_centroid[1] += p[1];
        mesh_centroid[2] += p[2];
    }
    for axis in &mut mesh_centroid {
        *axis /= vertex_count as f32;
    }

    let cluster_count = clusters.len();
    for cluster in 0..cluster_count {
        let begin = clusters[cluster] as usize * 3;
        let end = if cluster + 1 < cluster_count {
            clusters[cluster + 1] as usize * 3
        } else {
            indices.len()
        };

        let mut cluster_area = 0.0f32;
        let mut cluster_centroid = [0.0f32; 3];
        let mut cluster_normal = [0.0f32; 3];

        for triangle in indices[begin..end].chunks_exact(3) {
            let p0 = position(triangle[0] as usize);
            let p1 = position(triangle[1] as usize);
            let p2 = position(triangle[2] as usize);

            let edge1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let edge2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

            let normal_x = edge1[1] * edge2[2] - edge1[2] * edge2[1];
            let normal_y = edge1[2] * edge2[0] - edge1[0] * edge2[2];
            let normal_z = edge1[0] * edge2[1] - edge1[1] * edge2[0];

            // the cross product length is twice the triangle area, used here as
            // the centroid weight and accumulated as the cluster's total
            let area = (normal_x * normal_x + normal_y * normal_y + normal_z * normal_z).sqrt();

            cluster_centroid[0] += (p0[0] + p1[0] + p2[0]) * (area / 3.0);
            cluster_centroid[1] += (p0[1] + p1[1] + p2[1]) * (area / 3.0);
            cluster_centroid[2] += (p0[2] + p1[2] + p2[2]) * (area / 3.0);
            cluster_normal[0] += normal_x;
            cluster_normal[1] += normal_y;
            cluster_normal[2] += normal_z;
            cluster_area += area;
        }

        let inv_cluster_area = if cluster_area == 0.0 {
            0.0
        } else {
            1.0 / cluster_area
        };
        cluster_centroid[0] *= inv_cluster_area;
        cluster_centroid[1] *= inv_cluster_area;
        cluster_centroid[2] *= inv_cluster_area;

        let normal_length = (cluster_normal[0] * cluster_normal[0]
            + cluster_normal[1] * cluster_normal[1]
            + cluster_normal[2] * cluster_normal[2])
            .sqrt();
        let inv_normal_length = if normal_length == 0.0 {
            0.0
        } else {
            1.0 / normal_length
        };
        cluster_normal[0] *= inv_normal_length;
        cluster_normal[1] *= inv_normal_length;
        cluster_normal[2] *= inv_normal_length;

        let centroid_vector = [
            cluster_centroid[0] - mesh_centroid[0],
            cluster_centroid[1] - mesh_centroid[1],
            cluster_centroid[2] - mesh_centroid[2],
        ];

        sort_data[cluster] = centroid_vector[0] * cluster_normal[0]
            + centroid_vector[1] * cluster_normal[1]
            + centroid_vector[2] * cluster_normal[2];
    }
}

/// Produces the cluster visitation order by sorting the per-cluster sort values
/// with a fixed-point counting sort.
///
/// Sort values are normalized against their peak magnitude and flipped (high
/// dot product comes first), quantized to [`SORT_BITS`] bits, then ordered with
/// a stable counting sort. `sort_order[i]` is the cluster to emit i-th.
fn calculate_sort_order_radix(sort_order: &mut [u32], sort_data: &[f32]) {
    let cluster_count = sort_data.len();

    let mut sort_data_max = 1e-3f32;
    for &value in sort_data {
        let magnitude = value.abs();
        if sort_data_max < magnitude {
            sort_data_max = magnitude;
        }
    }

    let mut sort_keys = vec![0u16; cluster_count];
    for (key, &value) in sort_keys.iter_mut().zip(sort_data) {
        let normalized = 0.5 - 0.5 * (value / sort_data_max);
        *key = (quantize_unorm(normalized, SORT_BITS as u32) & ((1 << SORT_BITS) - 1)) as u16;
    }

    let mut histogram = [0u32; HISTOGRAM_SIZE];
    for &key in &sort_keys {
        histogram[key as usize] += 1;
    }

    // turn counts into starting offsets (exclusive prefix sum)
    let mut histogram_sum = 0u32;
    for bucket in &mut histogram {
        let count = *bucket;
        *bucket = histogram_sum;
        histogram_sum += count;
    }
    debug_assert_eq!(histogram_sum as usize, cluster_count);

    for (cluster, &key) in sort_keys.iter().enumerate() {
        sort_order[histogram[key as usize] as usize] = cluster as u32;
        histogram[key as usize] += 1;
    }
}

/// Reorders triangles to reduce overdraw.
///
/// `destination` receives the reordered indices and must match `indices` in
/// length, which must be a multiple of 3. `vertex_positions` holds the vertex
/// positions with a stride of `vertex_positions_stride` bytes (in `12..=256`
/// and a multiple of 4); only the first three floats of each vertex are read.
/// `vertex_count` is the number of vertices. `threshold` (at least 1.0) bounds
/// how much vertex cache efficiency may degrade in exchange for less overdraw:
/// 1.0 permits no degradation, larger values allow finer cluster subdivision
/// and reorder front to back more aggressively. Triangles are reordered at every
/// threshold; the value does not preserve the input order.
pub fn optimize_overdraw(
    destination: &mut [u32],
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
    threshold: f32,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));

    if indices.is_empty() || vertex_count == 0 {
        return;
    }

    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();
    let face_count = indices.len() / 3;

    let mut cache_timestamps = vec![0u32; vertex_count];

    let mut hard_clusters = vec![0u32; face_count];
    let hard_cluster_count = generate_hard_boundaries(
        &mut hard_clusters,
        indices,
        CACHE_SIZE,
        &mut cache_timestamps,
    );

    let mut soft_clusters = vec![0u32; face_count + 1];
    let soft_cluster_count = generate_soft_boundaries(
        &mut soft_clusters,
        indices,
        &hard_clusters[..hard_cluster_count],
        CACHE_SIZE,
        threshold,
        &mut cache_timestamps,
    );
    let clusters = &soft_clusters[..soft_cluster_count];
    let cluster_count = soft_cluster_count;

    let mut sort_data = vec![0.0f32; cluster_count];
    calculate_sort_data(
        &mut sort_data,
        indices,
        vertex_positions,
        vertex_count,
        vertex_stride_float,
        clusters,
    );

    let mut sort_order = vec![0u32; cluster_count];
    calculate_sort_order_radix(&mut sort_order, &sort_data);

    let mut offset = 0usize;
    for &cluster in &sort_order {
        let cluster = cluster as usize;
        let begin = clusters[cluster] as usize * 3;
        let end = if cluster + 1 < cluster_count {
            clusters[cluster + 1] as usize * 3
        } else {
            indices.len()
        };

        destination[offset..offset + (end - begin)].copy_from_slice(&indices[begin..end]);
        offset += end - begin;
    }

    debug_assert_eq!(offset, indices.len());
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_optimizeOverdraw(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            threshold: f32,
        );
    }

    /// Checks `optimize_overdraw` against the C reference over random meshes,
    /// strides, and thresholds, comparing the reordered index buffers.
    #[test]
    fn optimize_overdraw_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(40);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(3usize..=200);
            let stride_floats = rng.gen_range(3usize..=8);
            let stride_bytes = stride_floats * std::mem::size_of::<f32>();

            let mut positions = vec![0.0f32; stride_floats * vertex_count];
            for value in &mut positions {
                *value = rng.gen_range(-10.0f32..10.0);
            }

            let triangle_count = rng.gen_range(1usize..=300);
            let indices: Vec<u32> = (0..triangle_count * 3)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();

            let threshold = rng.gen_range(1.0f32..3.0);

            let mut got = vec![0u32; indices.len()];
            optimize_overdraw(
                &mut got,
                &indices,
                &positions,
                vertex_count,
                stride_bytes,
                threshold,
            );

            let mut want = vec![0u32; indices.len()];
            unsafe {
                meshopt_optimizeOverdraw(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride_bytes,
                    threshold,
                )
            };

            assert_eq!(got, want);
        }
    }
}
