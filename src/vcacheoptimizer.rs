//! Reordering of triangles to improve post-transform vertex cache hit rate, so
//! the GPU re-transforms each vertex as few times as possible.
//!
//! The greedy approach scores every vertex by how recently it was used and how
//! many unemitted triangles still need it, scores each triangle by the sum of
//! its vertex scores, and repeatedly emits the highest-scoring triangle. It is
//! based on Tom Forsyth, "Linear-Speed Vertex Cache Optimisation" (2006) and
//! Sander, Nehab and Barczak, "Fast Triangle Reordering for Vertex Locality and
//! Reduced Overdraw" (2007).

/// Largest cache position the score table accounts for; vertices further back
/// score as if uncached.
const CACHE_SIZE_MAX: usize = 16;
/// Largest live-triangle count the score table distinguishes; higher valences
/// are clamped to this.
const VALENCE_MAX: usize = 8;

/// Lookup tables that turn a vertex's cache position and remaining triangle
/// count into a score.
///
/// `cache[0]` is the score for a vertex not in the cache; `cache[1 + p]` is the
/// score at cache position `p`. `live[v]` is the contribution from having `v`
/// unemitted triangles still referencing the vertex (capped at the last entry).
/// The two contributions are summed.
#[derive(Debug, Clone, Copy)]
pub struct VertexScoreTable {
    /// Score by cache position, indexed as `cache[1 + position]`.
    pub cache: [f32; 1 + CACHE_SIZE_MAX],
    /// Score by remaining live-triangle count.
    pub live: [f32; 1 + VALENCE_MAX],
}

/// Score table tuned to minimize average cache miss ratio on GPUs with cache
/// behavior similar to current NVIDIA and AMD parts. This is the default.
pub const VERTEX_SCORE_TABLE: VertexScoreTable = VertexScoreTable {
    cache: [
        0.0, 0.779, 0.791, 0.789, 0.981, 0.843, 0.726, 0.847, 0.882, 0.867, 0.799, 0.642, 0.613,
        0.600, 0.568, 0.372, 0.234,
    ],
    live: [0.0, 0.995, 0.713, 0.450, 0.404, 0.059, 0.005, 0.147, 0.006],
};

/// Score table tuned to make the result compress well as a triangle strip,
/// trading some cache efficiency for smaller encoded size.
pub const VERTEX_SCORE_TABLE_STRIP: VertexScoreTable = VertexScoreTable {
    cache: [
        0.0, 1.000, 1.000, 1.000, 0.453, 0.561, 0.490, 0.459, 0.179, 0.526, 0.000, 0.227, 0.184,
        0.490, 0.112, 0.050, 0.131,
    ],
    live: [0.0, 0.956, 0.786, 0.577, 0.558, 0.618, 0.549, 0.499, 0.489],
};

/// Maps each vertex to the triangles that use it, stored compactly.
///
/// `data` holds triangle indices grouped by vertex; `offsets[v]` is where
/// vertex `v`'s group starts and `counts[v]` is its length. The cache optimizer
/// shrinks `counts` and compacts `data` in place as it emits triangles, so the
/// remaining count doubles as the live-triangle count for each vertex.
struct TriangleAdjacency {
    counts: Vec<u32>,
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl TriangleAdjacency {
    /// Builds the vertex-to-triangle grouping by counting references, taking a
    /// prefix sum for the group offsets, then scattering each triangle into its
    /// three vertices' groups. Triangles land in each group in increasing
    /// triangle order.
    fn build(indices: &[u32], vertex_count: usize) -> Self {
        let mut counts = vec![0u32; vertex_count];
        for &index in indices {
            debug_assert!((index as usize) < vertex_count);
            counts[index as usize] += 1;
        }

        let mut offsets = vec![0u32; vertex_count];
        let mut offset = 0u32;
        for (slot, &count) in offsets.iter_mut().zip(counts.iter()) {
            *slot = offset;
            offset += count;
        }
        debug_assert_eq!(offset as usize, indices.len());

        let mut data = vec![0u32; indices.len()];
        let mut cursor = offsets.clone();
        for (triangle, vertices) in indices.chunks_exact(3).enumerate() {
            for &index in vertices {
                data[cursor[index as usize] as usize] = triangle as u32;
                cursor[index as usize] += 1;
            }
        }

        TriangleAdjacency {
            counts,
            offsets,
            data,
        }
    }
}

/// Scores a vertex from its cache position and remaining triangle count.
///
/// `cache_position` is `-1` when the vertex is not cached, otherwise its slot.
/// `live_triangles` is the number of unemitted triangles still referencing it,
/// clamped to the table's last live entry.
fn vertex_score(table: &VertexScoreTable, cache_position: i32, live_triangles: u32) -> f32 {
    debug_assert!(cache_position >= -1 && cache_position < CACHE_SIZE_MAX as i32);

    let live_clamped = live_triangles.min(VALENCE_MAX as u32);
    table.cache[(1 + cache_position) as usize] + table.live[live_clamped as usize]
}

/// Reorders triangles for vertex cache efficiency using the default score
/// table.
///
/// `destination` receives the reordered indices and must be the same length as
/// `indices`, whose length must be a multiple of 3. `vertex_count` is the size
/// of the vertex range the indices address.
pub fn optimize_vertex_cache(destination: &mut [u32], indices: &[u32], vertex_count: usize) {
    optimize_vertex_cache_table(destination, indices, vertex_count, &VERTEX_SCORE_TABLE);
}

/// Reorders triangles using the strip-friendly score table, which produces an
/// order that encodes to a smaller index buffer. Arguments match
/// [`optimize_vertex_cache`].
pub fn optimize_vertex_cache_strip(destination: &mut [u32], indices: &[u32], vertex_count: usize) {
    optimize_vertex_cache_table(
        destination,
        indices,
        vertex_count,
        &VERTEX_SCORE_TABLE_STRIP,
    );
}

/// Reorders triangles for vertex cache efficiency using a caller-provided score
/// table.
///
/// This is the engine behind [`optimize_vertex_cache`] and
/// [`optimize_vertex_cache_strip`]; pass a custom [`VertexScoreTable`] to tune
/// the trade-off between cache hit rate and other goals. Arguments otherwise
/// match [`optimize_vertex_cache`].
pub fn optimize_vertex_cache_table(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    table: &VertexScoreTable,
) {
    debug_assert!(indices.len().is_multiple_of(3));

    if indices.is_empty() || vertex_count == 0 {
        return;
    }

    let cache_size = CACHE_SIZE_MAX;
    let face_count = indices.len() / 3;

    let TriangleAdjacency {
        mut counts,
        offsets,
        mut data,
    } = TriangleAdjacency::build(indices, vertex_count);

    let mut emitted_flags = vec![false; face_count];

    // counts is decremented as triangles are emitted, so it serves as the live
    // triangle count for every vertex from here on
    let mut vertex_scores: Vec<f32> = counts
        .iter()
        .map(|&live| vertex_score(table, -1, live))
        .collect();

    let mut triangle_scores: Vec<f32> = indices
        .chunks_exact(3)
        .map(|t| {
            vertex_scores[t[0] as usize]
                + vertex_scores[t[1] as usize]
                + vertex_scores[t[2] as usize]
        })
        .collect();

    // two ping-pong buffers holding the simulated cache; the new triangle's
    // three vertices go in front, then surviving entries, capped at cache_size
    let mut cache = [0u32; CACHE_SIZE_MAX + 4];
    let mut cache_new = [0u32; CACHE_SIZE_MAX + 4];
    let mut cache_count = 0usize;

    let mut current_triangle = 0u32;
    let mut input_cursor = 1usize;
    let mut output_triangle = 0usize;

    while current_triangle != u32::MAX {
        debug_assert!(output_triangle < face_count);
        let tri = current_triangle as usize;

        let a = indices[tri * 3];
        let b = indices[tri * 3 + 1];
        let c = indices[tri * 3 + 2];

        destination[output_triangle * 3] = a;
        destination[output_triangle * 3 + 1] = b;
        destination[output_triangle * 3 + 2] = c;
        output_triangle += 1;

        emitted_flags[tri] = true;
        triangle_scores[tri] = 0.0;

        let mut cache_write = 0usize;
        cache_new[cache_write] = a;
        cache_write += 1;
        cache_new[cache_write] = b;
        cache_write += 1;
        cache_new[cache_write] = c;
        cache_write += 1;

        for &index in &cache[..cache_count] {
            cache_new[cache_write] = index;
            // advance only when this old entry is not one of the new three, so a
            // repeat of a/b/c is dropped rather than kept
            cache_write += ((index != a) & (index != b) & (index != c)) as usize;
        }

        std::mem::swap(&mut cache, &mut cache_new);
        cache_count = cache_write.min(cache_size);

        // drop the emitted triangle from each of its vertices' adjacency lists
        // by swapping it with the last entry and shrinking the count, which also
        // updates the live triangle counts
        for k in 0..3 {
            let index = indices[tri * 3 + k] as usize;
            let base = offsets[index] as usize;
            let size = counts[index] as usize;
            for i in 0..size {
                if data[base + i] == current_triangle {
                    data[base + i] = data[base + size - 1];
                    counts[index] -= 1;
                    break;
                }
            }
        }

        let mut best_triangle = u32::MAX;
        let mut best_score = 0.0f32;

        for (slot, &index) in cache[..cache_write].iter().enumerate() {
            let index = index as usize;

            // a vertex with no remaining triangles can never be chosen again
            if counts[index] == 0 {
                continue;
            }

            let cache_position = if slot >= cache_size { -1 } else { slot as i32 };

            let score = vertex_score(table, cache_position, counts[index]);
            let score_diff = score - vertex_scores[index];
            vertex_scores[index] = score;

            let base = offsets[index] as usize;
            let size = counts[index] as usize;
            for &neighbor in &data[base..base + size] {
                let neighbor = neighbor as usize;
                debug_assert!(!emitted_flags[neighbor]);

                let neighbor_score = triangle_scores[neighbor] + score_diff;
                debug_assert!(neighbor_score > 0.0);

                if best_score < neighbor_score {
                    best_triangle = neighbor as u32;
                    best_score = neighbor_score;
                }
                triangle_scores[neighbor] = neighbor_score;
            }
        }

        // on a dead end, restart from the next triangle that has not been
        // emitted in input order
        current_triangle = best_triangle;
        if current_triangle == u32::MAX {
            while input_cursor < face_count && emitted_flags[input_cursor] {
                input_cursor += 1;
            }
            current_triangle = if input_cursor < face_count {
                input_cursor as u32
            } else {
                u32::MAX
            };
        }
    }

    debug_assert_eq!(output_triangle, face_count);
}

/// Reorders triangles for a fixed-size FIFO vertex cache rather than a scored
/// LRU one.
///
/// This models hardware with a simple first-in-first-out post-transform cache
/// of `cache_size` entries. It walks outward from a seed vertex, emitting each
/// unemitted triangle around it, then picks the next seed that makes the best
/// use of the vertices still in the cache. Arguments match
/// [`optimize_vertex_cache`], plus `cache_size` which must be at least 3.
pub fn optimize_vertex_cache_fifo(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    cache_size: u32,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!(cache_size >= 3);

    if indices.is_empty() || vertex_count == 0 {
        return;
    }

    let face_count = indices.len() / 3;

    let TriangleAdjacency {
        counts,
        offsets,
        data,
    } = TriangleAdjacency::build(indices, vertex_count);

    // unlike the scored variant, the FIFO path keeps the full adjacency counts
    // for traversal and tracks remaining triangles in a separate array
    let mut live_triangles = counts.clone();
    let mut cache_timestamps = vec![0u32; vertex_count];
    let mut emitted_flags = vec![false; face_count];

    // stack of recently emitted vertices, used to pick the next seed and to
    // recover from dead ends
    let mut dead_end = vec![0u32; indices.len()];
    let mut dead_end_top = 0usize;

    let mut current_vertex = 0u32;
    // start the clock one past the cache window so a never-stamped vertex
    // (timestamp 0) reads as outside the cache on its first use
    let mut timestamp = cache_size + 1;
    let mut input_cursor = 1usize;
    let mut output_triangle = 0usize;

    while current_vertex != u32::MAX {
        let candidates_begin = dead_end_top;

        let vertex = current_vertex as usize;
        let neighbors_begin = offsets[vertex] as usize;
        let neighbors_end = neighbors_begin + counts[vertex] as usize;

        for &neighbor in &data[neighbors_begin..neighbors_end] {
            let triangle = neighbor as usize;
            if emitted_flags[triangle] {
                continue;
            }

            let a = indices[triangle * 3];
            let b = indices[triangle * 3 + 1];
            let c = indices[triangle * 3 + 2];

            destination[output_triangle * 3] = a;
            destination[output_triangle * 3 + 1] = b;
            destination[output_triangle * 3 + 2] = c;
            output_triangle += 1;

            dead_end[dead_end_top] = a;
            dead_end[dead_end_top + 1] = b;
            dead_end[dead_end_top + 2] = c;
            dead_end_top += 3;

            live_triangles[a as usize] -= 1;
            live_triangles[b as usize] -= 1;
            live_triangles[c as usize] -= 1;

            for &index in &[a, b, c] {
                let index = index as usize;
                if timestamp.wrapping_sub(cache_timestamps[index]) > cache_size {
                    cache_timestamps[index] = timestamp;
                    timestamp = timestamp.wrapping_add(1);
                }
            }

            emitted_flags[triangle] = true;
        }

        let candidates_end = dead_end_top;

        current_vertex = next_vertex_neighbor(
            &dead_end[candidates_begin..candidates_end],
            &live_triangles,
            &cache_timestamps,
            timestamp,
            cache_size,
        );

        if current_vertex == u32::MAX {
            current_vertex = next_vertex_dead_end(
                &dead_end,
                &mut dead_end_top,
                &mut input_cursor,
                &live_triangles,
                vertex_count,
            );
        }
    }

    debug_assert_eq!(output_triangle, face_count);
}

/// Picks the most promising next seed vertex among the just-emitted neighbors.
///
/// A candidate is viable while it still has live triangles. It is preferred when
/// emitting its remaining triangles would not push it past the cache window, and
/// among those the one that has sat in the cache longest wins: it is closest to
/// eviction, so using its fan now reuses those cached vertices before they are
/// lost.
fn next_vertex_neighbor(
    candidates: &[u32],
    live_triangles: &[u32],
    cache_timestamps: &[u32],
    timestamp: u32,
    cache_size: u32,
) -> u32 {
    let mut best_candidate = u32::MAX;
    let mut best_priority = -1i32;

    for &candidate in candidates {
        let vertex = candidate as usize;
        if live_triangles[vertex] == 0 {
            continue;
        }

        let age = timestamp.wrapping_sub(cache_timestamps[vertex]);
        let projected = 2u32
            .wrapping_mul(live_triangles[vertex])
            .wrapping_add(timestamp)
            .wrapping_sub(cache_timestamps[vertex]);

        let priority = if projected <= cache_size {
            age as i32
        } else {
            0
        };

        if priority > best_priority {
            best_candidate = candidate;
            best_priority = priority;
        }
    }

    best_candidate
}

/// Finds a seed vertex when the local fan is exhausted, first by popping the
/// dead-end stack for a vertex that still has live triangles, then by scanning
/// forward through the vertex range in input order.
fn next_vertex_dead_end(
    dead_end: &[u32],
    dead_end_top: &mut usize,
    input_cursor: &mut usize,
    live_triangles: &[u32],
    vertex_count: usize,
) -> u32 {
    while *dead_end_top > 0 {
        *dead_end_top -= 1;
        let vertex = dead_end[*dead_end_top];
        if live_triangles[vertex as usize] > 0 {
            return vertex;
        }
    }

    while *input_cursor < vertex_count {
        if live_triangles[*input_cursor] > 0 {
            return *input_cursor as u32;
        }
        *input_cursor += 1;
    }

    u32::MAX
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_optimizeVertexCache(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
        );
        fn meshopt_optimizeVertexCacheStrip(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
        );
        fn meshopt_optimizeVertexCacheFifo(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            cache_size: u32,
        );
    }

    /// Builds a random triangle mesh whose triangles share vertices, so the
    /// optimizer has real adjacency to traverse.
    fn random_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, usize) {
        let vertex_count = rng.gen_range(3usize..=400);
        let triangle_count = rng.gen_range(0usize..=600);
        let mut indices = Vec::with_capacity(triangle_count * 3);
        for _ in 0..triangle_count {
            for _ in 0..3 {
                indices.push(rng.gen_range(0..vertex_count) as u32);
            }
        }
        (indices, vertex_count)
    }

    /// optimize_vertex_cache with the default score table reproduces the C
    /// reference's exact triangle reordering across random meshes.
    #[test]
    fn optimize_vertex_cache_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(30);
        for _ in 0..6000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let mut got = vec![0u32; indices.len()];
            optimize_vertex_cache(&mut got, &indices, vertex_count);
            let mut want = vec![0u32; indices.len()];
            unsafe {
                meshopt_optimizeVertexCache(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                )
            };
            assert_eq!(got, want);
        }
    }

    /// optimize_vertex_cache_strip with the strip-friendly score table
    /// reproduces the C reference's triangle reordering across random meshes.
    #[test]
    fn optimize_vertex_cache_strip_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        for _ in 0..6000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let mut got = vec![0u32; indices.len()];
            optimize_vertex_cache_strip(&mut got, &indices, vertex_count);
            let mut want = vec![0u32; indices.len()];
            unsafe {
                meshopt_optimizeVertexCacheStrip(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                )
            };
            assert_eq!(got, want);
        }
    }

    /// optimize_vertex_cache_fifo reproduces the C reference's triangle
    /// reordering across random meshes and FIFO cache sizes of 3 to 24.
    #[test]
    fn optimize_vertex_cache_fifo_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(32);
        for _ in 0..6000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let cache_size = rng.gen_range(3u32..=24);
            let mut got = vec![0u32; indices.len()];
            optimize_vertex_cache_fifo(&mut got, &indices, vertex_count, cache_size);
            let mut want = vec![0u32; indices.len()];
            unsafe {
                meshopt_optimizeVertexCacheFifo(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    cache_size,
                )
            };
            assert_eq!(got, want);
        }
    }
}
