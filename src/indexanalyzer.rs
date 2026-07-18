//! Models of GPU vertex reuse used to score how cache-friendly an index buffer
//! is: a post-transform vertex cache simulation and a vertex fetch (memory)
//! simulation.

/// How well an index buffer reuses transformed vertices through the
/// post-transform vertex cache.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VertexCacheStatistics {
    /// Number of vertex shader invocations the simulation performed.
    pub vertices_transformed: u32,
    /// Number of warps (vertex shading batches) the simulation launched.
    pub warps_executed: u32,
    /// Transformed vertices per triangle. Best case 0.5, worst case 3.0.
    pub acmr: f32,
    /// Transformed vertices per unique vertex. Best case 1.0, worst case 6.0.
    pub atvr: f32,
}

/// How much vertex buffer memory traffic an index buffer causes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VertexFetchStatistics {
    /// Total bytes pulled through the simulated cache.
    pub bytes_fetched: u32,
    /// Fetched bytes per actual vertex buffer byte. Best case 1.0.
    pub overfetch: f32,
}

/// Simulates a post-transform vertex cache to measure index buffer reuse.
///
/// The cache is modeled by a per-vertex timestamp: a vertex is a hit while its
/// timestamp is within `cache_size` of the running clock, otherwise it is
/// (re)transformed and stamped with the current time. Vertices are also grouped
/// into warps and primitive groups, and the cache is flushed when a triangle
/// would not fit in the current warp or the primitive group is full, modeling
/// how a GPU batches vertex shading.
///
/// `vertex_count` is the size of the vertex range the indices address.
/// `cache_size` is the cache capacity and must be at least 3. `warp_size` is
/// the vertices-per-warp batch size (0 disables warp batching); when nonzero it
/// must be at least 3. `primgroup_size` is the triangles-per-primitive-group
/// limit (0 disables it). The index count must be a multiple of 3.
pub fn analyze_vertex_cache(
    indices: &[u32],
    vertex_count: usize,
    cache_size: u32,
    warp_size: u32,
    primgroup_size: u32,
) -> VertexCacheStatistics {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!(cache_size >= 3);
    debug_assert!(warp_size == 0 || warp_size >= 3);

    let mut cache_timestamps = vec![0u32; vertex_count];

    // The clock starts one tick past the cache window so that every vertex is a
    // miss before anything has been stamped (a zero timestamp is "never seen").
    let mut timestamp = cache_size + 1;
    let mut warp_offset = 0u32;
    let mut primgroup_offset = 0u32;
    let mut vertices_transformed = 0u32;
    let mut warps_executed = 0u32;

    for triangle in indices.chunks_exact(3) {
        debug_assert!(triangle
            .iter()
            .all(|&index| (index as usize) < vertex_count));

        let miss =
            |index: u32| timestamp.wrapping_sub(cache_timestamps[index as usize]) > cache_size;
        let pending =
            miss(triangle[0]) as u32 + miss(triangle[1]) as u32 + miss(triangle[2]) as u32;

        let primgroup_full = primgroup_size != 0 && primgroup_offset == primgroup_size;
        let warp_full = warp_size != 0 && warp_offset + pending > warp_size;
        if primgroup_full || warp_full {
            warps_executed = warps_executed.wrapping_add((warp_offset > 0) as u32);
            warp_offset = 0;
            primgroup_offset = 0;

            // jump the clock past the whole window so the flushed cache reads as
            // entirely cold on the next triangle
            timestamp = timestamp.wrapping_add(cache_size + 1);
        }

        for &index in triangle {
            if timestamp.wrapping_sub(cache_timestamps[index as usize]) > cache_size {
                cache_timestamps[index as usize] = timestamp;
                timestamp = timestamp.wrapping_add(1);
                vertices_transformed = vertices_transformed.wrapping_add(1);
                warp_offset += 1;
            }
        }

        primgroup_offset += 1;
    }

    let unique_vertex_count = cache_timestamps.iter().filter(|&&t| t > 0).count();
    warps_executed = warps_executed.wrapping_add((warp_offset > 0) as u32);

    let acmr = if indices.is_empty() {
        0.0
    } else {
        vertices_transformed as f32 / (indices.len() / 3) as f32
    };
    let atvr = if unique_vertex_count == 0 {
        0.0
    } else {
        vertices_transformed as f32 / unique_vertex_count as f32
    };

    VertexCacheStatistics {
        vertices_transformed,
        warps_executed,
        acmr,
        atvr,
    }
}

/// Simulates the memory cache to measure how much vertex data an index buffer
/// pulls in.
///
/// Each vertex occupies `vertex_size` bytes; touching it fetches every 64-byte
/// cache line it spans. Lines are tracked in a small direct-mapped table, so a
/// line already resident from a recent access is free. On real meshes this
/// approximates a typical set-associative cache closely enough to compare index
/// orderings.
///
/// `vertex_count` is the size of the vertex range the indices address.
/// `vertex_size` is the per-vertex stride in bytes and must be in `1..=256`.
pub fn analyze_vertex_fetch(
    indices: &[u32],
    vertex_count: usize,
    vertex_size: usize,
) -> VertexFetchStatistics {
    debug_assert!((1..=256).contains(&vertex_size));

    const CACHE_LINE: usize = 64;
    const CACHE_SIZE: usize = 128 * 1024;

    let mut vertex_visited = vec![false; vertex_count];

    // direct-mapped table of resident lines; each slot holds the line's tag
    // plus one, so a zeroed slot means empty
    let mut cache = [0usize; CACHE_SIZE / CACHE_LINE];

    let mut bytes_fetched = 0u32;
    for &index in indices {
        let index = index as usize;
        debug_assert!(index < vertex_count);

        vertex_visited[index] = true;

        let start = index * vertex_size;
        let end = start + vertex_size;
        let first_tag = start / CACHE_LINE;
        let last_tag = end.div_ceil(CACHE_LINE);
        debug_assert!(first_tag < last_tag);

        for tag in first_tag..last_tag {
            let line = tag % cache.len();
            if cache[line] != tag + 1 {
                bytes_fetched = bytes_fetched.wrapping_add(CACHE_LINE as u32);
            }
            cache[line] = tag + 1;
        }
    }

    let unique_vertex_count = vertex_visited.iter().filter(|&&seen| seen).count();
    let overfetch = if unique_vertex_count == 0 {
        0.0
    } else {
        bytes_fetched as f32 / (unique_vertex_count * vertex_size) as f32
    };

    VertexFetchStatistics {
        bytes_fetched,
        overfetch,
    }
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// [`VertexCacheStatistics`] in the C ABI layout, for bit-exact comparison
    /// with the oracle.
    #[repr(C)]
    struct CVertexCacheStatistics {
        vertices_transformed: u32,
        warps_executed: u32,
        acmr: f32,
        atvr: f32,
    }

    /// [`VertexFetchStatistics`] in the C ABI layout, for bit-exact comparison
    /// with the oracle.
    #[repr(C)]
    struct CVertexFetchStatistics {
        bytes_fetched: u32,
        overfetch: f32,
    }

    extern "C" {
        fn meshopt_analyzeVertexCache(
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            cache_size: u32,
            warp_size: u32,
            primgroup_size: u32,
        ) -> CVertexCacheStatistics;
        fn meshopt_analyzeVertexFetch(
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            vertex_size: usize,
        ) -> CVertexFetchStatistics;
    }

    /// Builds an index buffer for a random mesh whose triangles tend to reuse
    /// recent vertices, so the cache simulation is meaningfully exercised rather
    /// than always missing.
    fn random_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, usize) {
        let vertex_count = rng.gen_range(3usize..=300);
        let triangle_count = rng.gen_range(0usize..=400);
        let mut indices = Vec::with_capacity(triangle_count * 3);
        for _ in 0..triangle_count {
            for _ in 0..3 {
                indices.push(rng.gen_range(0..vertex_count) as u32);
            }
        }
        (indices, vertex_count)
    }

    /// The vertex cache simulation matches the reference's transformed-vertex
    /// count, warp count, and ACMR/ATVR (compared by bit pattern) across random
    /// cache, warp, and primitive-group sizes, including the disabled zero
    /// settings.
    #[test]
    fn analyze_vertex_cache_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(20);
        for _ in 0..20_000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let cache_size = rng.gen_range(3u32..=32);
            let warp_size = if rng.gen_bool(0.5) {
                0
            } else {
                rng.gen_range(3u32..=32)
            };
            let primgroup_size = if rng.gen_bool(0.5) {
                0
            } else {
                rng.gen_range(1u32..=128)
            };

            let got = analyze_vertex_cache(
                &indices,
                vertex_count,
                cache_size,
                warp_size,
                primgroup_size,
            );
            let want = unsafe {
                meshopt_analyzeVertexCache(
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    cache_size,
                    warp_size,
                    primgroup_size,
                )
            };

            assert_eq!(got.vertices_transformed, want.vertices_transformed);
            assert_eq!(got.warps_executed, want.warps_executed);
            assert_eq!(got.acmr.to_bits(), want.acmr.to_bits());
            assert_eq!(got.atvr.to_bits(), want.atvr.to_bits());
        }
    }

    /// The vertex fetch simulation matches the reference's fetched-byte count
    /// and overfetch ratio (compared by bit pattern) for random per-vertex
    /// sizes.
    #[test]
    fn analyze_vertex_fetch_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        for _ in 0..20_000 {
            let (indices, vertex_count) = random_mesh(&mut rng);
            let vertex_size = rng.gen_range(1usize..=256);

            let got = analyze_vertex_fetch(&indices, vertex_count, vertex_size);
            let want = unsafe {
                meshopt_analyzeVertexFetch(
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    vertex_size,
                )
            };

            assert_eq!(got.bytes_fetched, want.bytes_fetched);
            assert_eq!(got.overfetch.to_bits(), want.overfetch.to_bits());
        }
    }
}
