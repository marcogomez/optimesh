//! Reordering of the vertex buffer so that vertices are laid out in the order
//! the index buffer first references them, which improves vertex fetch cache
//! locality on the GPU.

/// Builds the table that maps each old vertex to its new position when vertices
/// are reordered by first use.
///
/// Walking the index buffer in order, each vertex is assigned the next free
/// slot the first time it is seen. `remap[old] = new` for every referenced
/// vertex; vertices that no index touches keep the sentinel [`u32::MAX`]. The
/// return value is the number of distinct vertices used, which is the length of
/// the reordered vertex buffer the caller should build.
///
/// `remap` is the output table and its length is the vertex count. Every entry
/// of `indices` must be a valid index into it.
pub fn optimize_vertex_fetch_remap(remap: &mut [u32], indices: &[u32]) -> usize {
    let vertex_count = remap.len();
    remap.fill(u32::MAX);

    let mut next_vertex = 0u32;
    for &index in indices {
        debug_assert!((index as usize) < vertex_count);

        if remap[index as usize] == u32::MAX {
            remap[index as usize] = next_vertex;
            next_vertex += 1;
        }
    }

    next_vertex as usize
}

/// Reorders a vertex buffer by first use and rewrites the indices to match.
///
/// Each vertex is copied into `destination` the first time an index references
/// it, so the destination ends up in index-reference order, and `indices` is
/// rewritten in place to point at the new positions. The return value is the
/// number of vertices written, which is the meaningful length of `destination`.
///
/// Vertices are opaque blocks of `vertex_size` bytes. `vertices.len()` is
/// `vertex_count * vertex_size`, and `destination` must be at least that large.
/// `vertex_size` must be in `1..=256`. `destination` and `vertices` must be
/// distinct, non-overlapping slices; there is no in-place mode.
pub fn optimize_vertex_fetch(
    destination: &mut [u8],
    indices: &mut [u32],
    vertices: &[u8],
    vertex_size: usize,
) -> usize {
    debug_assert!((1..=256).contains(&vertex_size));

    let vertex_count = vertices.len() / vertex_size;
    let mut remap = vec![u32::MAX; vertex_count];

    let mut next_vertex = 0usize;
    for index in indices.iter_mut() {
        let old = *index as usize;
        debug_assert!(old < vertex_count);

        if remap[old] == u32::MAX {
            let to = next_vertex * vertex_size;
            let from = old * vertex_size;
            destination[to..to + vertex_size].copy_from_slice(&vertices[from..from + vertex_size]);

            remap[old] = next_vertex as u32;
            next_vertex += 1;
        }

        *index = remap[old];
    }

    next_vertex
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_optimizeVertexFetchRemap(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
        ) -> usize;
        fn meshopt_optimizeVertexFetch(
            destination: *mut u8,
            indices: *mut u32,
            index_count: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
        ) -> usize;
    }

    /// optimize_vertex_fetch_remap reproduces the C reference's first-use
    /// remap table and unique vertex count across random index buffers.
    #[test]
    fn optimize_vertex_fetch_remap_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(10);
        for _ in 0..5000 {
            let vertex_count = rng.gen_range(1usize..=128);
            let index_count = rng.gen_range(0usize..=400);
            let indices: Vec<u32> = (0..index_count)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();

            let mut remap_rs = vec![0u32; vertex_count];
            let count_rs = optimize_vertex_fetch_remap(&mut remap_rs, &indices);

            let mut remap_c = vec![0u32; vertex_count];
            let count_c = unsafe {
                meshopt_optimizeVertexFetchRemap(
                    remap_c.as_mut_ptr(),
                    indices.as_ptr(),
                    index_count,
                    vertex_count,
                )
            };

            assert_eq!(count_rs, count_c);
            assert_eq!(remap_rs, remap_c);
        }
    }

    /// optimize_vertex_fetch reproduces the C reference's reordered vertex
    /// bytes, rewritten index buffer, and returned count across random meshes
    /// and vertex sizes.
    #[test]
    fn optimize_vertex_fetch_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for _ in 0..2000 {
            let vertex_count = rng.gen_range(1usize..=64);
            let vertex_size = rng.gen_range(1usize..=64);
            let index_count = rng.gen_range(0usize..=200);

            let mut vertices = vec![0u8; vertex_count * vertex_size];
            rng.fill(&mut vertices[..]);
            let indices: Vec<u32> = (0..index_count)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();

            let mut dst_rs = vec![0u8; vertex_count * vertex_size];
            let mut idx_rs = indices.clone();
            let count_rs = optimize_vertex_fetch(&mut dst_rs, &mut idx_rs, &vertices, vertex_size);

            let mut dst_c = vec![0u8; vertex_count * vertex_size];
            let mut idx_c = indices.clone();
            let count_c = unsafe {
                meshopt_optimizeVertexFetch(
                    dst_c.as_mut_ptr(),
                    idx_c.as_mut_ptr(),
                    index_count,
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                )
            };

            assert_eq!(count_rs, count_c);
            assert_eq!(idx_rs, idx_c);
            assert_eq!(dst_rs, dst_c);
        }
    }
}
