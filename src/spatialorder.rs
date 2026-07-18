//! Spatial reordering of vertices and triangles along a space-filling curve,
//! plus a median-split spatial clustering of points.
//!
//! Ordering geometry so that nearby elements are nearby in memory improves
//! locality for later passes and rendering. The Morton-code spreading uses the
//! technique from Fabian Giesen, "Decoding Morton codes" (2009).

/// Spreads the low 20 bits of `x` apart so each input bit lands every third bit
/// of the output, leaving two zero bits between them.
///
/// Interleaving three such spread coordinates (one shifted by 0, 1, and 2)
/// produces a 60-bit Morton code where consecutive code values trace a
/// space-filling curve through the volume.
fn part_1_by_2(mut x: u64) -> u64 {
    x &= 0x000fffff;
    x = (x ^ (x << 32)) & 0x000f00000000ffff;
    x = (x ^ (x << 16)) & 0x000f0000ff0000ff;
    x = (x ^ (x << 8)) & 0x000f00f00f00f00f;
    x = (x ^ (x << 4)) & 0x00c30c30c30c30c3;
    x = (x ^ (x << 2)) & 0x0249249249249249;
    x
}

/// Computes a per-vertex spatial sort key.
///
/// Each position is mapped into the mesh bounding box, rescaled so the largest
/// axis spans 16 bits, and turned into either an interleaved Morton code
/// (`morton` true) or a plain key with each axis packed into its own 20-bit
/// field (`morton` false). `vertex_stride_float` is the position stride in
/// floats.
fn compute_order(
    result: &mut [u64],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_stride_float: usize,
    morton: bool,
) {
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

    let scale = if extent == 0.0 { 0.0 } else { 65535.0 / extent };

    for (vertex, slot) in result.iter_mut().enumerate() {
        let base = vertex * vertex_stride_float;
        let x = ((vertex_positions[base] - min[0]) * scale + 0.5) as i32 as u64;
        let y = ((vertex_positions[base + 1] - min[1]) * scale + 0.5) as i32 as u64;
        let z = ((vertex_positions[base + 2] - min[2]) * scale + 0.5) as i32 as u64;

        *slot = if morton {
            part_1_by_2(x) | (part_1_by_2(y) << 1) | (part_1_by_2(z) << 2)
        } else {
            x | (y << 20) | (z << 40)
        };
    }
}

/// Stable counting sort over 10-bit keys.
///
/// `source` is the current order; `keys[v]` is the 10-bit key of vertex `v`.
/// The reordered indices are written to `destination`. Equal keys keep their
/// relative order, which is what makes the multi-pass radix sort correct.
fn radix_sort_10(destination: &mut [u32], source: &[u32], keys: &[u16], count: usize) {
    let mut histogram = [0u32; 1024];
    for &index in &source[..count] {
        histogram[keys[index as usize] as usize] += 1;
    }

    let mut sum = 0u32;
    for bucket in &mut histogram {
        let count_in_bucket = *bucket;
        *bucket = sum;
        sum += count_in_bucket;
    }
    debug_assert_eq!(sum as usize, count);

    for &index in &source[..count] {
        let key = keys[index as usize] as usize;
        destination[histogram[key] as usize] = index;
        histogram[key] += 1;
    }
}

/// Builds two 8-bit prefix-sum histograms at once, one for each byte of a 16-bit
/// key, for the two passes of [`radix_pass`].
fn compute_histogram(histogram: &mut [[u32; 2]; 256], data: &[u16], count: usize) {
    *histogram = [[0u32; 2]; 256];

    for &value in &data[..count] {
        let value = value as usize;
        histogram[value & 255][0] += 1;
        histogram[(value >> 8) & 255][1] += 1;
    }

    let mut sum = [0u32; 2];
    for bucket in histogram.iter_mut() {
        let counts = *bucket;
        bucket[0] = sum[0];
        bucket[1] = sum[1];
        sum[0] += counts[0];
        sum[1] += counts[1];
    }
    debug_assert_eq!(sum[0] as usize, count);
    debug_assert_eq!(sum[1] as usize, count);
}

/// One stable counting-sort pass over byte `pass` of a 16-bit key, using the
/// prefix sums prepared by [`compute_histogram`].
fn radix_pass(
    destination: &mut [u32],
    source: &[u32],
    keys: &[u16],
    count: usize,
    histogram: &mut [[u32; 2]; 256],
    pass: usize,
) {
    let shift = pass * 8;
    for &index in &source[..count] {
        let bucket = ((keys[index as usize] >> shift) & 255) as usize;
        destination[histogram[bucket][pass] as usize] = index;
        histogram[bucket][pass] += 1;
    }
}

/// Splits `order` into a left group (side 0) and right group (side 1) while
/// preserving the relative order within each group.
///
/// `sides[v]` selects the group for vertex `v`. The left group fills from 0 and
/// the right group from `split`. The branchless cursor update advances the left
/// cursor for a left element and the right cursor for a right element.
fn partition_points(target: &mut [u32], order: &[u32], sides: &[u8], split: usize, count: usize) {
    let mut left = 0usize;
    let mut right = split;

    for &element in &order[..count] {
        let side = sides[element as usize];
        target[if side != 0 { right } else { left }] = element;
        left += 1;
        left -= side as usize;
        right += side as usize;
    }

    debug_assert_eq!(left, split);
    debug_assert_eq!(right, count);
}

/// Inputs and scratch buffers carried unchanged through the [`split_points`]
/// recursion: the spatial keys, two reusable work buffers, and the leaf size.
struct SplitScratch<'a> {
    keys: &'a [u64],
    temp: &'a mut [u32],
    sides: &'a mut [u8],
    cluster_size: usize,
}

/// Recursively splits the point set in half along its widest axis to produce a
/// clustering order.
///
/// `order_x`, `order_y`, `order_z` are the same points pre-sorted by each axis.
/// Each level picks the axis with the largest coordinate range, cuts it near the
/// middle (rounded up to a leaf-size boundary so leaf clusters stay whole),
/// partitions the other two axis orders to match, and recurses. Ranges no larger
/// than the leaf size become a leaf, written to `destination` in x-sorted order.
fn split_points(
    scratch: &mut SplitScratch,
    destination: &mut [u32],
    order_x: &mut [u32],
    order_y: &mut [u32],
    order_z: &mut [u32],
    count: usize,
) {
    if count <= scratch.cluster_size {
        destination[..count].copy_from_slice(&order_x[..count]);
        return;
    }

    let mut axes = [order_x, order_y, order_z];

    // pick the axis whose sorted order spans the widest coordinate range
    let mask = (1u32 << 20) - 1;
    let mut best_axis = 0usize;
    let mut best_span = 0u32;
    for (axis, order) in axes.iter().enumerate() {
        let low = (scratch.keys[order[0] as usize] >> (axis * 20)) as u32 & mask;
        let high = (scratch.keys[order[count - 1] as usize] >> (axis * 20)) as u32 & mask;
        let span = high.wrapping_sub(low);
        if span >= best_span {
            best_axis = axis;
            best_span = span;
        }
    }

    // cut near the middle, rounded up so the left side is a whole number of
    // leaf clusters
    let split = (count / 2).div_ceil(scratch.cluster_size) * scratch.cluster_size;
    debug_assert!(split > 0 && split < count);

    for &element in &axes[best_axis][..split] {
        scratch.sides[element as usize] = 0;
    }
    for &element in &axes[best_axis][split..count] {
        scratch.sides[element as usize] = 1;
    }

    for (axis, order) in axes.iter_mut().enumerate() {
        if axis == best_axis {
            continue;
        }
        scratch.temp[..count].copy_from_slice(&order[..count]);
        partition_points(
            &mut order[..count],
            &scratch.temp[..count],
            scratch.sides,
            split,
            count,
        );
    }

    let [ax, ay, az] = axes;
    let (dest_left, dest_right) = destination.split_at_mut(split);
    let (ax_left, ax_right) = ax.split_at_mut(split);
    let (ay_left, ay_right) = ay.split_at_mut(split);
    let (az_left, az_right) = az.split_at_mut(split);

    split_points(scratch, dest_left, ax_left, ay_left, az_left, split);
    split_points(
        scratch,
        dest_right,
        ax_right,
        ay_right,
        az_right,
        count - split,
    );
}

/// Produces a remap table that reorders vertices along a Morton curve.
///
/// `destination[old] = new` places each vertex at its position in spatial sort
/// order, improving cache locality of later vertex accesses. `vertex_positions`
/// holds positions with a stride of `vertex_positions_stride` bytes (in
/// `12..=256` and a multiple of 4); only the first three floats per vertex are
/// read. `destination` has one entry per vertex.
pub fn spatial_sort_remap(
    destination: &mut [u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) {
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));

    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();

    let mut keys = vec![0u64; vertex_count];
    compute_order(
        &mut keys,
        vertex_positions,
        vertex_count,
        vertex_stride_float,
        true,
    );

    let mut scratch = vec![0u32; vertex_count];
    let mut segment_keys = vec![0u16; vertex_count];

    for (slot, target) in destination.iter_mut().enumerate().take(vertex_count) {
        *target = slot as u32;
    }

    // five stable passes over 10-bit code segments, ping-ponging between the
    // destination buffer and scratch; the final sorted order lands in scratch
    for pass in 0..5 {
        for (segment, &key) in segment_keys.iter_mut().zip(keys.iter()) {
            *segment = ((key >> (pass * 10)) & 1023) as u16;
        }

        if pass % 2 == 0 {
            radix_sort_10(&mut scratch, destination, &segment_keys, vertex_count);
        } else {
            radix_sort_10(destination, &scratch, &segment_keys, vertex_count);
        }
    }

    // scratch maps new->old; invert it into the old->new table the caller wants
    for (new_index, &old_index) in scratch.iter().enumerate() {
        destination[old_index as usize] = new_index as u32;
    }
}

/// Reorders triangles so that spatially nearby triangles are adjacent in the
/// index buffer.
///
/// Triangles are sorted by the Morton order of their centroids. `destination`
/// receives the reordered indices and must match `indices` in length, which
/// must be a multiple of 3. Position arguments match [`spatial_sort_remap`].
pub fn spatial_sort_triangles(
    destination: &mut [u32],
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));
    let _ = vertex_count;

    let face_count = indices.len() / 3;
    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();

    let position = |vertex: u32| -> [f32; 3] {
        let base = vertex as usize * vertex_stride_float;
        [
            vertex_positions[base],
            vertex_positions[base + 1],
            vertex_positions[base + 2],
        ]
    };

    let mut centroids = vec![0.0f32; face_count * 3];
    for (centroid, triangle) in centroids.chunks_exact_mut(3).zip(indices.chunks_exact(3)) {
        let a = position(triangle[0]);
        let b = position(triangle[1]);
        let c = position(triangle[2]);
        centroid[0] = (a[0] + b[0] + c[0]) / 3.0;
        centroid[1] = (a[1] + b[1] + c[1]) / 3.0;
        centroid[2] = (a[2] + b[2] + c[2]) / 3.0;
    }

    let mut remap = vec![0u32; face_count];
    spatial_sort_remap(
        &mut remap,
        &centroids,
        face_count,
        std::mem::size_of::<f32>() * 3,
    );

    for (old_face, triangle) in indices.chunks_exact(3).enumerate() {
        let new_face = remap[old_face] as usize;
        destination[new_face * 3] = triangle[0];
        destination[new_face * 3 + 1] = triangle[1];
        destination[new_face * 3 + 2] = triangle[2];
    }
}

/// Orders points so that each consecutive run of `cluster_size` points forms a
/// spatially compact cluster.
///
/// Points are recursively split in half along their widest axis until each leaf
/// holds at most `cluster_size` of them, then emitted leaf by leaf, so reading
/// `destination` in chunks of `cluster_size` yields tight clusters. Position
/// arguments match [`spatial_sort_remap`]; `cluster_size` must be positive.
pub fn spatial_cluster_points(
    destination: &mut [u32],
    vertex_positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
    cluster_size: usize,
) {
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    debug_assert!(vertex_positions_stride.is_multiple_of(std::mem::size_of::<f32>()));
    debug_assert!(cluster_size > 0);

    let vertex_stride_float = vertex_positions_stride / std::mem::size_of::<f32>();

    let mut keys = vec![0u64; vertex_count];
    compute_order(
        &mut keys,
        vertex_positions,
        vertex_count,
        vertex_stride_float,
        false,
    );

    let mut order = vec![0u32; vertex_count * 3];
    let mut temp = vec![0u32; vertex_count];
    let mut sides = vec![0u8; vertex_count];
    let mut segment_keys = vec![0u16; vertex_count];

    // sort the points by each axis independently, using a two-pass 16-bit radix
    for axis in 0..3 {
        for (segment, &key) in segment_keys.iter_mut().zip(keys.iter()) {
            *segment = (key >> (axis * 20)) as u16;
        }

        let mut histogram = [[0u32; 2]; 256];
        compute_histogram(&mut histogram, &segment_keys, vertex_count);

        let axis_order = &mut order[axis * vertex_count..(axis + 1) * vertex_count];
        for (slot, target) in axis_order.iter_mut().enumerate() {
            *target = slot as u32;
        }

        radix_pass(
            &mut temp,
            axis_order,
            &segment_keys,
            vertex_count,
            &mut histogram,
            0,
        );
        radix_pass(
            axis_order,
            &temp,
            &segment_keys,
            vertex_count,
            &mut histogram,
            1,
        );
    }

    let (order_x, rest) = order.split_at_mut(vertex_count);
    let (order_y, order_z) = rest.split_at_mut(vertex_count);

    let mut scratch = SplitScratch {
        keys: &keys,
        temp: &mut temp,
        sides: &mut sides,
        cluster_size,
    };
    split_points(
        &mut scratch,
        destination,
        order_x,
        order_y,
        order_z,
        vertex_count,
    );
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_spatialSortRemap(
            destination: *mut u32,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        );
        fn meshopt_spatialSortTriangles(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        );
        fn meshopt_spatialClusterPoints(
            destination: *mut u32,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            cluster_size: usize,
        );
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
            *value = rng.gen_range(-50.0f32..50.0);
        }
        positions
    }

    /// The vertex spatial-sort remap reproduces the oracle.
    #[test]
    fn spatial_sort_remap_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(60);
        for _ in 0..6000 {
            let vertex_count = rng.gen_range(1usize..=400);
            let stride_floats = rng.gen_range(3usize..=8);
            let stride_bytes = stride_floats * std::mem::size_of::<f32>();
            let positions = random_positions(&mut rng, vertex_count, stride_floats);

            let mut got = vec![0u32; vertex_count];
            spatial_sort_remap(&mut got, &positions, vertex_count, stride_bytes);

            let mut want = vec![0u32; vertex_count];
            unsafe {
                meshopt_spatialSortRemap(
                    want.as_mut_ptr(),
                    positions.as_ptr(),
                    vertex_count,
                    stride_bytes,
                )
            };

            assert_eq!(got, want);
        }
    }

    /// Triangle spatial sorting reproduces the oracle.
    #[test]
    fn spatial_sort_triangles_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(3usize..=300);
            let stride_floats = rng.gen_range(3usize..=8);
            let stride_bytes = stride_floats * std::mem::size_of::<f32>();
            let positions = random_positions(&mut rng, vertex_count, stride_floats);

            let triangle_count = rng.gen_range(1usize..=300);
            let indices: Vec<u32> = (0..triangle_count * 3)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();

            let mut got = vec![0u32; indices.len()];
            spatial_sort_triangles(&mut got, &indices, &positions, vertex_count, stride_bytes);

            let mut want = vec![0u32; indices.len()];
            unsafe {
                meshopt_spatialSortTriangles(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride_bytes,
                )
            };

            assert_eq!(got, want);
        }
    }

    /// Point clustering reproduces the oracle across random cluster sizes.
    #[test]
    fn spatial_cluster_points_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(62);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(1usize..=400);
            let stride_floats = rng.gen_range(3usize..=8);
            let stride_bytes = stride_floats * std::mem::size_of::<f32>();
            let positions = random_positions(&mut rng, vertex_count, stride_floats);
            let cluster_size = rng.gen_range(1usize..=64);

            let mut got = vec![0u32; vertex_count];
            spatial_cluster_points(
                &mut got,
                &positions,
                vertex_count,
                stride_bytes,
                cluster_size,
            );

            let mut want = vec![0u32; vertex_count];
            unsafe {
                meshopt_spatialClusterPoints(
                    want.as_mut_ptr(),
                    positions.as_ptr(),
                    vertex_count,
                    stride_bytes,
                    cluster_size,
                )
            };

            assert_eq!(got, want);
        }
    }
}
