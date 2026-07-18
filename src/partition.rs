//! Agglomerative partitioning of clusters into balanced groups, preferring to
//! group clusters that share vertices or lie close together.
//!
//! Clusters start as singleton groups ordered by a min-heap; the smallest group
//! repeatedly merges with the neighbor it shares the most boundary with (and,
//! when positions are given, that is nearest), until groups reach the target
//! size. It is based on Kurita, "An efficient agglomerative clustering algorithm
//! using a heap" (1991).

/// Recursion depth at which the spatial merge falls back to median bisection, to
/// bound recursion on degenerate inputs.
const MERGE_DEPTH_CUTOFF: i32 = 40;

/// Cluster-to-cluster adjacency in compressed-row form, with a shared-vertex
/// count per edge.
struct ClusterAdjacency {
    offsets: Vec<u32>,
    clusters: Vec<u32>,
    shared: Vec<u32>,
}

/// A group of clusters during merging, linked into a chain via `next` from the
/// root (whose `size` is nonzero).
#[derive(Clone, Copy, Default)]
struct ClusterGroup {
    group: i32,
    next: i32,
    size: u32,
    vertices: u32,
    center: [f32; 3],
    radius: f32,
}

/// A heap entry ordering groups by priority (their vertex count).
#[derive(Clone, Copy, Default)]
struct GroupOrder {
    id: u32,
    order: i32,
}

/// Rewrites cluster index lists with duplicates removed, filling per-cluster
/// `offsets` (length `cluster_count + 1`).
fn filter_cluster_indices(
    data: &mut [u32],
    offsets: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    cluster_count: usize,
    used: &mut [u8],
) {
    let mut cluster_start = 0usize;
    let mut cluster_write = 0usize;

    for i in 0..cluster_count {
        offsets[i] = cluster_write as u32;

        for j in 0..cluster_index_counts[i] as usize {
            let v = cluster_indices[cluster_start + j] as usize;
            data[cluster_write] = v as u32;
            cluster_write += (1 - used[v]) as usize;
            used[v] = 1;
        }

        // reset the used flags this cluster set
        for j in offsets[i] as usize..cluster_write {
            used[data[j] as usize] = 0;
        }

        cluster_start += cluster_index_counts[i] as usize;
    }

    offsets[cluster_count] = cluster_write as u32;
}

/// Computes a cluster's average-position center and its bounding radius.
fn compute_cluster_bounds(
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_stride: usize,
) -> ([f32; 3], f32) {
    let mut center = [0.0f32; 3];
    for &index in indices {
        let base = index as usize * vertex_stride;
        center[0] += vertex_positions[base];
        center[1] += vertex_positions[base + 1];
        center[2] += vertex_positions[base + 2];
    }
    if !indices.is_empty() {
        let n = indices.len() as f32;
        center[0] /= n;
        center[1] /= n;
        center[2] /= n;
    }

    let mut radius_squared = 0.0f32;
    for &index in indices {
        let base = index as usize * vertex_stride;
        let dx = vertex_positions[base] - center[0];
        let dy = vertex_positions[base + 1] - center[1];
        let dz = vertex_positions[base + 2] - center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if radius_squared < d2 {
            radius_squared = d2;
        }
    }

    (center, radius_squared.sqrt())
}

/// Builds cluster adjacency with shared-vertex edge weights.
///
/// First each vertex's referencing clusters are listed, then for every cluster
/// the clusters that share any of its vertices are collected, counting how many
/// vertices each pair shares.
fn build_cluster_adjacency(
    cluster_indices: &[u32],
    cluster_offsets: &[u32],
    cluster_count: usize,
    vertex_count: usize,
) -> ClusterAdjacency {
    let mut ref_offsets = vec![0u32; vertex_count + 1];

    for i in 0..cluster_count {
        for j in cluster_offsets[i]..cluster_offsets[i + 1] {
            ref_offsets[cluster_indices[j as usize] as usize] += 1;
        }
    }

    // worst-case adjacency: every shared vertex implies a distinct neighbor, but
    // no more than every other cluster
    let mut total_adjacency = 0usize;
    for i in 0..cluster_count {
        let mut count = 0usize;
        for j in cluster_offsets[i]..cluster_offsets[i + 1] {
            count += (ref_offsets[cluster_indices[j as usize] as usize] - 1) as usize;
        }
        total_adjacency += count.min(cluster_count - 1);
    }

    let mut clusters = vec![0u32; total_adjacency];
    let mut shared = vec![0u32; total_adjacency];
    let mut offsets = vec![0u32; cluster_count + 1];

    // turn vertex reference counts into offsets
    let mut total_refs = 0usize;
    for slot in ref_offsets.iter_mut().take(vertex_count) {
        let count = *slot;
        *slot = total_refs as u32;
        total_refs += count as usize;
    }

    let mut ref_data = vec![0u32; total_refs];
    for i in 0..cluster_count {
        for j in cluster_offsets[i]..cluster_offsets[i + 1] {
            let v = cluster_indices[j as usize] as usize;
            ref_data[ref_offsets[v] as usize] = i as u32;
            ref_offsets[v] += 1;
        }
    }

    // the fill left ref_offsets holding each vertex's end; shift to get starts
    for i in (0..vertex_count).rev() {
        ref_offsets[i + 1] = ref_offsets[i];
    }
    ref_offsets[0] = 0;

    for i in 0..cluster_count {
        let base = offsets[i] as usize;
        let mut count = 0usize;

        for j in cluster_offsets[i]..cluster_offsets[i + 1] {
            let v = cluster_indices[j as usize] as usize;
            for k in ref_offsets[v]..ref_offsets[v + 1] {
                let c = ref_data[k as usize];
                if c == i as u32 {
                    continue;
                }

                let mut found = false;
                for l in 0..count {
                    if clusters[base + l] == c {
                        found = true;
                        shared[base + l] += 1;
                        break;
                    }
                }
                if !found {
                    clusters[base + count] = c;
                    shared[base + count] = 1;
                    count += 1;
                }
            }
        }

        offsets[i + 1] = offsets[i] + count as u32;
    }

    ClusterAdjacency {
        offsets,
        clusters,
        shared,
    }
}

/// Inserts an item into the min-heap of size `size`.
fn heap_push(heap: &mut [GroupOrder], size: usize, item: GroupOrder) {
    heap[size] = item;

    let mut i = size;
    while i > 0 && heap[i].order < heap[(i - 1) / 2].order {
        let parent = (i - 1) / 2;
        heap.swap(i, parent);
        i = parent;
    }
}

/// Removes and returns the smallest item from the heap of size `size`.
fn heap_pop(heap: &mut [GroupOrder], size: usize) -> GroupOrder {
    let top = heap[0];
    let size = size - 1;
    heap[0] = heap[size];

    let mut i = 0;
    while i * 2 + 1 < size {
        let mut child = i * 2 + 1;
        if child + 1 < size && heap[child + 1].order < heap[child].order {
            child += 1;
        }
        if heap[child].order >= heap[i].order {
            break;
        }
        heap.swap(i, child);
        i = child;
    }

    top
}

/// Grows `target`'s bounding sphere to also enclose `source`'s.
fn merge_bounds(target: &mut ClusterGroup, source: &ClusterGroup) {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();

    if d + r1 < r2 {
        target.center = source.center;
        target.radius = source.radius;
        return;
    }

    if d + r2 > r1 {
        let k = if d > 0.0 {
            (d + r2 - r1) / (2.0 * d)
        } else {
            0.0
        };
        target.center[0] += dx * k;
        target.center[1] += dy * k;
        target.center[2] += dz * k;
        target.radius = (d + r2 + r1) / 2.0;
    }
}

/// Scores how little merging `source` into `target` grows `target`'s sphere; 1.0
/// means `source` is already contained.
fn bounds_score(target: &ClusterGroup, source: &ClusterGroup) -> f32 {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();

    let merged_radius = if d + r1 < r2 {
        r2
    } else if d + r2 < r1 {
        r1
    } else {
        (d + r2 + r1) / 2.0
    };

    if merged_radius > 0.0 {
        r1 / merged_radius
    } else {
        0.0
    }
}

/// Picks the best neighboring group to merge `id` into, returning its index (or
/// -1) and the shared-vertex count. `shared_acc` is scratch that must be all
/// zeros on entry and is left zeroed.
fn pick_group_to_merge(
    groups: &[ClusterGroup],
    id: i32,
    adjacency: &ClusterAdjacency,
    max_partition_size: usize,
    use_bounds: bool,
    shared_acc: &mut [u32],
) -> (i32, u32) {
    let group_rsqrt = 1.0 / (groups[id as usize].vertices as i32 as f32).sqrt();

    let mut best_group = -1i32;
    let mut best_score = 0.0f32;
    let mut best_shared = 0u32;

    // accumulate shared vertex counts per adjacent group across the whole chain
    let mut ci = id;
    while ci >= 0 {
        let cu = ci as usize;
        for adj in adjacency.offsets[cu]..adjacency.offsets[cu + 1] {
            let other = groups[adjacency.clusters[adj as usize] as usize].group;
            if other >= 0 {
                shared_acc[other as usize] += adjacency.shared[adj as usize];
            }
        }
        ci = groups[cu].next;
    }

    // score each adjacent group, clearing shared_acc as we go
    let mut ci = id;
    while ci >= 0 {
        let cu = ci as usize;
        for adj in adjacency.offsets[cu]..adjacency.offsets[cu + 1] {
            let other = groups[adjacency.clusters[adj as usize] as usize].group;
            if other < 0 || shared_acc[other as usize] == 0 {
                continue;
            }

            // reset before any early out so the next call sees zeros
            let shared = shared_acc[other as usize];
            shared_acc[other as usize] = 0;

            if groups[id as usize].size as usize + groups[other as usize].size as usize
                > max_partition_size
            {
                continue;
            }

            let other_rsqrt = 1.0 / (groups[other as usize].vertices as i32 as f32).sqrt();
            // normalize the shared count by each group's expected boundary
            let mut score = (shared as i32 as f32) * (group_rsqrt + other_rsqrt);
            if use_bounds {
                score *= 1.0 + 0.4 * bounds_score(&groups[id as usize], &groups[other as usize]);
            }

            if score > best_score {
                best_group = other;
                best_score = score;
                best_shared = shared;
            }
        }
        ci = groups[cu].next;
    }

    (best_group, best_shared)
}

/// Merges remaining small groups in a leaf set by spatial proximity alone.
fn merge_leaf(
    groups: &mut [ClusterGroup],
    order: &[u32],
    count: usize,
    target_partition_size: usize,
    max_partition_size: usize,
) {
    for i in 0..count {
        let id = order[i] as usize;
        if groups[id].size == 0 || groups[id].size as usize >= target_partition_size {
            continue;
        }

        let mut best_score = -1.0f32;
        let mut best_group = -1i32;

        for &candidate in &order[..count] {
            let other = candidate as usize;
            if id == other || groups[other].size == 0 {
                continue;
            }
            if groups[id].size as usize + groups[other].size as usize > max_partition_size {
                continue;
            }

            let score = bounds_score(&groups[id], &groups[other]);
            if score > best_score {
                best_score = score;
                best_group = other as i32;
            }
        }

        // merge id into best_group so more groups can accrete onto the same root
        if best_group != -1 {
            let bg = best_group as usize;
            let mut tail = bg;
            while groups[tail].next >= 0 {
                tail = groups[tail].next as usize;
            }
            groups[tail].next = id as i32;

            groups[bg].size += groups[id].size;
            groups[id].size = 0;

            let source = groups[id];
            merge_bounds(&mut groups[bg], &source);
            groups[id].radius = 0.0;
        }
    }
}

/// Partitions `order` in place so groups with center below `pivot` on `axis`
/// come first, returning the split point.
fn merge_partition(
    order: &mut [u32],
    count: usize,
    groups: &[ClusterGroup],
    axis: usize,
    pivot: f32,
) -> usize {
    let mut m = 0usize;
    for i in 0..count {
        let v = groups[order[i] as usize].center[axis];
        order.swap(m, i);
        m += (v < pivot) as usize;
    }
    m
}

/// Recursively splits the group set along its widest axis, merging leaves by
/// spatial proximity once a subtree is small enough.
fn merge_spatial(
    groups: &mut [ClusterGroup],
    order: &mut [u32],
    count: usize,
    target_partition_size: usize,
    max_partition_size: usize,
    leaf_size: usize,
    depth: i32,
) {
    let mut total = 0usize;
    for &id in &order[..count] {
        total += groups[id as usize].size as usize;
    }
    if total <= max_partition_size || count <= leaf_size {
        merge_leaf(
            groups,
            order,
            count,
            target_partition_size,
            max_partition_size,
        );
        return;
    }

    // Welford's running mean and variance over the centers
    let mut mean = [0.0f32; 3];
    let mut vars = [0.0f32; 3];
    let mut run_count = 1.0f32;
    let mut run_scale = 1.0f32;
    for &id in &order[..count] {
        let point = groups[id as usize].center;
        for k in 0..3 {
            let delta = point[k] - mean[k];
            mean[k] += delta * run_scale;
            vars[k] += delta * (point[k] - mean[k]);
        }
        run_count += 1.0;
        run_scale = 1.0 / run_count;
    }

    let axis = if vars[0] >= vars[1] && vars[0] >= vars[2] {
        0
    } else if vars[1] >= vars[2] {
        1
    } else {
        2
    };

    let split = mean[axis];
    let mut middle = merge_partition(order, count, groups, axis, split);

    // keep the split balanced and the recursion bounded
    if middle <= leaf_size / 2 || count - middle <= leaf_size / 2 || depth >= MERGE_DEPTH_CUTOFF {
        middle = count / 2;
    }

    let (left, right) = order.split_at_mut(middle);
    merge_spatial(
        groups,
        left,
        middle,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
    merge_spatial(
        groups,
        right,
        count - middle,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
}

/// Partitions clusters into groups of about `target_partition_size` clusters.
///
/// `destination[i]` receives the partition id of cluster `i`; the function
/// returns the number of partitions. `cluster_indices` holds the vertex indices
/// of every cluster back to back, with `cluster_index_counts[i]` indices in
/// cluster `i`. `vertex_positions`, when present, holds positions with a stride
/// of `vertex_positions_stride` bytes and enables spatial grouping. Partitions
/// may reach `target_partition_size + target_partition_size / 3` clusters. The
/// cluster count is `cluster_index_counts.len()`.
pub fn partition_clusters(
    destination: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    vertex_positions: Option<&[f32]>,
    vertex_count: usize,
    vertex_positions_stride: usize,
    target_partition_size: usize,
) -> usize {
    debug_assert!(target_partition_size > 0);

    let cluster_count = cluster_index_counts.len();
    let max_partition_size = target_partition_size + target_partition_size / 3;
    let total_index_count = cluster_index_counts
        .iter()
        .map(|&c| c as usize)
        .sum::<usize>();
    let vertex_stride = vertex_positions_stride / std::mem::size_of::<f32>();

    let mut used = vec![0u8; vertex_count];
    let mut cluster_newindices = vec![0u32; total_index_count];
    let mut cluster_offsets = vec![0u32; cluster_count + 1];
    filter_cluster_indices(
        &mut cluster_newindices,
        &mut cluster_offsets,
        cluster_indices,
        cluster_index_counts,
        cluster_count,
        &mut used,
    );
    let cluster_indices = &cluster_newindices;

    let adjacency = build_cluster_adjacency(
        cluster_indices,
        &cluster_offsets,
        cluster_count,
        vertex_count,
    );

    let mut groups = vec![ClusterGroup::default(); cluster_count];
    let mut order = vec![GroupOrder::default(); cluster_count];
    let mut shared_acc = vec![0u32; cluster_count];
    let mut pending = 0usize;
    let use_bounds = vertex_positions.is_some();

    for i in 0..cluster_count {
        groups[i].group = i as i32;
        groups[i].next = -1;
        groups[i].size = 1;
        groups[i].vertices = cluster_offsets[i + 1] - cluster_offsets[i];
        debug_assert!(groups[i].vertices > 0);

        if let Some(positions) = vertex_positions {
            let range = cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize;
            let (center, radius) =
                compute_cluster_bounds(&cluster_indices[range], positions, vertex_stride);
            groups[i].center = center;
            groups[i].radius = radius;
        }

        let item = GroupOrder {
            id: i as u32,
            order: groups[i].vertices as i32,
        };
        heap_push(&mut order, pending, item);
        pending += 1;
    }

    while pending > 0 {
        let mut top = heap_pop(&mut order, pending);
        pending -= 1;
        let top_id = top.id as usize;

        if groups[top_id].size == 0 {
            continue;
        }

        // freeze the chain's clusters so other groups cannot merge into it
        let mut node = top.id as i32;
        while node >= 0 {
            let nu = node as usize;
            groups[nu].group = -1;
            node = groups[nu].next;
        }

        if groups[top_id].size as usize >= target_partition_size {
            continue;
        }

        let (best_group, best_shared) = pick_group_to_merge(
            &groups,
            top.id as i32,
            &adjacency,
            max_partition_size,
            use_bounds,
            &mut shared_acc,
        );
        if best_group == -1 {
            continue;
        }
        let bg = best_group as usize;

        let mut tail = top_id;
        while groups[tail].next >= 0 {
            tail = groups[tail].next as usize;
        }
        groups[tail].next = best_group;

        groups[top_id].size += groups[bg].size;
        groups[top_id].vertices += groups[bg].vertices;
        groups[top_id].vertices = if groups[top_id].vertices > best_shared {
            groups[top_id].vertices - best_shared
        } else {
            1
        };

        groups[bg].size = 0;
        groups[bg].vertices = 0;

        if use_bounds {
            let source = groups[bg];
            merge_bounds(&mut groups[top_id], &source);
            groups[bg].radius = 0.0;
        }

        // re-associate the merged chain back to the root and reinsert it
        let mut node = top.id as i32;
        while node >= 0 {
            let nu = node as usize;
            groups[nu].group = top.id as i32;
            node = groups[nu].next;
        }

        top.order = groups[top_id].vertices as i32;
        heap_push(&mut order, pending, top);
        pending += 1;
    }

    if use_bounds {
        let mut merge_order = vec![0u32; cluster_count];
        let mut merge_count = 0usize;
        for (i, group) in groups.iter().enumerate() {
            if group.size != 0 {
                merge_order[merge_count] = i as u32;
                merge_count += 1;
            }
        }
        merge_spatial(
            &mut groups,
            &mut merge_order[..merge_count],
            merge_count,
            target_partition_size,
            max_partition_size,
            8,
            0,
        );
    }

    let mut next_group = 0usize;
    for (i, group) in groups.iter().enumerate() {
        if group.size == 0 {
            continue;
        }
        let mut node = i as i32;
        while node >= 0 {
            let nu = node as usize;
            destination[nu] = next_group as u32;
            node = groups[nu].next;
        }
        next_group += 1;
    }

    next_group
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_partitionClusters(
            destination: *mut u32,
            cluster_indices: *const u32,
            total_index_count: usize,
            cluster_index_counts: *const u32,
            cluster_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            target_partition_size: usize,
        ) -> usize;
    }

    /// Partitioning reproduces the oracle across random clusters, with and
    /// without positions.
    #[test]
    fn partition_clusters_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(160);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(4usize..=200);
            let cluster_count = rng.gen_range(1usize..=60);

            let mut cluster_indices = Vec::new();
            let mut cluster_index_counts = Vec::with_capacity(cluster_count);
            for _ in 0..cluster_count {
                let count = rng.gen_range(1usize..=12);
                cluster_index_counts.push(count as u32);
                for _ in 0..count {
                    cluster_indices.push(rng.gen_range(0..vertex_count) as u32);
                }
            }
            let total_index_count = cluster_indices.len();
            let target = rng.gen_range(1usize..=8);

            let stride_floats = rng.gen_range(3usize..=6);
            let stride = stride_floats * 4;
            let positions: Vec<f32> = (0..stride_floats * vertex_count)
                .map(|_| rng.gen_range(-10.0f32..10.0))
                .collect();
            let with_positions = rng.gen_bool(0.5);

            let mut got = vec![u32::MAX; cluster_count];
            let positions_opt = if with_positions {
                Some(positions.as_slice())
            } else {
                None
            };
            let gn = partition_clusters(
                &mut got,
                &cluster_indices,
                &cluster_index_counts,
                positions_opt,
                vertex_count,
                stride,
                target,
            );

            let mut want = vec![u32::MAX; cluster_count];
            let (pos_ptr, pos_stride) = if with_positions {
                (positions.as_ptr(), stride)
            } else {
                (std::ptr::null(), stride)
            };
            let wn = unsafe {
                meshopt_partitionClusters(
                    want.as_mut_ptr(),
                    cluster_indices.as_ptr(),
                    total_index_count,
                    cluster_index_counts.as_ptr(),
                    cluster_count,
                    pos_ptr,
                    vertex_count,
                    pos_stride,
                    target,
                )
            };

            assert_eq!(gn, wn);
            assert_eq!(got, want);
        }
    }
}
