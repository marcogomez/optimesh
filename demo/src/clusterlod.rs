//! A small library built on meshoptimizer that generates cluster LOD
//! hierarchies (in the style of Nanite's cluster DAG): the mesh is split into
//! clusters, clusters are partitioned into groups, each group is simplified
//! with its boundary locked, and the simplified geometry is re-clustered for
//! the next level until nothing can merge.

use optimesh::clusterizer::{
    build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, Meshlet, MeshletBuffers,
    MeshletOptions, Positions,
};
use optimesh::indexgenerator::generate_position_remap;
use optimesh::meshletutils::{
    compute_cluster_bounds, compute_sphere_bounds, optimize_meshlet_level,
};
use optimesh::partition::partition_clusters;
use optimesh::simplifier::{
    simplify_scale, simplify_sloppy, simplify_with_attributes, Attributes, SimplifyTarget,
    VertexData, SIMPLIFY_ERROR_ABSOLUTE, SIMPLIFY_PERMISSIVE, SIMPLIFY_REGULARIZE, SIMPLIFY_SPARSE,
    SIMPLIFY_VERTEX_PROTECT,
};
use optimesh::spatialorder::{spatial_cluster_points, spatial_sort_remap};

/// Cluster and simplification parameters; see [`default_config`] for the
/// rasterization-oriented defaults and [`default_config_rt`] for ray tracing.
#[derive(Clone, Copy, Default)]
pub struct Config {
    // Per-cluster limits, mapping to the meshlet builder parameters.
    pub max_vertices: usize,
    pub min_triangles: usize,
    pub max_triangles: usize,

    // Partitioning setup; partition_size is a target, not a maximum (actual
    // partitions may be up to a third larger).
    pub partition_spatial: bool,
    pub partition_sort: bool,
    pub partition_size: usize,

    // Clusterization setup: spatial (ray tracing) or flex (rasterization).
    pub cluster_spatial: bool,
    pub cluster_fill_weight: f32,
    pub cluster_split_factor: f32,

    // Each level aims to reduce triangles by ratio; clusters that don't reach
    // the threshold are considered stuck.
    pub simplify_ratio: f32,
    pub simplify_threshold: f32,

    // The simplified group error combines the previous accumulated error as
    // max(previous * merge_previous, current) + current * merge_additive.
    pub simplify_error_merge_previous: f32,
    pub simplify_error_merge_additive: f32,

    // Amplifies the error of sloppy-simplified clusters to account for
    // appearance degradation.
    pub simplify_error_factor_sloppy: f32,

    // When positive, limits error by edge length so subpixel triangles go
    // away even when the attribute error is high.
    pub simplify_error_edge_limit: f32,

    // Permissive simplification (set an attribute protect mask when using).
    pub simplify_permissive: bool,

    // Fallbacks used only when regular simplification gets stuck.
    pub simplify_fallback_permissive: bool,
    pub simplify_fallback_sloppy: bool,

    // Regularization keeps triangle density uniform (for deformables).
    pub simplify_regularize: bool,

    // Whether cluster bounds are recomputed from each cluster's own geometry.
    pub optimize_bounds: bool,

    // Whether cluster indices are optimized for locality.
    pub optimize_clusters: bool,
    pub optimize_clusters_level: i32,
}

/// The input mesh: indices, positions, and optional attributes/locks used by
/// attribute-aware and permissive simplification.
#[derive(Clone, Copy, Default)]
pub struct Mesh<'a> {
    pub indices: &'a [u32],
    pub vertex_count: usize,

    /// Position floats; vertex `i` starts at `i * vertex_positions_stride / 4`.
    pub vertex_positions: &'a [f32],
    pub vertex_positions_stride: usize,

    /// Attribute floats, strided like positions.
    pub vertex_attributes: &'a [f32],
    pub vertex_attributes_stride: usize,

    /// Optional per-vertex locks (extra seams or SIMPLIFY_VERTEX_* flags).
    pub vertex_lock: Option<&'a [u8]>,

    pub attribute_weights: &'a [f32],
    pub attribute_count: usize,

    /// Bit `1 << K` protects discontinuities in attribute K for permissive
    /// simplification.
    pub attribute_protect_mask: u32,
}

/// Sphere bounds plus the combined simplification error, in mesh space.
#[derive(Clone, Copy, Default)]
pub struct Bounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub error: f32,
}

/// One cluster handed to the output callback.
pub struct Cluster<'a> {
    /// Index of the more refined group that produced this cluster during
    /// simplification, or -1 for original geometry.
    pub refined: i32,
    /// Bounds for culling only (the error is not monotonic across the DAG).
    pub bounds: Bounds,
    /// Cluster indices into the original vertex buffer.
    pub indices: &'a [u32],
    /// Number of unique entries in `indices`.
    pub vertex_count: usize,
}

/// One group handed to the output callback: a cluster should be rendered when
/// its group's `simplified` error is over threshold and the refining group's
/// is at or under it.
#[derive(Clone, Copy, Default)]
pub struct Group {
    /// DAG level, zero at the most detailed (original) clusters.
    pub depth: i32,
    pub simplified: Bounds,
}

/// One spatial hierarchy node: traverse into children while `bounds` is over
/// the error threshold; leaves name the group they cover.
#[derive(Clone, Copy, Default)]
pub struct Node {
    pub bounds: Bounds,
    /// Leaf: the group index; internal: -1.
    pub group: i32,
    /// Internal: children live at `child_offset..child_offset + child_count`.
    pub child_offset: u32,
    pub child_count: u32,
}

/// The default configuration, optimized for rasterization.
pub fn default_config(max_triangles: usize) -> Config {
    assert!((4..=256).contains(&max_triangles));

    Config {
        max_vertices: max_triangles,
        min_triangles: max_triangles / 3,
        max_triangles,

        partition_spatial: true,
        partition_size: 16,

        cluster_spatial: false,
        cluster_split_factor: 2.0,

        optimize_clusters: true,
        optimize_clusters_level: 1,

        simplify_ratio: 0.5,
        simplify_threshold: 0.85,
        simplify_error_merge_previous: 1.0,
        simplify_error_factor_sloppy: 2.0,
        simplify_permissive: true,
        // Permissive is on by default; the fallback variant is for setups
        // that keep regular simplification primary.
        simplify_fallback_permissive: false,
        simplify_fallback_sloppy: true,

        ..Config::default()
    }
}

/// The default configuration, optimized for ray tracing: smaller clusters for
/// BVH quality and larger vertex limits for utilization.
pub fn default_config_rt(max_triangles: usize) -> Config {
    Config {
        min_triangles: max_triangles / 4,
        max_vertices: 256.min(max_triangles * 2),
        cluster_spatial: true,
        cluster_fill_weight: 0.5,
        ..default_config(max_triangles)
    }
}

/// A cluster during hierarchy construction: its unique vertex count, its
/// triangle indices into the original vertex buffer, the group it was refined
/// from (-1 for original geometry), and its bounds.
struct BuildCluster {
    vertices: usize,
    indices: Vec<u32>,
    refined: i32,
    bounds: Bounds,
}

/// Sphere bounds of the cluster spanned by `indices`, tagged with `error`.
fn bounds_compute(mesh: &Mesh, indices: &[u32], error: f32) -> Bounds {
    let bounds = compute_cluster_bounds(
        indices,
        mesh.vertex_positions,
        mesh.vertex_count,
        mesh.vertex_positions_stride,
    );
    Bounds {
        center: bounds.center,
        radius: bounds.radius,
        error,
    }
}

/// Merges sphere bounds conservatively: the merged sphere covers all inputs
/// and the merged error is the maximum input error.
fn bounds_merge(bounds: &[Bounds]) -> Bounds {
    let mut flat = Vec::with_capacity(bounds.len() * 5);
    for b in bounds {
        flat.extend_from_slice(&b.center);
        flat.push(b.radius);
        flat.push(b.error);
    }

    let merged = compute_sphere_bounds(&flat, bounds.len(), 20, Some(&flat[3..]), 20);

    let mut error = 0f32;
    for b in bounds {
        error = error.max(b.error);
    }

    Bounds {
        center: merged.center,
        radius: merged.radius,
        error,
    }
}

/// Conservative merged bounds over the clusters named in `group`.
fn merge_groups(clusters: &[BuildCluster], group: &[i32]) -> Bounds {
    let bounds: Vec<Bounds> = group.iter().map(|&i| clusters[i as usize].bounds).collect();
    bounds_merge(&bounds)
}

/// Splits `indices` into clusters with the configured meshlet builder,
/// optionally cache-optimizing each, and returns clusters whose index lists are
/// expressed in the original vertex numbering.
fn clusterize(config: &Config, mesh: &Mesh, indices: &[u32]) -> Vec<BuildCluster> {
    let max_meshlets =
        build_meshlets_bound(indices.len(), config.max_vertices, config.min_triangles);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; indices.len()];
    let mut meshlet_triangles = vec![0u8; indices.len()];

    let positions = Positions {
        data: mesh.vertex_positions,
        count: mesh.vertex_count,
        stride: mesh.vertex_positions_stride,
    };
    let mut buffers = MeshletBuffers {
        meshlets: &mut meshlets,
        vertices: &mut meshlet_vertices,
        triangles: &mut meshlet_triangles,
    };

    let count = if config.cluster_spatial {
        build_meshlets_spatial(
            &mut buffers,
            indices,
            &positions,
            config.max_vertices,
            config.min_triangles,
            config.max_triangles,
            config.cluster_fill_weight,
        )
    } else {
        build_meshlets_flex(
            &mut buffers,
            indices,
            &positions,
            &MeshletOptions {
                max_vertices: config.max_vertices,
                min_triangles: config.min_triangles,
                max_triangles: config.max_triangles,
                cone_weight: 0.0,
                split_factor: config.cluster_split_factor,
            },
        )
    };
    meshlets.truncate(count);

    let mut clusters = Vec::with_capacity(meshlets.len());

    for m in &meshlets {
        let vo = m.vertex_offset as usize;
        let to = m.triangle_offset as usize;
        let vc = m.vertex_count as usize;
        let tc = m.triangle_count as usize;

        if config.optimize_clusters {
            optimize_meshlet_level(
                &mut meshlet_vertices[vo..vo + vc],
                vc,
                &mut meshlet_triangles[to..to + tc * 3],
                tc,
                config.optimize_clusters_level,
            );
        }

        // Remap the meshlet-local triangle indices to the original vertex
        // numbering that every later build step works in.
        let cluster_indices: Vec<u32> = meshlet_triangles[to..to + tc * 3]
            .iter()
            .map(|&local| meshlet_vertices[vo + local as usize])
            .collect();

        clusters.push(BuildCluster {
            vertices: vc,
            indices: cluster_indices,
            refined: -1,
            bounds: Bounds::default(),
        });
    }

    clusters
}

/// Groups the `pending` clusters into partitions of roughly `partition_size`
/// using their connectivity (and optionally position), optionally sorting the
/// partitions spatially. Inputs at or below the target size become one group.
fn partition(
    config: &Config,
    mesh: &Mesh,
    clusters: &[BuildCluster],
    pending: &[i32],
    remap: &[u32],
) -> Vec<Vec<i32>> {
    if pending.len() <= config.partition_size {
        return vec![pending.to_vec()];
    }

    let total_index_count: usize = pending
        .iter()
        .map(|&i| clusters[i as usize].indices.len())
        .sum();

    let mut cluster_indices = Vec::with_capacity(total_index_count);
    let mut cluster_counts = vec![0u32; pending.len()];

    for (i, &p) in pending.iter().enumerate() {
        let cluster = &clusters[p as usize];
        cluster_counts[i] = cluster.indices.len() as u32;
        for &v in &cluster.indices {
            cluster_indices.push(remap[v as usize]);
        }
    }

    let mut cluster_part = vec![0u32; pending.len()];
    let partition_count = partition_clusters(
        &mut cluster_part,
        &cluster_indices,
        &cluster_counts,
        config.partition_spatial.then_some(mesh.vertex_positions),
        remap.len(),
        mesh.vertex_positions_stride,
        config.partition_size,
    );

    // Preallocate partitions for the worst case.
    let mut partitions: Vec<Vec<i32>> = (0..partition_count)
        .map(|_| Vec::with_capacity(config.partition_size + config.partition_size / 3))
        .collect();

    let partition_remap = if config.partition_sort {
        // Sort partitions spatially by a representative point (the center of
        // each partition's last cluster).
        let mut partition_point = vec![0f32; partition_count * 3];
        for (i, &p) in pending.iter().enumerate() {
            let part = cluster_part[i] as usize;
            partition_point[part * 3..part * 3 + 3]
                .copy_from_slice(&clusters[p as usize].bounds.center);
        }

        let mut remap_table = vec![0u32; partition_count];
        spatial_sort_remap(&mut remap_table, &partition_point, partition_count, 12);
        Some(remap_table)
    } else {
        None
    };

    for (i, &p) in pending.iter().enumerate() {
        let part = match &partition_remap {
            Some(table) => table[cluster_part[i] as usize] as usize,
            None => cluster_part[i] as usize,
        };
        partitions[part].push(p);
    }

    partitions
}

/// Locks vertices shared between groups so simplification never opens gaps.
/// Bit 7 of the canonical (position-remapped) lock is scratch space marking
/// "seen by a previous group".
fn lock_boundary(
    locks: &mut [u8],
    groups: &[Vec<i32>],
    clusters: &[BuildCluster],
    remap: &[u32],
    vertex_lock: Option<&[u8]>,
) {
    for lock in locks.iter_mut() {
        *lock &= !(1 | (1 << 7));
    }

    for group in groups {
        // Lock canonical vertices already seen by a prior group.
        for &c in group {
            for &v in &clusters[c as usize].indices {
                let r = remap[v as usize] as usize;
                locks[r] |= locks[r] >> 7;
            }
        }

        // Mark this group's canonical vertices as seen.
        for &c in group {
            for &v in &clusters[c as usize].indices {
                let r = remap[v as usize] as usize;
                locks[r] |= 1 << 7;
            }
        }
    }

    for i in 0..locks.len() {
        let r = remap[i] as usize;

        // All vertices sharing a position lock consistently; the protect bit
        // is per-vertex and survives.
        locks[i] = (locks[r] & 1) | (locks[i] & SIMPLIFY_VERTEX_PROTECT);

        if let Some(vertex_lock) = vertex_lock {
            locks[i] |= vertex_lock[i];
        }
    }
}

/// Sloppy simplification over a deindexed subset (sloppy has no sparsity, so
/// running it on the whole vertex buffer would be prohibitive). Each subset
/// vertex carries its original index for restoration.
fn simplify_fallback(
    mesh: &Mesh,
    indices: &[u32],
    locks: &[u8],
    target_count: usize,
    error: &mut f32,
) -> Vec<u32> {
    let positions_stride = mesh.vertex_positions_stride / 4;

    // x, y, z, original id per subset vertex (16-byte stride; the id word is
    // never interpreted as a position).
    let mut subset = Vec::with_capacity(indices.len() * 4);
    let mut subset_locks = vec![0u8; indices.len()];
    let mut lod: Vec<u32> = (0..indices.len() as u32).collect();

    for (i, &v) in indices.iter().enumerate() {
        assert!((v as usize) < mesh.vertex_count);
        subset.push(mesh.vertex_positions[v as usize * positions_stride]);
        subset.push(mesh.vertex_positions[v as usize * positions_stride + 1]);
        subset.push(mesh.vertex_positions[v as usize * positions_stride + 2]);
        subset.push(f32::from_bits(v));
        subset_locks[i] = locks[v as usize];
    }

    let data = VertexData {
        positions: &subset,
        count: indices.len(),
        stride: 16,
    };
    let source = lod.clone();
    let (count, e) = simplify_sloppy(
        &mut lod,
        &source,
        &data,
        Some(&subset_locks),
        target_count,
        f32::MAX,
    );
    lod.truncate(count);
    *error = e;

    // Convert the error to absolute units.
    *error *= simplify_scale(&subset, indices.len(), 16);

    // Restore original vertex indices.
    for index in &mut lod {
        *index = subset[*index as usize * 4 + 3].to_bits();
    }

    lod
}

/// Simplifies `indices` toward `target_count` under the configured options,
/// falling back to permissive then sloppy simplification when it stalls and
/// optionally capping the error by edge length. Writes the resulting error to
/// `error`.
fn simplify(
    config: &Config,
    mesh: &Mesh,
    indices: &[u32],
    locks: &[u8],
    target_count: usize,
    error: &mut f32,
) -> Vec<u32> {
    if target_count > indices.len() {
        return indices.to_vec();
    }

    let options = SIMPLIFY_SPARSE
        | SIMPLIFY_ERROR_ABSOLUTE
        | if config.simplify_permissive {
            SIMPLIFY_PERMISSIVE
        } else {
            0
        }
        | if config.simplify_regularize {
            SIMPLIFY_REGULARIZE
        } else {
            0
        };

    let data = VertexData {
        positions: mesh.vertex_positions,
        count: mesh.vertex_count,
        stride: mesh.vertex_positions_stride,
    };
    let attributes = Attributes {
        data: mesh.vertex_attributes,
        stride: mesh.vertex_attributes_stride,
        weights: mesh.attribute_weights,
        count: mesh.attribute_count,
    };

    let mut lod = vec![0u32; indices.len()];
    let target = SimplifyTarget {
        target_index_count: target_count,
        target_error: f32::MAX,
        options,
    };
    let (count, e) =
        simplify_with_attributes(&mut lod, indices, &data, &attributes, Some(locks), &target);
    lod.truncate(count);
    *error = e;

    if lod.len() > target_count
        && config.simplify_fallback_permissive
        && !config.simplify_permissive
    {
        let mut retry = vec![0u32; indices.len()];
        let target = SimplifyTarget {
            target_index_count: target_count,
            target_error: f32::MAX,
            options: options | SIMPLIFY_PERMISSIVE,
        };
        let (count, e) = simplify_with_attributes(
            &mut retry,
            indices,
            &data,
            &attributes,
            Some(locks),
            &target,
        );
        retry.truncate(count);
        lod = retry;
        *error = e;
    }

    if lod.len() > target_count && config.simplify_fallback_sloppy {
        lod = simplify_fallback(mesh, indices, locks, target_count, error);
        // Scale the error up to account for appearance degradation.
        *error *= config.simplify_error_factor_sloppy;
    }

    // Optionally cap the error by edge length so subpixel triangles collapse
    // even when the attribute error stays high.
    if config.simplify_error_edge_limit > 0.0 {
        let stride = mesh.vertex_positions_stride / 4;
        let mut max_edge_sq = 0f32;

        for tri in indices.chunks_exact(3) {
            let p = |v: u32| {
                let at = v as usize * stride;
                [
                    mesh.vertex_positions[at],
                    mesh.vertex_positions[at + 1],
                    mesh.vertex_positions[at + 2],
                ]
            };
            let (va, vb, vc) = (p(tri[0]), p(tri[1]), p(tri[2]));

            let edge = |a: [f32; 3], b: [f32; 3]| {
                (a[0] - b[0]) * (a[0] - b[0])
                    + (a[1] - b[1]) * (a[1] - b[1])
                    + (a[2] - b[2]) * (a[2] - b[2])
            };
            let eab = edge(va, vb);
            let eac = edge(va, vc);
            let ebc = edge(vb, vc);

            let emax = eab.max(eac).max(ebc);
            let emin = eab.min(eac).min(ebc);

            // Prefer the min edge (kills triangles under a pixel thick) with
            // a stopgap for long thin triangles like wires.
            max_edge_sq = max_edge_sq.max(emin.max(emax / 4.0));
        }

        *error = error.min(max_edge_sq.sqrt() * config.simplify_error_edge_limit);
    }

    lod
}

/// Assembles a group's clusters (recomputing bounds when configured) and passes
/// them to `output`, returning the id `output` assigns to the group.
fn output_group(
    config: &Config,
    mesh: &Mesh,
    clusters: &[BuildCluster],
    group: &[i32],
    simplified: Bounds,
    depth: i32,
    output: &mut dyn FnMut(Group, &[Cluster]) -> i32,
) -> i32 {
    let group_clusters: Vec<Cluster> = group
        .iter()
        .map(|&i| {
            let cluster = &clusters[i as usize];
            Cluster {
                refined: cluster.refined,
                bounds: if config.optimize_bounds && cluster.refined != -1 {
                    bounds_compute(mesh, &cluster.indices, cluster.bounds.error)
                } else {
                    cluster.bounds
                },
                indices: &cluster.indices,
                vertex_count: cluster.vertices,
            }
        })
        .collect();

    output(Group { depth, simplified }, &group_clusters)
}

/// Builds the cluster LOD hierarchy, invoking `output` for every group as it
/// is generated (the returned id is recorded as [`Cluster::refined`] in the
/// clusters simplified out of that group). Returns the total cluster count.
pub fn build(
    config: Config,
    mesh: Mesh,
    output: &mut dyn FnMut(Group, &[Cluster]) -> i32,
) -> usize {
    assert!(mesh.vertex_attributes_stride.is_multiple_of(4));
    assert!(mesh.attribute_count * 4 <= mesh.vertex_attributes_stride);
    assert!(mesh.attribute_protect_mask < (1u32 << (mesh.vertex_attributes_stride / 4)));

    let mut locks = vec![0u8; mesh.vertex_count];

    // A position-only remap for cluster connectivity across attribute seams.
    let mut remap = vec![0u32; mesh.vertex_count];
    generate_position_remap(
        &mut remap,
        mesh.vertex_positions,
        mesh.vertex_count,
        mesh.vertex_positions_stride,
    );

    // Protect bits on attribute seams for permissive mode.
    if mesh.attribute_protect_mask != 0 {
        let max_attributes = mesh.vertex_attributes_stride / 4;

        for i in 0..mesh.vertex_count {
            let r = remap[i] as usize;

            for j in 0..max_attributes {
                if r != i
                    && (mesh.attribute_protect_mask & (1 << j)) != 0
                    && mesh.vertex_attributes[i * max_attributes + j]
                        != mesh.vertex_attributes[r * max_attributes + j]
                {
                    locks[i] |= SIMPLIFY_VERTEX_PROTECT;
                }
            }
        }
    }

    // The initial clusterization splits the original mesh; its bounds are
    // computed precisely, later levels inherit group-merged bounds.
    let mut clusters = clusterize(&config, &mesh, mesh.indices);
    for cluster in &mut clusters {
        cluster.bounds = bounds_compute(&mesh, &cluster.indices, 0.0);
    }

    let mut pending: Vec<i32> = (0..clusters.len() as i32).collect();
    let mut depth = 0;

    // Merge and simplify until nothing merges anymore.
    while pending.len() > 1 {
        let groups = partition(&config, &mesh, &clusters, &pending, &remap);

        pending.clear();

        // Lock group boundaries so the simplified result stays crack-free.
        lock_boundary(&mut locks, &groups, &clusters, &remap, mesh.vertex_lock);

        for group in &groups {
            let mut merged = Vec::with_capacity(group.len() * config.max_triangles * 3);
            for &c in group {
                merged.extend_from_slice(&clusters[c as usize].indices);
            }

            let target_size = ((merged.len() / 3) as f32 * config.simplify_ratio) as usize * 3;

            // Group bounds merge the input clusters' bounds; using precise
            // simplified-mesh bounds would break error monotonicity.
            let mut bounds = merge_groups(&clusters, group);

            let mut error = 0f32;
            let simplified = simplify(&config, &mesh, &merged, &locks, target_size, &mut error);
            if simplified.len() as f32 > merged.len() as f32 * config.simplify_threshold {
                // Simplification is stuck; emit a terminal group and abandon
                // the merge.
                bounds.error = f32::MAX;
                output_group(&config, &mesh, &clusters, group, bounds, depth, output);
                continue;
            }

            // Monotonic error accumulation, with an optional hierarchical
            // factor to separate transitions more.
            bounds.error = (bounds.error * config.simplify_error_merge_previous).max(error)
                + error * config.simplify_error_merge_additive;

            let refined = output_group(&config, &mesh, &clusters, group, bounds, depth, output);

            // The group's clusters are fully consumed.
            for &c in group {
                clusters[c as usize].indices = Vec::new();
            }

            let split = clusterize(&config, &mesh, &simplified);

            for mut cluster in split {
                cluster.refined = refined;

                // New clusters inherit the group-merged bounds so any group
                // they join computes conservative bounds.
                cluster.bounds = bounds;

                clusters.push(cluster);
                pending.push(clusters.len() as i32 - 1);
            }
        }

        depth += 1;
    }

    if let Some(&last) = pending.first() {
        assert_eq!(pending.len(), 1);
        let mut bounds = clusters[last as usize].bounds;
        bounds.error = f32::MAX;

        output_group(&config, &mesh, &clusters, &pending, bounds, depth, output);
    }

    clusters.len()
}

/// Upper bound on the node count [`build_hierarchy`] can produce.
pub fn build_hierarchy_bound(group_count: usize, node_width: usize, level_count: usize) -> usize {
    // Padded by level_count per iteration: the level distribution across the
    // forest is unknown ahead of time.
    let mut total = level_count;
    let mut frontier = group_count;
    while frontier > 1 {
        total += frontier + level_count;
        frontier = frontier.div_ceil(node_width);
    }
    total
}

/// Builds a spatial forest over the groups for accelerating visibility: one
/// tree per DAG level, roots first (nodes `0..level_count`), internal nodes
/// with up to `node_width` children, and one leaf per group.
pub fn build_hierarchy(
    nodes: &mut [Node],
    groups: &[Group],
    node_width: usize,
    level_count: usize,
) -> usize {
    // The per-level roots occupy the fixed front section.
    let mut offset = level_count;

    let mut order = vec![0u32; groups.len()];

    for level in 0..level_count {
        // Each tree starts from that level's groups as leaves.
        let mut row: Vec<Node> = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.depth == level as i32)
            .map(|(i, g)| Node {
                bounds: g.simplified,
                group: i as i32,
                child_offset: 0,
                child_count: 0,
            })
            .collect();

        // Build upward one level at a time, spatially grouping node centers.
        while row.len() > 1 {
            let count = row.len();
            let centers: Vec<f32> = row.iter().flat_map(|n| n.bounds.center).collect();
            spatial_cluster_points(&mut order[..count], &centers, count, 12, node_width);

            for i in 0..count {
                nodes[offset + i] = row[order[i] as usize];
            }

            row.clear();
            let mut i = 0;
            while i < count {
                // Every cluster except possibly the last is full.
                let children = node_width.min(count - i);
                let bounds: Vec<Bounds> = nodes[offset + i..offset + i + children]
                    .iter()
                    .map(|n| n.bounds)
                    .collect();
                row.push(Node {
                    bounds: bounds_merge(&bounds),
                    group: -1,
                    child_offset: (offset + i) as u32,
                    child_count: children as u32,
                });
                i += node_width;
            }

            offset += count;
        }

        // The level root goes into the fixed front section.
        assert_eq!(row.len(), 1);
        nodes[level] = row[0];
    }

    assert!(offset <= build_hierarchy_bound(groups.len(), node_width, level_count));
    offset
}
