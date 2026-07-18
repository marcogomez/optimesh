//! Cluster LOD (Nanite-style) demo: builds the cluster DAG via `clusterlod`,
//! prints per-level statistics, and simulates a BVH-driven LOD cut.
//!
//! For reference, see the original Nanite paper:
//! Brian Karis. Nanite: A Deep Dive. 2021
//!
//! Environment knobs: `DUMP=<level>` dumps a DAG cut as OBJ to stderr
//! (`DUMP=-1` cuts by screen-space error instead of level), `CLRT=<weight>`
//! switches to the ray-tracing configuration with the given fill weight and
//! enables SAH analysis.

use crate::clusterlod::{self, Bounds, Group, Node};
use crate::dump::{dump_obj, dump_obj_section};
use crate::mesh::{Vertex, VERTEX_SIZE};
use optimesh::indexgenerator::generate_position_remap;

/// Viewpoint for screen-space error estimation.
#[derive(Clone, Copy)]
struct Camera {
    position: [f32; 3],
    /// `projection[1][1]`, or cot(fovy/2).
    proj: f32,
    /// Positive near plane distance.
    znear: f32,
}

/// Approximate (perspective) projection error of a cluster in screen space
/// (0..1; multiply by screen height to get pixels).
///
/// For the DAG cut to be valid this must be monotonic: a parent cluster gets
/// a larger error. For simplicity we ignore perspective distortion and use
/// rotationally invariant projection size estimation.
fn bounds_error(bounds: &Bounds, camera: &Camera) -> f32 {
    let dx = bounds.center[0] - camera.position[0];
    let dy = bounds.center[1] - camera.position[1];
    let dz = bounds.center[2] - camera.position[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt() - bounds.radius;
    bounds.error / if d > camera.znear { d } else { camera.znear } * (camera.proj * 0.5)
}

/// Simulates a BVH-based LOD cut and returns its triangle count.
///
/// `group_clusters` gives each group's (offset, count) into `clusters`, which
/// holds (refined group, triangle count) per cluster.
fn count_triangles(
    nodes: &[Node],
    index: usize,
    groups: &[Group],
    group_clusters: &[(u32, u32)],
    clusters: &[(i32, u32)],
    camera: &Camera,
    threshold: f32,
) -> usize {
    let node = &nodes[index];

    // Prune the subtree once it's too detailed.
    if bounds_error(&node.bounds, camera) <= threshold {
        return 0;
    }

    let mut tris = 0;

    if node.group < 0 {
        // Internal node: recurse into children.
        for i in 0..node.child_count {
            tris += count_triangles(
                nodes,
                (node.child_offset + i) as usize,
                groups,
                group_clusters,
                clusters,
                camera,
                threshold,
            );
        }
    } else {
        // Leaf node: keep each cluster that is the least detailed one passing
        // the threshold.
        let (offset, count) = group_clusters[node.group as usize];
        for i in offset..offset + count {
            let (refined, triangles) = clusters[i as usize];
            if refined < 0
                || bounds_error(&groups[refined as usize].simplified, camera) <= threshold
            {
                tris += triangles as usize;
            }
        }
    }

    tris
}

/// C `atoi`: parses an optional sign and leading digits, 0 on no digits.
fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let (sign, digits) = match s.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1, s.strip_prefix('+').unwrap_or(s)),
    };
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    sign.saturating_mul(digits[..end].parse().unwrap_or(0)) as i32
}

/// C `atof`, restricted to the simple decimal forms the demo uses.
fn atof(s: &str) -> f32 {
    let s = s.trim_start();
    let end = s
        .find(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
        .unwrap_or(s.len());
    let mut end = end;
    while end > 0 && s[..end].parse::<f32>().is_err() {
        end -= 1;
    }
    s[..end].parse().unwrap_or(0.0)
}

/// Per-level aggregates collected from the output callback.
#[derive(Default)]
struct Stats {
    groups: usize,
    clusters: usize,
    triangles: usize,
    vertices: usize,

    full_clusters: usize,
    singleton_groups: usize,

    stuck_clusters: usize,
    stuck_triangles: usize,

    radius: f64,

    /// Per-cluster index copies for detailed connectivity analysis, with an
    /// empty entry marking each group boundary.
    indices: Vec<Vec<u32>>,
}

/// Runs the cluster-LOD demo over one mesh: builds the DAG, prints per-level
/// cluster and triangle statistics and a BVH-driven cut size, and, when `DUMP`
/// is set, writes a DAG cut to stderr as OBJ.
pub fn nanite(vertices: &[Vertex], indices: &[u32]) {
    let dump = std::env::var("DUMP").ok();
    let clrt = std::env::var("CLRT").ok();

    let mut config = clusterlod::default_config(/*max_triangles=*/ 128);

    if let Some(clrt) = &clrt {
        config = clusterlod::default_config_rt(config.max_triangles);
        config.cluster_fill_weight = atof(clrt);
    }

    let attribute_weights = [0.5f32, 0.5, 0.5];

    let vertex_floats: Vec<f32> = vertices
        .iter()
        .flat_map(|v| [v.px, v.py, v.pz, v.nx, v.ny, v.nz, v.tx, v.ty])
        .collect();

    let mesh = clusterlod::Mesh {
        indices,
        vertex_count: vertices.len(),
        vertex_positions: &vertex_floats,
        vertex_positions_stride: VERTEX_SIZE,
        // Attributes start at the normal; the protect mask selects tx/ty
        // relative to it.
        vertex_attributes: &vertex_floats[3..],
        vertex_attributes_stride: VERTEX_SIZE,
        attribute_weights: &attribute_weights,
        attribute_count: attribute_weights.len(),
        attribute_protect_mask: (1 << 3) | (1 << 4),
        vertex_lock: None,
    };

    let mut stats: Vec<Stats> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();

    // Per group: (offset, count) into cluster_data.
    let mut group_clusters: Vec<(u32, u32)> = Vec::new();
    // Per cluster: (refined group, triangle count).
    let mut cluster_data: Vec<(i32, u32)> = Vec::new();

    let mut cut: Vec<Vec<u32>> = Vec::new();
    let cut_level = match &dump {
        Some(dump) => atoi(dump),
        None => -2,
    };

    // For testing purposes, we can compute a DAG cut from a given viewpoint
    // and dump it as an OBJ.
    let mut maxx = 0f32;
    let mut maxy = 0f32;
    let mut maxz = 0f32;
    for v in vertices {
        maxx = maxx.max(v.px * 2.0);
        maxy = maxy.max(v.py * 2.0);
        maxz = maxz.max(v.pz * 2.0);
    }

    let threshold = 2e-3f32; // 2 pixels at 1080p
    let fovy = 60f32;
    let znear = 1e-2f32;
    // A truncated pi literal, not std::f32::consts::PI: the exact f32 value
    // here is deliberate, so the approx_constant lint is allowed.
    #[allow(clippy::approx_constant)]
    let proj = 1.0 / (fovy * 3.1415926 / 180.0 * 0.5).tan();

    let camera = Camera {
        position: [maxx, maxy, maxz],
        proj,
        znear,
    };

    clusterlod::build(config, mesh, &mut |group, clusters| {
        if stats.len() <= group.depth as usize {
            stats.push(Stats::default());
        }

        let level = &mut stats[group.depth as usize];

        level.groups += 1;
        level.clusters += clusters.len();
        if group.simplified.error == f32::MAX {
            level.stuck_clusters += clusters.len();
        }
        level.singleton_groups += usize::from(clusters.len() == 1);

        group_clusters.push((cluster_data.len() as u32, clusters.len() as u32));

        for cluster in clusters {
            cluster_data.push((cluster.refined, (cluster.indices.len() / 3) as u32));

            level.triangles += cluster.indices.len() / 3;
            if group.simplified.error == f32::MAX {
                level.stuck_triangles += cluster.indices.len() / 3;
            }
            level.vertices += cluster.vertex_count;

            level.full_clusters += usize::from(cluster.indices.len() == config.max_triangles * 3);
            level.radius += cluster.bounds.radius as f64;

            level.indices.push(cluster.indices.to_vec());

            // When requesting a DAG cut at a given level, we need to render
            // all terminal clusters at lower depth as well.
            if cut_level >= 0
                && (group.depth == cut_level
                    || (group.depth < cut_level && group.simplified.error == f32::MAX))
            {
                cut.push(cluster.indices.to_vec());
            }

            // When requesting a DAG cut from a viewpoint, we need to check if
            // each cluster is the least detailed cluster that passes the
            // error threshold.
            if cut_level == -1
                && (cluster.refined < 0
                    || bounds_error(&groups[cluster.refined as usize].simplified, &camera)
                        <= threshold)
                && bounds_error(&group.simplified, &camera) > threshold
            {
                cut.push(cluster.indices.to_vec());
            }
        }

        // Mark the end of the group for measure_boundary.
        level.indices.push(Vec::new());

        groups.push(group);
        groups.len() as i32 - 1
    });

    // For cluster connectivity analysis and boundary statistics, we need a
    // position-only remap that maps vertices with the same position to the
    // same index.
    let mut remap = vec![0u32; vertices.len()];
    generate_position_remap(&mut remap, &vertex_floats, vertices.len(), VERTEX_SIZE);

    let mut used = vec![0i32; vertices.len()];

    let mut lowest_clusters = 0usize;
    let mut lowest_triangles = 0usize;

    for (i, level) in stats.iter().enumerate() {
        lowest_clusters += level.stuck_clusters;
        lowest_triangles += level.stuck_triangles;

        let mut connected = 0usize;
        for cluster in &level.indices {
            connected += measure_components(&mut used, cluster, &remap) as usize;
        }

        let boundary = measure_boundary(&mut used, &level.indices, &remap);
        let saho = if clrt.is_some() {
            sah_overhead(&level.indices, vertices)
        } else {
            0.0
        };

        let inv_clusters = 1.0 / level.clusters as f64;

        print!(
            "lod {}: {} clusters ({:.1}% full, {:.1} tri/cl, {:.1} vtx/cl, {:.2} connected, {:.1} boundary, {:.1} partition, {} singletons, {:.3} sah overhead, {:.6} radius), {} triangles",
            i,
            level.clusters,
            level.full_clusters as f64 * inv_clusters * 100.0,
            level.triangles as f64 * inv_clusters,
            level.vertices as f64 * inv_clusters,
            connected as f64 * inv_clusters,
            boundary as f64 * inv_clusters,
            level.clusters as f64 / level.groups as f64,
            level.singleton_groups,
            saho,
            level.radius * inv_clusters,
            level.triangles
        );
        if level.stuck_clusters != 0 && level.clusters > 1 {
            print!(
                "; stuck {} clusters ({} triangles)",
                level.stuck_clusters, level.stuck_triangles
            );
        }
        println!();
    }

    println!("lowest lod: {lowest_clusters} clusters, {lowest_triangles} triangles");

    // Build a spatial hierarchy over the groups and use it to compute the cut
    // size from a given viewpoint.
    {
        let node_width = 8usize;
        // Groups are generated in order of increasing depth.
        let levels = groups
            .last()
            .expect("clusterlod build produced no groups")
            .depth as usize
            + 1;

        let mut nodes = vec![
            Node::default();
            clusterlod::build_hierarchy_bound(groups.len(), node_width, levels)
        ];
        let node_count = clusterlod::build_hierarchy(&mut nodes, &groups, node_width, levels);
        nodes.truncate(node_count);

        let mut bvh_tris = 0usize;
        // The hierarchy is a forest with one root per level.
        for i in 0..levels {
            bvh_tris += count_triangles(
                &nodes,
                i,
                &groups,
                &group_clusters,
                &cluster_data,
                &camera,
                threshold,
            );
        }
        println!("bvh cut (error {threshold:.3}): {bvh_tris} triangles");
    }

    if cut_level >= -1 {
        let cut_tris: usize = cut.iter().map(|cluster| cluster.len() / 3).sum();

        if cut_level >= 0 {
            println!("cut (level {cut_level}): {cut_tris} triangles");
        } else {
            println!("cut (error {threshold:.3}): {cut_tris} triangles");
        }

        dump_obj(vertices, &[], false);

        for cluster in &cut {
            dump_obj_section("cluster", cluster);
        }
    }
}

// What follows is code that is helpful for collecting metrics, visualizing
// cuts, etc. This code is not used in the actual clustering implementation.

/// Union-find find with path halving.
fn follow(parents: &mut [i32], mut index: i32) -> i32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }

    index
}

/// Counts connected components of one cluster via union-find over position-
/// remapped vertices; `parents` is vertex-sized scratch.
fn measure_components(parents: &mut [i32], indices: &[u32], remap: &[u32]) -> i32 {
    assert_eq!(parents.len(), remap.len());

    for &index in indices {
        let v = remap[index as usize];
        parents[v as usize] = v as i32;
    }

    for (i, &index) in indices.iter().enumerate() {
        let next = if i % 3 == 2 { i - 2 } else { i + 1 };

        let v0 = follow(parents, remap[index as usize] as i32);
        let v1 = follow(parents, remap[indices[next] as usize] as i32);

        parents[v0 as usize] = v1;
    }

    for &index in indices {
        let v = remap[index as usize] as usize;
        parents[v] = follow(parents, v as i32);
    }

    let mut roots = 0;
    for &index in indices {
        let v = remap[index as usize];
        roots += i32::from(parents[v as usize] == v as i32);
        // Make sure we only count each root once.
        parents[v as usize] = -1;
    }

    roots
}

/// Counts vertices shared between different groups of a level; `used` is
/// vertex-sized scratch and `clusters` uses empty entries as group markers.
fn measure_boundary(used: &mut [i32], clusters: &[Vec<u32>], remap: &[u32]) -> usize {
    for slot in used.iter_mut() {
        *slot = -1;
    }

    // Mark vertices that are used by multiple groups with -2.
    let mut group = 0;

    for cluster in clusters {
        group += i32::from(cluster.is_empty());

        for &index in cluster {
            let v = remap[index as usize] as usize;

            used[v] = if used[v] == -1 || used[v] == group {
                group
            } else {
                -2
            };
        }
    }

    let mut result = 0usize;

    for cluster in clusters {
        // Count vertices that are used by multiple groups and change marks
        // to -1.
        for &index in cluster {
            let v = remap[index as usize] as usize;

            result += usize::from(used[v] == -2);
            used[v] = if used[v] == -2 { -1 } else { used[v] };
        }

        // Change marks back from -1 to -2 for the next pass.
        for &index in cluster {
            let v = remap[index as usize] as usize;

            used[v] = if used[v] == -1 { -2 } else { used[v] };
        }
    }

    result
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy)]
struct Box3 {
    min: [f32; 3],
    max: [f32; 3],
}

/// Empty box with inverted bounds, the identity element for [`merge_box`].
const DUMMY_BOX: Box3 = Box3 {
    min: [f32::MAX; 3],
    max: [-f32::MAX; 3],
};

/// Expands `box_` to also enclose `other`.
fn merge_box(box_: &mut Box3, other: &Box3) {
    for k in 0..3 {
        box_.min[k] = if other.min[k] < box_.min[k] {
            other.min[k]
        } else {
            box_.min[k]
        };
        box_.max[k] = if other.max[k] > box_.max[k] {
            other.max[k]
        } else {
            box_.max[k]
        };
    }
}

/// Half the surface area of the box (the SAH area term).
fn surface(box_: &Box3) -> f32 {
    let sx = box_.max[0] - box_.min[0];
    let sy = box_.max[1] - box_.min[1];
    let sz = box_.max[2] - box_.min[2];
    sx * sy + sx * sz + sy * sz
}

/// Recursive top-down SAH cost over the boxes selected by `order`; `temp` is
/// same-sized scratch (the two swap roles at each level).
fn sah_cost_split(boxes: &[Box3], order: &mut [u32], temp: &mut [u32]) -> f32 {
    let count = order.len();

    let mut total = boxes[order[0] as usize];
    for &index in &order[1..] {
        merge_box(&mut total, &boxes[index as usize]);
    }

    let mut best_axis = -1i32;
    let mut best_bin = -1i32;
    let mut best_cost = f32::MAX;

    const BINS: usize = 15;

    for axis in 0..3 {
        let extent = total.max[axis] - total.min[axis];
        if extent <= 0.0 {
            continue;
        }

        let mut bins = [DUMMY_BOX; BINS];
        let mut counts = [0u32; BINS];

        for &index in order.iter() {
            let b = &boxes[index as usize];
            let p = (b.min[axis] + b.max[axis]) * 0.5;
            let bin = ((p - total.min[axis]) / extent * (BINS - 1) as f32 + 0.5) as usize;
            debug_assert!(bin < BINS);

            merge_box(&mut bins[bin], b);
            counts[bin] += 1;
        }

        let mut laccum = DUMMY_BOX;
        let mut raccum = DUMMY_BOX;
        let mut lcount = 0u32;
        let mut rcount = 0u32;
        let mut costs = [0f32; BINS];

        for i in 0..BINS - 1 {
            merge_box(&mut laccum, &bins[i]);
            merge_box(&mut raccum, &bins[BINS - 1 - i]);

            lcount += counts[i];
            costs[i] += if lcount != 0 {
                surface(&laccum) * lcount as f32
            } else {
                0.0
            };
            rcount += counts[BINS - 1 - i];
            costs[BINS - 2 - i] += if rcount != 0 {
                surface(&raccum) * rcount as f32
            } else {
                0.0
            };
        }

        for (i, &cost) in costs[..BINS - 1].iter().enumerate() {
            if cost < best_cost {
                best_cost = cost;
                best_bin = i as i32;
                best_axis = axis as i32;
            }
        }
    }

    if best_axis == -1 {
        return surface(&total) * count as f32;
    }

    let best_axis = best_axis as usize;
    let best_extent = total.max[best_axis] - total.min[best_axis];

    let mut offset0 = 0usize;
    let mut offset1 = count;

    for &index in order.iter() {
        let b = &boxes[index as usize];
        let p = (b.min[best_axis] + b.max[best_axis]) * 0.5;
        let bin = ((p - total.min[best_axis]) / best_extent * (BINS - 1) as f32 + 0.5) as i32;
        debug_assert!(bin >= 0 && (bin as usize) < BINS);

        if bin <= best_bin {
            temp[offset0] = index;
            offset0 += 1;
        } else {
            offset1 -= 1;
            temp[offset1] = index;
        }
    }

    assert_eq!(offset0, offset1);

    if offset0 == 0 || offset0 == count {
        return surface(&total) * count as f32;
    }

    // The partitioned temp becomes the next level's order, and vice versa.
    let (torder0, torder1) = temp.split_at_mut(offset0);
    let (order0, order1) = order.split_at_mut(offset0);

    surface(&total)
        + sah_cost_split(boxes, torder0, order0)
        + sah_cost_split(boxes, torder1, order1)
}

/// SAH cost of a top-down binned BVH over `boxes`; 0 for an empty slice.
fn sah_cost(boxes: &[Box3]) -> f32 {
    if boxes.is_empty() {
        return 0.0;
    }

    let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
    let mut temp = vec![0u32; boxes.len()];
    sah_cost_split(boxes, &mut order, &mut temp)
}

/// Ratio of a two-level (per-cluster BLAS + TLAS) SAH cost to a monolithic
/// BVH over the same triangles.
fn sah_overhead(clusters: &[Vec<u32>], vertices: &[Vertex]) -> f32 {
    let mut all_tris = Vec::new();
    let mut cluster_boxes = Vec::new();

    let mut sahc = 0f32;

    for cluster in clusters {
        if cluster.is_empty() {
            continue;
        }

        let mut cluster_tris = Vec::with_capacity(cluster.len() / 3);
        let mut cluster_box = DUMMY_BOX;

        for tri in cluster.chunks_exact(3) {
            let mut tri_box = DUMMY_BOX;

            for &index in tri {
                let vertex = &vertices[index as usize];

                let p = Box3 {
                    min: [vertex.px, vertex.py, vertex.pz],
                    max: [vertex.px, vertex.py, vertex.pz],
                };
                merge_box(&mut tri_box, &p);
            }

            merge_box(&mut cluster_box, &tri_box);

            all_tris.push(tri_box);
            cluster_tris.push(tri_box);
        }

        cluster_boxes.push(cluster_box);

        sahc += sah_cost(&cluster_tris);
        // The cluster box will be accounted for in the TLAS.
        sahc -= surface(&cluster_box);
    }

    sahc += sah_cost(&cluster_boxes);

    let saht = sah_cost(&all_tris);

    sahc / saht
}
