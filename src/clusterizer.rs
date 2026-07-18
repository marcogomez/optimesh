//! Construction of meshlets (small vertex/triangle clusters) for mesh shading,
//! by greedy connectivity-and-cone flow, by a trivial scan, or by a spatial
//! BVH split.
//!
//! The greedy builder grows each meshlet by repeatedly adding the adjacent
//! triangle that scores best on connectivity and cone tightness, falling back to
//! a kd-tree nearest-neighbor search across the mesh. The spatial builder sorts
//! triangles, then splits them with a surface-area-heuristic BVH. It is based on
//! Wihlidal, "Optimizing the Graphics Pipeline with Compute" (2016) and Wald and
//! Havran, "On building fast kd-Trees for Ray Tracing" (2006).

/// A meshlet: a range of the shared vertex and triangle index arrays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Meshlet {
    /// Start of this meshlet's vertices in the vertex array.
    pub vertex_offset: u32,
    /// Start of this meshlet's triangle indices in the triangle array.
    pub triangle_offset: u32,
    /// Number of vertices in this meshlet.
    pub vertex_count: u32,
    /// Number of triangles in this meshlet.
    pub triangle_count: u32,
}

/// Output buffers for the meshlet builders.
pub struct MeshletBuffers<'a> {
    /// Receives one [`Meshlet`] descriptor per meshlet.
    pub meshlets: &'a mut [Meshlet],
    /// Receives the per-meshlet vertex indirection (global vertex indices).
    pub vertices: &'a mut [u32],
    /// Receives the per-meshlet local triangle indices (3 bytes per triangle).
    pub triangles: &'a mut [u8],
}

/// Size and scoring controls for the greedy meshlet builders.
pub struct MeshletOptions {
    /// Maximum vertices per meshlet (3..=256).
    pub max_vertices: usize,
    /// Minimum triangles before a spatial split may end a meshlet.
    pub min_triangles: usize,
    /// Maximum triangles per meshlet (1..=512).
    pub max_triangles: usize,
    /// Weight (0..=1) of cone tightness against spatial distance in scoring.
    pub cone_weight: f32,
    /// When positive, allows ending a meshlet early once a fallback triangle is
    /// farther than this many expected radii away.
    pub split_factor: f32,
}

/// A vertex position buffer: positions strided by `stride` bytes, `count`
/// vertices total.
pub struct Positions<'a> {
    /// Position data; vertex `i` starts at byte `i * stride`.
    pub data: &'a [f32],
    /// Number of vertices.
    pub count: usize,
    /// Distance in bytes between consecutive vertices (a multiple of 4).
    pub stride: usize,
}

/// Cap on the seed-triangle pool carried across meshlets.
const MESHLET_MAX_SEEDS: usize = 256;
/// Seed triangles collected from each finished meshlet's boundary.
const MESHLET_ADD_SEEDS: usize = 4;
/// Cap on tree depth to bound recursion on malformed inputs.
const MESHLET_MAX_TREE_DEPTH: i32 = 50;

/// Vertex-to-triangle adjacency in compressed-row form; `counts` doubles as the
/// live triangle count, decremented as triangles are emitted.
struct TriangleAdjacency {
    counts: Vec<u32>,
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl TriangleAdjacency {
    /// Builds adjacency by counting, prefix-summing offsets, then scattering each
    /// triangle into its three vertices' lists.
    fn build(indices: &[u32], vertex_count: usize) -> Self {
        let mut counts = vec![0u32; vertex_count];
        for &index in indices {
            counts[index as usize] += 1;
        }

        let mut offsets = vec![0u32; vertex_count];
        let mut offset = 0u32;
        for (slot, &count) in offsets.iter_mut().zip(counts.iter()) {
            *slot = offset;
            offset += count;
        }

        let mut data = vec![0u32; indices.len()];
        let mut cursor = offsets.clone();
        for (triangle, corners) in indices.chunks_exact(3).enumerate() {
            for &index in corners {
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

/// Resets the per-vertex meshlet-local index table to "unused" (-1), touching
/// only referenced vertices for sparse inputs.
fn clear_used(used: &mut [i16], indices: &[u32]) {
    if used.len() <= indices.len() {
        used.fill(-1);
    } else {
        for &index in indices {
            used[index as usize] = -1;
        }
    }
}

/// A triangle or meshlet centroid (p) and normal (n).
#[derive(Clone, Copy, Default)]
struct Cone {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
}

impl Cone {
    /// The centroid position, used as the kd-tree and BVH sort key.
    fn centroid(&self) -> [f32; 3] {
        [self.px, self.py, self.pz]
    }
}

/// Scores a candidate triangle by distance and cone spread; lower is better.
fn meshlet_score(distance: f32, spread: f32, cone_weight: f32, expected_radius: f32) -> f32 {
    let cone = 1.0 - spread * cone_weight;
    let cone_clamped = if cone < 1e-3 { 1e-3 } else { cone };
    (1.0 + distance / expected_radius * (1.0 - cone_weight)) * cone_clamped
}

/// Normalizes an accumulated meshlet cone (averaged centroid, unit normal).
fn meshlet_cone(acc: &Cone, triangle_count: u32) -> Cone {
    let mut result = *acc;

    let center_scale = if triangle_count == 0 {
        0.0
    } else {
        1.0 / triangle_count as f32
    };
    result.px *= center_scale;
    result.py *= center_scale;
    result.pz *= center_scale;

    let axis_length = result.nx * result.nx + result.ny * result.ny + result.nz * result.nz;
    let axis_scale = if axis_length == 0.0 {
        0.0
    } else {
        1.0 / axis_length.sqrt()
    };
    result.nx *= axis_scale;
    result.ny *= axis_scale;
    result.nz *= axis_scale;

    result
}

/// Precomputes each triangle's centroid and unit normal, returning the summed
/// cross-product magnitude (twice the total triangle area).
fn compute_triangle_cones(
    triangles: &mut [Cone],
    indices: &[u32],
    vertex_positions: &[f32],
    vertex_stride: usize,
) -> f32 {
    let position = |v: u32| -> [f32; 3] {
        let base = v as usize * vertex_stride;
        [
            vertex_positions[base],
            vertex_positions[base + 1],
            vertex_positions[base + 2],
        ]
    };

    let mut mesh_area = 0.0f32;
    for (triangle, corners) in indices.chunks_exact(3).enumerate() {
        let p0 = position(corners[0]);
        let p1 = position(corners[1]);
        let p2 = position(corners[2]);

        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let normal_x = e1[1] * e2[2] - e1[2] * e2[1];
        let normal_y = e1[2] * e2[0] - e1[0] * e2[2];
        let normal_z = e1[0] * e2[1] - e1[1] * e2[0];

        let area = (normal_x * normal_x + normal_y * normal_y + normal_z * normal_z).sqrt();
        let inv_area = if area == 0.0 { 0.0 } else { 1.0 / area };

        triangles[triangle] = Cone {
            px: (p0[0] + p1[0] + p2[0]) / 3.0,
            py: (p0[1] + p1[1] + p2[1]) / 3.0,
            pz: (p0[2] + p1[2] + p2[2]) / 3.0,
            nx: normal_x * inv_area,
            ny: normal_y * inv_area,
            nz: normal_z * inv_area,
        };

        mesh_area += area;
    }

    mesh_area
}

/// Emits triangles into meshlets, flushing the current meshlet when it would
/// overflow its vertex or triangle budget.
struct MeshletSink<'a> {
    meshlets: &'a mut [Meshlet],
    vertices: &'a mut [u32],
    triangles: &'a mut [u8],
    max_vertices: usize,
    max_triangles: usize,
}

impl MeshletSink<'_> {
    /// Adds triangle `abc` to `meshlet`, flushing the full meshlet to slot
    /// `meshlet_offset` first if needed (or when `split` is set). Returns whether
    /// a meshlet was flushed.
    fn append(
        &mut self,
        meshlet: &mut Meshlet,
        abc: [u32; 3],
        used: &mut [i16],
        meshlet_offset: usize,
        split: bool,
    ) -> bool {
        let [a, b, c] = abc;

        let used_extra = (used[a as usize] < 0) as usize
            + (used[b as usize] < 0) as usize
            + (used[c as usize] < 0) as usize;

        let mut result = false;
        if meshlet.vertex_count as usize + used_extra > self.max_vertices
            || meshlet.triangle_count as usize >= self.max_triangles
            || split
        {
            self.meshlets[meshlet_offset] = *meshlet;

            for j in 0..meshlet.vertex_count as usize {
                used[self.vertices[meshlet.vertex_offset as usize + j] as usize] = -1;
            }

            meshlet.vertex_offset += meshlet.vertex_count;
            meshlet.triangle_offset += meshlet.triangle_count * 3;
            meshlet.vertex_count = 0;
            meshlet.triangle_count = 0;
            result = true;
        }

        // each used[] slot is re-read just before its check (after the flush and
        // after earlier corners updated it), so a repeated vertex in a degenerate
        // triangle aliases to the same local index
        let mut av = used[a as usize];
        if av < 0 {
            av = meshlet.vertex_count as i16;
            used[a as usize] = av;
            self.vertices[meshlet.vertex_offset as usize + meshlet.vertex_count as usize] = a;
            meshlet.vertex_count += 1;
        }
        let mut bv = used[b as usize];
        if bv < 0 {
            bv = meshlet.vertex_count as i16;
            used[b as usize] = bv;
            self.vertices[meshlet.vertex_offset as usize + meshlet.vertex_count as usize] = b;
            meshlet.vertex_count += 1;
        }
        let mut cv = used[c as usize];
        if cv < 0 {
            cv = meshlet.vertex_count as i16;
            used[c as usize] = cv;
            self.vertices[meshlet.vertex_offset as usize + meshlet.vertex_count as usize] = c;
            meshlet.vertex_count += 1;
        }

        let base = meshlet.triangle_offset as usize + meshlet.triangle_count as usize * 3;
        self.triangles[base] = av as u8;
        self.triangles[base + 1] = bv as u8;
        self.triangles[base + 2] = cv as u8;
        meshlet.triangle_count += 1;

        result
    }
}

/// Inputs the neighbor-triangle search needs besides the current meshlet state.
struct FlowState<'a> {
    indices: &'a [u32],
    adjacency: &'a TriangleAdjacency,
    triangles: &'a [Cone],
    live_triangles: &'a [u32],
    used: &'a [i16],
}

/// Picks the best adjacent triangle to add next, by a topology priority then a
/// distance/cone score, or `u32::MAX` if none.
fn neighbor_triangle(
    meshlet: &Meshlet,
    cone: &Cone,
    meshlet_vertices: &[u32],
    flow: &FlowState,
    expected_radius: f32,
    cone_weight: f32,
) -> u32 {
    let mut best_triangle = u32::MAX;
    let mut best_priority = 5;
    let mut best_score = f32::MAX;

    for i in 0..meshlet.vertex_count as usize {
        let index = meshlet_vertices[meshlet.vertex_offset as usize + i] as usize;
        let begin = flow.adjacency.offsets[index] as usize;
        let end = begin + flow.adjacency.counts[index] as usize;

        for &triangle in &flow.adjacency.data[begin..end] {
            let a = flow.indices[triangle as usize * 3] as usize;
            let b = flow.indices[triangle as usize * 3 + 1] as usize;
            let c = flow.indices[triangle as usize * 3 + 2] as usize;

            let extra =
                (flow.used[a] < 0) as i32 + (flow.used[b] < 0) as i32 + (flow.used[c] < 0) as i32;

            // topology priority, lower is better: 0 adds no new vertex, and
            // triangles that use up a vertex's last live triangles rank ahead
            let priority = if extra == 0 {
                0
            } else if flow.live_triangles[a] == 1
                || flow.live_triangles[b] == 1
                || flow.live_triangles[c] == 1
            {
                1
            } else if (flow.live_triangles[a] == 2) as i32
                + (flow.live_triangles[b] == 2) as i32
                + (flow.live_triangles[c] == 2) as i32
                >= 2
            {
                1 + extra
            } else {
                2 + extra
            };

            // topology priority dominates the score, so skip scoring when worse
            if priority > best_priority {
                continue;
            }

            let tri = &flow.triangles[triangle as usize];
            let dx = tri.px - cone.px;
            let dy = tri.py - cone.py;
            let dz = tri.pz - cone.pz;
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            let spread = tri.nx * cone.nx + tri.ny * cone.ny + tri.nz * cone.nz;
            let score = meshlet_score(distance, spread, cone_weight, expected_radius);

            if priority < best_priority || score < best_score {
                best_triangle = triangle;
                best_priority = priority;
                best_score = score;
            }
        }
    }

    best_triangle
}

/// Collects up to [`MESHLET_ADD_SEEDS`] seed triangles for the next meshlet,
/// favoring low live-triangle neighbors near the mesh corner.
fn append_seed_triangles(
    seeds: &mut [u32],
    meshlet: &Meshlet,
    meshlet_vertices: &[u32],
    flow: &FlowState,
    corner: [f32; 3],
) -> usize {
    let mut best_seeds = [u32::MAX; MESHLET_ADD_SEEDS];
    let mut best_live = [u32::MAX; MESHLET_ADD_SEEDS];
    let mut best_score = [f32::MAX; MESHLET_ADD_SEEDS];

    for i in 0..meshlet.vertex_count as usize {
        let index = meshlet_vertices[meshlet.vertex_offset as usize + i] as usize;
        let begin = flow.adjacency.offsets[index] as usize;
        let end = begin + flow.adjacency.counts[index] as usize;

        let mut best_neighbor = u32::MAX;
        let mut best_neighbor_live = u32::MAX;
        for &triangle in &flow.adjacency.data[begin..end] {
            let a = flow.indices[triangle as usize * 3] as usize;
            let b = flow.indices[triangle as usize * 3 + 1] as usize;
            let c = flow.indices[triangle as usize * 3 + 2] as usize;
            let live = flow.live_triangles[a] + flow.live_triangles[b] + flow.live_triangles[c];
            if live < best_neighbor_live {
                best_neighbor = triangle;
                best_neighbor_live = live;
            }
        }

        if best_neighbor == u32::MAX {
            continue;
        }

        let tri = &flow.triangles[best_neighbor as usize];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let neighbor_score = (dx * dx + dy * dy + dz * dz).sqrt();

        for j in 0..MESHLET_ADD_SEEDS {
            // non-strict comparison reduces duplicate seeds
            if best_neighbor_live < best_live[j]
                || (best_neighbor_live == best_live[j] && neighbor_score <= best_score[j])
            {
                best_seeds[j] = best_neighbor;
                best_live[j] = best_neighbor_live;
                best_score[j] = neighbor_score;
                break;
            }
        }
    }

    let mut seed_count = 0;
    for &seed in &best_seeds {
        if seed != u32::MAX {
            seeds[seed_count] = seed;
            seed_count += 1;
        }
    }
    seed_count
}

/// Removes already-emitted triangles from the seed pool, preserving order.
fn prune_seed_triangles(seeds: &mut [u32], seed_count: usize, emitted_flags: &[u8]) -> usize {
    let mut result = 0;
    for i in 0..seed_count {
        let index = seeds[i];
        seeds[result] = index;
        result += (emitted_flags[index as usize] == 0) as usize;
    }
    result
}

/// Picks the seed triangle with the lowest live count nearest the mesh corner.
fn select_seed_triangle(
    seeds: &[u32],
    seed_count: usize,
    indices: &[u32],
    triangles: &[Cone],
    live_triangles: &[u32],
    corner: [f32; 3],
) -> u32 {
    let mut best_seed = u32::MAX;
    let mut best_live = u32::MAX;
    let mut best_score = f32::MAX;

    for &index in &seeds[..seed_count] {
        let a = indices[index as usize * 3] as usize;
        let b = indices[index as usize * 3 + 1] as usize;
        let c = indices[index as usize * 3 + 2] as usize;
        let live = live_triangles[a] + live_triangles[b] + live_triangles[c];

        let tri = &triangles[index as usize];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = (dx * dx + dy * dy + dz * dz).sqrt();

        if live < best_live || (live == best_live && score < best_score) {
            best_seed = index;
            best_live = live;
            best_score = score;
        }
    }

    best_seed
}

/// A kd-tree node: a split plane (branch) or a point index (leaf), with the axis
/// in the low two bits and the child/point count in the rest.
#[derive(Clone, Copy, Default)]
struct KdNode {
    value: u32,
    axis_children: u32,
}

impl KdNode {
    /// The split axis (0, 1, or 2) for a branch, or 3 to mark a leaf.
    fn axis(&self) -> u32 {
        self.axis_children & 3
    }
    /// For a branch, the encoded offset to its right child; for a leaf, the
    /// number of points it holds.
    fn children(&self) -> u32 {
        self.axis_children >> 2
    }
    /// Sets the axis bits, leaving the child/count bits untouched.
    fn set_axis(&mut self, axis: u32) {
        self.axis_children = (self.axis_children & !3) | (axis & 3);
    }
    /// Sets the child/count bits, leaving the axis bits untouched.
    fn set_children(&mut self, children: u32) {
        self.axis_children = (self.axis_children & 3) | (children << 2);
    }
    /// The split plane position, read back from a branch node's value bits.
    fn split(&self) -> f32 {
        f32::from_bits(self.value)
    }
}

/// Partitions point indices around `pivot` on `axis`, returning the split point.
fn kdtree_partition(
    indices: &mut [u32],
    count: usize,
    triangles: &[Cone],
    axis: usize,
    pivot: f32,
) -> usize {
    let mut m = 0usize;
    for i in 0..count {
        let v = triangles[indices[i] as usize].centroid()[axis];
        indices.swap(m, i);
        m += (v < pivot) as usize;
    }
    m
}

/// Writes a leaf holding `count` points starting at `offset`, returning the next
/// free node offset.
fn kdtree_build_leaf(offset: usize, nodes: &mut [KdNode], indices: &[u32], count: usize) -> usize {
    nodes[offset].value = indices[0];
    nodes[offset].set_axis(3);
    nodes[offset].set_children(count as u32);

    for i in 1..count {
        nodes[offset + i].value = indices[i];
        nodes[offset + i].set_axis(3);
        nodes[offset + i].set_children(u32::MAX >> 2);
    }

    offset + count
}

/// Recursively builds a kd-tree over the triangle centroids.
fn kdtree_build(
    offset: usize,
    nodes: &mut [KdNode],
    triangles: &[Cone],
    indices: &mut [u32],
    count: usize,
    leaf_size: usize,
    depth: i32,
) -> usize {
    if count <= leaf_size {
        return kdtree_build_leaf(offset, nodes, indices, count);
    }

    // Welford's running mean and variance over the centroids; the widest-variance
    // axis becomes the split axis
    let mut mean = [0.0f32; 3];
    let mut vars = [0.0f32; 3];
    let mut run_count = 1.0f32;
    let mut run_scale = 1.0f32;
    for &index in &indices[..count] {
        let point = triangles[index as usize].centroid();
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
    let middle = kdtree_partition(indices, count, triangles, axis, split);

    if middle <= leaf_size / 2 || middle >= count - leaf_size / 2 || depth >= MESHLET_MAX_TREE_DEPTH
    {
        return kdtree_build_leaf(offset, nodes, indices, count);
    }

    nodes[offset].value = split.to_bits();
    nodes[offset].set_axis(axis as u32);

    let next_offset = kdtree_build(
        offset + 1,
        nodes,
        triangles,
        indices,
        middle,
        leaf_size,
        depth + 1,
    );
    nodes[offset].set_children((next_offset - offset - 1) as u32);

    let (_, right) = indices.split_at_mut(middle);
    kdtree_build(
        next_offset,
        nodes,
        triangles,
        right,
        count - middle,
        leaf_size,
        depth + 1,
    )
}

/// Finds the nearest not-yet-emitted point to `position`, updating `result` and
/// `limit`, and deactivating exhausted subtrees as it goes.
fn kdtree_nearest(
    nodes: &mut [KdNode],
    root: usize,
    triangles: &[Cone],
    emitted_flags: &[u8],
    position: [f32; 3],
    result: &mut u32,
    limit: &mut f32,
) {
    if nodes[root].children() == 0 {
        return;
    }

    if nodes[root].axis() == 3 {
        let mut inactive = true;
        for i in 0..nodes[root].children() as usize {
            let index = nodes[root + i].value;
            if emitted_flags[index as usize] != 0 {
                continue;
            }
            inactive = false;

            let point = triangles[index as usize].centroid();
            let dx = point[0] - position[0];
            let dy = point[1] - position[1];
            let dz = point[2] - position[2];
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            if distance < *limit {
                *result = index;
                *limit = distance;
            }
        }

        if inactive {
            nodes[root].set_children(0);
        }
    } else {
        let delta = position[nodes[root].axis() as usize] - nodes[root].split();
        let first = if delta <= 0.0 {
            0
        } else {
            nodes[root].children()
        };
        let second = first ^ nodes[root].children();

        if (nodes[root + 1 + first as usize].children()
            | nodes[root + 1 + second as usize].children())
            == 0
        {
            nodes[root].set_children(0);
        }

        kdtree_nearest(
            nodes,
            root + 1 + first as usize,
            triangles,
            emitted_flags,
            position,
            result,
            limit,
        );

        if delta.abs() <= *limit {
            kdtree_nearest(
                nodes,
                root + 1 + second as usize,
                triangles,
                emitted_flags,
                position,
                result,
                limit,
            );
        }
    }
}

/// An axis-aligned bounding box around a triangle.
#[derive(Clone, Copy)]
#[repr(C)]
struct Box {
    min: [f32; 3],
    max: [f32; 3],
}

/// Four-lane views over a box, used only to feed the vector merge.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Box {
    /// The lower bound plus the first upper lane, as one vector's worth.
    ///
    /// The bounds sit next to each other, so a four-lane view starting at either
    /// one stays inside the box. The extra lane never reaches the result.
    fn lead(&self) -> &[f32; 4] {
        let flat: &[f32; 6] = self.as_flat();
        flat[0..4].try_into().expect("six floats hold four")
    }

    /// The upper bound, reached from one lane early so the view stays in bounds.
    fn trail(&self) -> &[f32; 4] {
        let flat: &[f32; 6] = self.as_flat();
        flat[2..6].try_into().expect("six floats hold four")
    }

    /// The two bounds as one contiguous run.
    fn as_flat(&self) -> &[f32; 6] {
        // SAFETY: repr(C) lays the two [f32; 3] fields out back to back with no
        // padding, which is exactly a [f32; 6].
        #[allow(unsafe_code)]
        unsafe {
            &*(self as *const Box as *const [f32; 6])
        }
    }
}

/// A box accumulator that merges boxes and returns the half-surface-area.
///
/// The bounds carry a fourth lane so a vector load covers each one whole. Only
/// the first three lanes are meaningful; the fourth never reaches the result.
#[derive(Clone, Copy)]
struct BoxAccum {
    min: [f32; 4],
    max: [f32; 4],
}

impl BoxAccum {
    /// An empty accumulator, seeded so the first merged box sets the bounds.
    fn empty() -> Self {
        BoxAccum {
            min: [f32::MAX; 4],
            max: [-f32::MAX; 4],
        }
    }

    /// Grows to include `other` and returns the merged half-surface-area.
    fn merge(&mut self, other: &Box) -> f32 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline, so entering the vector
            // path is always sound here.
            #[allow(unsafe_code)]
            return unsafe { self.merge_sse(other) };
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        {
            // SAFETY: NEON is part of the aarch64 baseline, so entering the vector
            // path is always sound here.
            #[allow(unsafe_code)]
            return unsafe { self.merge_neon(other) };
        }
        #[allow(unreachable_code)]
        self.merge_scalar(other)
    }

    /// The NEON accumulator step.
    ///
    /// `other` is three floats per bound, so its upper bound is lifted with a
    /// load that starts one lane early and an extract, which keeps the read
    /// inside the box rather than running past it.
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    #[target_feature(enable = "neon")]
    fn merge_neon(&mut self, other: &Box) -> f32 {
        use crate::simd::neon::{load_f32x4, store_f32x4};
        use core::arch::aarch64::*;

        // lanes: min0 min1 min2 max0
        let omin = load_f32x4(other.lead());
        // lanes: min2 max0 max1 max2, rotated so max0 max1 max2 fill the low lanes
        let ov = load_f32x4(other.trail());
        let omax = vextq_f32::<1>(ov, ov);

        let min = vminq_f32(load_f32x4(&self.min), omin);
        let max = vmaxq_f32(load_f32x4(&self.max), omax);

        store_f32x4(&mut self.min, min);
        store_f32x4(&mut self.max, max);

        let size = vsubq_f32(max, min);
        // rotate to (y, z, x, ...), so the product pairs each extent with the next
        let rot = vextq_f32::<3>(size, size);
        let size_yzx = vextq_f32::<2>(rot, size);
        let mul = vmulq_f32(size, size_yzx);

        // summed in the scalar order: (x*y + y*z) + z*x
        let sum_xy = vgetq_lane_f32::<0>(mul) + vgetq_lane_f32::<1>(mul);
        sum_xy + vgetq_lane_f32::<2>(mul)
    }

    /// The exact-arithmetic accumulator step.
    #[cfg_attr(
        all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    fn merge_scalar(&mut self, other: &Box) -> f32 {
        for k in 0..3 {
            self.min[k] = if other.min[k] < self.min[k] {
                other.min[k]
            } else {
                self.min[k]
            };
            self.max[k] = if other.max[k] > self.max[k] {
                other.max[k]
            } else {
                self.max[k]
            };
        }
        let sx = self.max[0] - self.min[0];
        let sy = self.max[1] - self.min[1];
        let sz = self.max[2] - self.min[2];
        sx * sy + sy * sz + sz * sx
    }

    /// The SSE2 accumulator step.
    ///
    /// `other` is three floats per bound, so its upper bound is lifted with a
    /// load that starts one lane early and a shuffle, which keeps the read
    /// inside the box rather than running past it.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "sse2")]
    fn merge_sse(&mut self, other: &Box) -> f32 {
        use crate::simd::x86::{load_f32x4, store_f32x4};
        use core::arch::x86_64::*;

        // lanes: min0 min1 min2 max0
        let omin = load_f32x4(other.lead());
        // lanes: min2 max0 max1 max2, shuffled down to max0 max1 max2 max2
        let ov = load_f32x4(other.trail());
        let omax = _mm_shuffle_ps::<0b11_11_10_01>(ov, ov);

        let min = _mm_min_ps(load_f32x4(&self.min), omin);
        let max = _mm_max_ps(load_f32x4(&self.max), omax);

        store_f32x4(&mut self.min, min);
        store_f32x4(&mut self.max, max);

        let size = _mm_sub_ps(max, min);
        // (y, z, x, x), so the product pairs each extent with the next
        let size_yzx = _mm_shuffle_ps::<0b00_00_10_01>(size, size);
        let mul = _mm_mul_ps(size, size_yzx);

        // summed in the scalar order: (x*y + y*z) + z*x
        let sum_xy = _mm_add_ss(mul, _mm_shuffle_ps::<0b01_01_01_01>(mul, mul));
        let sum_xyz = _mm_add_ss(sum_xy, _mm_shuffle_ps::<0b10_10_10_10>(mul, mul));

        _mm_cvtss_f32(sum_xyz)
    }
}

/// Maps a float's bits to an order-preserving unsigned key for radix sorting.
fn radix_float(v: u32) -> u32 {
    let mask = ((v as i32) >> 31) as u32 | 0x8000_0000;
    v ^ mask
}

/// Builds three 10-bit prefix-sum histograms over the float keys, dropping the
/// low 2 bits.
fn compute_histogram(histogram: &mut [[u32; 3]; 1024], keys: &[f32], count: usize) {
    *histogram = [[0u32; 3]; 1024];
    for &key in &keys[..count] {
        let id = radix_float(key.to_bits());
        histogram[((id >> 2) & 1023) as usize][0] += 1;
        histogram[((id >> 12) & 1023) as usize][1] += 1;
        histogram[((id >> 22) & 1023) as usize][2] += 1;
    }

    let mut sum = [0u32; 3];
    for bucket in histogram.iter_mut() {
        let counts = *bucket;
        bucket[0] = sum[0];
        bucket[1] = sum[1];
        bucket[2] = sum[2];
        sum[0] += counts[0];
        sum[1] += counts[1];
        sum[2] += counts[2];
    }
}

/// One stable counting-sort pass over a 10-bit digit of the float keys.
fn radix_pass(
    destination: &mut [u32],
    source: &[u32],
    keys: &[f32],
    count: usize,
    histogram: &mut [[u32; 3]; 1024],
    pass: usize,
) {
    let shift = pass * 10 + 2;
    for &index in &source[..count] {
        let id = ((radix_float(keys[index as usize].to_bits()) >> shift) & 1023) as usize;
        destination[histogram[id][pass] as usize] = index;
        histogram[id][pass] += 1;
    }
}

/// Computes per-triangle boxes and writes centroids (one axis-major plane per
/// axis) for sorting.
fn bvh_prepare(
    boxes: &mut [Box],
    centroids: &mut [f32],
    indices: &[u32],
    face_count: usize,
    vertex_positions: &[f32],
    vertex_stride: usize,
) {
    let position = |v: u32| -> [f32; 3] {
        let base = v as usize * vertex_stride;
        [
            vertex_positions[base],
            vertex_positions[base + 1],
            vertex_positions[base + 2],
        ]
    };

    for (i, corners) in indices.chunks_exact(3).enumerate() {
        let va = position(corners[0]);
        let vb = position(corners[1]);
        let vc = position(corners[2]);

        for k in 0..3 {
            let mut lo = if va[k] < vb[k] { va[k] } else { vb[k] };
            lo = if vc[k] < lo { vc[k] } else { lo };
            let mut hi = if va[k] > vb[k] { va[k] } else { vb[k] };
            hi = if vc[k] > hi { vc[k] } else { hi };
            boxes[i].min[k] = lo;
            boxes[i].max[k] = hi;
            centroids[i + face_count * k] = (lo + hi) / 2.0;
        }
    }
}

/// Counts unique vertices across the triangles in `order`, optionally recording
/// the running count per position; restores `used` to -1.
fn bvh_count_vertices(
    order: &[u32],
    count: usize,
    used: &mut [i16],
    indices: &[u32],
    out: Option<&mut [u32]>,
) -> usize {
    let mut used_vertices = 0usize;
    if let Some(out) = out {
        for i in 0..count {
            let index = order[i] as usize;
            let a = indices[index * 3] as usize;
            let b = indices[index * 3 + 1] as usize;
            let c = indices[index * 3 + 2] as usize;
            used_vertices +=
                (used[a] < 0) as usize + (used[b] < 0) as usize + (used[c] < 0) as usize;
            used[a] = 1;
            used[b] = 1;
            used[c] = 1;
            out[i] = used_vertices as u32;
        }
    } else {
        for &index in &order[..count] {
            let index = index as usize;
            let a = indices[index * 3] as usize;
            let b = indices[index * 3 + 1] as usize;
            let c = indices[index * 3 + 2] as usize;
            used_vertices +=
                (used[a] < 0) as usize + (used[b] < 0) as usize + (used[c] < 0) as usize;
            used[a] = 1;
            used[b] = 1;
            used[c] = 1;
        }
    }

    for &index in &order[..count] {
        let index = index as usize;
        used[indices[index * 3] as usize] = -1;
        used[indices[index * 3 + 1] as usize] = -1;
        used[indices[index * 3 + 2] as usize] = -1;
    }

    used_vertices
}

/// Marks a meshlet boundary at the start of a `count`-triangle leaf.
fn bvh_pack_leaf(boundary: &mut [u8], count: usize) {
    boundary[0] = 1;
    boundary[1..count].fill(0);
}

/// Greedily packs a tail of triangles into leaves bounded by vertex or triangle
/// limits when no good split exists.
fn bvh_pack_tail(
    boundary: &mut [u8],
    order: &[u32],
    count: usize,
    used: &mut [i16],
    indices: &[u32],
    max_vertices: usize,
    max_triangles: usize,
) {
    let mut i = 0;
    while i < count {
        let chunk = if i + max_triangles <= count {
            max_triangles
        } else {
            count - i
        };
        if bvh_count_vertices(&order[i..], chunk, used, indices, None) <= max_vertices {
            bvh_pack_leaf(&mut boundary[i..], chunk);
            i += chunk;
        } else {
            bvh_pack_leaf(&mut boundary[i..], max_vertices / 3);
            i += max_vertices / 3;
        }
    }
}

/// Reports whether `count` can be written as a sum of values in `min..=max`.
fn bvh_divisible(count: usize, min: usize, max: usize) -> bool {
    if min * 2 <= max {
        count >= min
    } else {
        count % min <= (count / min) * (max - min)
    }
}

/// Computes inclusive left and right surface areas across the sorted order.
fn bvh_compute_area(areas: &mut [f32], boxes: &[Box], order: &[u32], count: usize) {
    let mut left = BoxAccum::empty();
    let mut right = BoxAccum::empty();
    for i in 0..count {
        areas[i] = left.merge(&boxes[order[i] as usize]);
        areas[i + count] = right.merge(&boxes[order[count - 1 - i] as usize]);
    }
}

/// Size budget and fill model for one SAH pivot search.
struct PivotParams {
    count: usize,
    step: usize,
    min: usize,
    max: usize,
    fill: f32,
    maxfill: usize,
}

/// Finds the surface-area-heuristic best split, returning the split index (0 if
/// none) and writing its cost.
fn bvh_pivot(
    areas: &[f32],
    vertices: Option<&[u32]>,
    params: &PivotParams,
    out_cost: &mut f32,
) -> usize {
    let count = params.count;
    let (min, max) = (params.min, params.max);
    let maxfill = params.maxfill;

    let aligned = count >= min * 2 && bvh_divisible(count, min, max);
    let end = if aligned { count - min } else { count - 1 };
    let inv_maxfill = 1.0 / maxfill as i32 as f32;

    let mut best_split = 0usize;
    let mut best_cost = f32::MAX;

    let mut i = min - 1;
    while i < end {
        let left_split = i + 1;
        let right_split = count - (i + 1);

        if !bvh_divisible(left_split, min, max)
            || (aligned && !bvh_divisible(right_split, min, max))
        {
            i += params.step;
            continue;
        }

        let left_area = areas[i];
        let right_area = areas[(count - 1 - (i + 1)) + count];
        let mut cost =
            left_area * (left_split as i32 as f32) + right_area * (right_split as i32 as f32);

        if cost > best_cost {
            i += params.step;
            continue;
        }

        let left_fill = vertices.map_or(left_split, |v| v[i] as usize);
        let right_fill = vertices.map_or(right_split, |v| v[i] as usize);

        let left_rest = ((left_fill + maxfill - 1) as i32 as f32 * inv_maxfill) as i32
            * maxfill as i32
            - left_fill as i32;
        let right_rest = ((right_fill + maxfill - 1) as i32 as f32 * inv_maxfill) as i32
            * maxfill as i32
            - right_fill as i32;

        cost += params.fill * (left_rest as f32 * left_area + right_rest as f32 * right_area);

        if cost < best_cost {
            best_cost = cost;
            best_split = i + 1;
        }

        i += params.step;
    }

    *out_cost = best_cost;
    best_split
}

/// Partitions `order` by `sides`, left group below `split`, preserving order.
fn bvh_partition(target: &mut [u32], order: &[u32], sides: &[u8], split: usize, count: usize) {
    let mut l = 0usize;
    let mut r = split;
    for &element in &order[..count] {
        let side = sides[element as usize];
        target[if side != 0 { r } else { l }] = element;
        l += 1;
        l -= side as usize;
        r += side as usize;
    }
}

/// Scratch buffers reused across the BVH split recursion.
struct BvhScratch<'a> {
    areas: &'a mut [f32],
    vertices: &'a mut [u32],
    temp: &'a mut [u32],
    sides: &'a mut [u8],
}

/// Inputs to the BVH split that stay constant through the recursion.
struct BvhConfig<'a> {
    boxes: &'a [Box],
    used: &'a mut [i16],
    indices: &'a [u32],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
}

/// Recursively splits triangles into meshlet-sized leaves with a SAH BVH.
///
/// `orders` holds the same triangles pre-sorted along each axis.
fn bvh_split(
    mut orders: [&mut [u32]; 3],
    boundary: &mut [u8],
    count: usize,
    depth: i32,
    scratch: &mut BvhScratch,
    config: &mut BvhConfig,
) {
    if count <= config.max_triangles
        && bvh_count_vertices(orders[0], count, config.used, config.indices, None)
            <= config.max_vertices
    {
        bvh_pack_leaf(boundary, count);
        return;
    }

    let step = if config.min_triangles == config.max_triangles && count > config.max_triangles {
        config.max_triangles
    } else {
        1
    };
    let min_split =
        if count <= config.max_triangles && config.max_vertices / 3 < config.min_triangles {
            config.max_vertices / 3
        } else {
            config.min_triangles
        };
    let maxfill = if count <= config.max_triangles {
        config.max_vertices
    } else {
        config.max_triangles
    };

    let mut best_axis = -1i32;
    let mut best_split = 0usize;
    let mut best_cost = f32::MAX;

    for (k, axis_order) in orders.iter().enumerate() {
        bvh_compute_area(scratch.areas, config.boxes, axis_order, count);

        let vertices = if count <= config.max_triangles {
            bvh_count_vertices(
                axis_order,
                count,
                config.used,
                config.indices,
                Some(&mut scratch.vertices[..count]),
            );
            Some(&scratch.vertices[..count])
        } else {
            None
        };

        let params = PivotParams {
            count,
            step,
            min: min_split,
            max: config.max_triangles,
            fill: config.fill_weight,
            maxfill,
        };
        let mut axis_cost = f32::MAX;
        let axis_split = bvh_pivot(scratch.areas, vertices, &params, &mut axis_cost);

        if axis_split != 0 && axis_cost < best_cost {
            best_axis = k as i32;
            best_cost = axis_cost;
            best_split = axis_split;
        }
    }

    if best_axis < 0 || depth >= MESHLET_MAX_TREE_DEPTH {
        bvh_pack_tail(
            boundary,
            orders[0],
            count,
            config.used,
            config.indices,
            config.max_vertices,
            config.max_triangles,
        );
        return;
    }

    {
        let chosen = &orders[best_axis as usize];
        for &element in &chosen[..best_split] {
            scratch.sides[element as usize] = 0;
        }
        for &element in &chosen[best_split..count] {
            scratch.sides[element as usize] = 1;
        }
    }

    for (k, axis_order) in orders.iter_mut().enumerate() {
        if k == best_axis as usize {
            continue;
        }
        scratch.temp[..count].copy_from_slice(&axis_order[..count]);
        bvh_partition(
            &mut axis_order[..count],
            &scratch.temp[..count],
            scratch.sides,
            best_split,
            count,
        );
    }

    let [ox, oy, oz] = orders;
    let (ox_l, ox_r) = ox.split_at_mut(best_split);
    let (oy_l, oy_r) = oy.split_at_mut(best_split);
    let (oz_l, oz_r) = oz.split_at_mut(best_split);
    let (bound_l, bound_r) = boundary.split_at_mut(best_split);

    bvh_split(
        [ox_l, oy_l, oz_l],
        bound_l,
        best_split,
        depth + 1,
        scratch,
        config,
    );
    bvh_split(
        [ox_r, oy_r, oz_r],
        bound_r,
        count - best_split,
        depth + 1,
        scratch,
        config,
    );
}

/// Upper bound on the meshlet count for an index buffer and per-meshlet limits.
pub fn build_meshlets_bound(
    index_count: usize,
    max_vertices: usize,
    max_triangles: usize,
) -> usize {
    debug_assert!(index_count.is_multiple_of(3));
    debug_assert!((3..=256).contains(&max_vertices));
    debug_assert!((1..=512).contains(&max_triangles));

    // worst case leaves 2 vertices unpacked per meshlet
    let max_vertices_conservative = max_vertices - 2;
    let limit_vertices = index_count.div_ceil(max_vertices_conservative);
    let limit_triangles = (index_count / 3).div_ceil(max_triangles);
    limit_vertices.max(limit_triangles)
}

/// Builds meshlets by greedy connectivity-and-cone flow with adjustable limits.
///
/// `output` receives the meshlets and their vertex/triangle data (size them with
/// [`build_meshlets_bound`] using `min_triangles`). `vertex_positions` holds
/// positions with a stride of `vertex_positions_stride` bytes. Returns the
/// meshlet count.
pub fn build_meshlets_flex(
    output: &mut MeshletBuffers,
    indices: &[u32],
    positions: &Positions,
    options: &MeshletOptions,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((3..=256).contains(&options.max_vertices));
    debug_assert!(
        options.min_triangles >= 1
            && options.min_triangles <= options.max_triangles
            && options.max_triangles <= 512
    );

    if indices.is_empty() {
        return 0;
    }

    let vertex_count = positions.count;
    let vertex_stride = positions.stride / std::mem::size_of::<f32>();
    let face_count = indices.len() / 3;

    let mut adjacency = TriangleAdjacency::build(indices, vertex_count);

    let mut emitted_flags = vec![0u8; face_count];

    let mut triangles = vec![Cone::default(); face_count];
    let mesh_area = compute_triangle_cones(&mut triangles, indices, positions.data, vertex_stride);

    let triangle_area_avg = if face_count == 0 {
        0.0
    } else {
        mesh_area / face_count as f32 * 0.5
    };
    let meshlet_expected_radius = (triangle_area_avg * options.max_triangles as f32).sqrt() * 0.5;

    let mut kd_indices: Vec<u32> = (0..face_count as u32).collect();
    let mut nodes = vec![KdNode::default(); face_count * 2];
    kdtree_build(0, &mut nodes, &triangles, &mut kd_indices, face_count, 8, 0);

    let mut corner = [f32::MAX; 3];
    for tri in &triangles {
        corner[0] = corner[0].min(tri.px);
        corner[1] = corner[1].min(tri.py);
        corner[2] = corner[2].min(tri.pz);
    }

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices);

    let mut initial_seed = u32::MAX;
    let mut initial_score = f32::MAX;
    for (i, tri) in triangles.iter().enumerate() {
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = (dx * dx + dy * dy + dz * dz).sqrt();
        if initial_seed == u32::MAX || score < initial_score {
            initial_seed = i as u32;
            initial_score = score;
        }
    }

    let mut seeds = [0u32; MESHLET_MAX_SEEDS];
    let mut seed_count = 0usize;

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;
    let mut cone_acc = Cone::default();

    let mut sink = MeshletSink {
        meshlets: output.meshlets,
        vertices: output.vertices,
        triangles: output.triangles,
        max_vertices: options.max_vertices,
        max_triangles: options.max_triangles,
    };

    loop {
        let cone = meshlet_cone(&cone_acc, meshlet.triangle_count);

        let mut best_triangle = if meshlet_offset == 0 && meshlet.triangle_count == 0 {
            initial_seed
        } else {
            let flow = FlowState {
                indices,
                adjacency: &adjacency,
                triangles: &triangles,
                live_triangles: &adjacency.counts,
                used: &used,
            };
            neighbor_triangle(
                &meshlet,
                &cone,
                sink.vertices,
                &flow,
                meshlet_expected_radius,
                options.cone_weight,
            )
        };

        let mut split = false;
        if best_triangle == u32::MAX {
            let position = [cone.px, cone.py, cone.pz];
            let mut index = u32::MAX;
            let mut distance = f32::MAX;
            kdtree_nearest(
                &mut nodes,
                0,
                &triangles,
                &emitted_flags,
                position,
                &mut index,
                &mut distance,
            );
            best_triangle = index;
            split = meshlet.triangle_count as usize >= options.min_triangles
                && options.split_factor > 0.0
                && distance > meshlet_expected_radius * options.split_factor;
        }

        if best_triangle == u32::MAX {
            break;
        }

        let best_extra = (used[indices[best_triangle as usize * 3] as usize] < 0) as usize
            + (used[indices[best_triangle as usize * 3 + 1] as usize] < 0) as usize
            + (used[indices[best_triangle as usize * 3 + 2] as usize] < 0) as usize;

        if split
            || meshlet.vertex_count as usize + best_extra > options.max_vertices
            || meshlet.triangle_count as usize >= options.max_triangles
        {
            seed_count = prune_seed_triangles(&mut seeds, seed_count, &emitted_flags);
            seed_count = if seed_count + MESHLET_ADD_SEEDS <= MESHLET_MAX_SEEDS {
                seed_count
            } else {
                MESHLET_MAX_SEEDS - MESHLET_ADD_SEEDS
            };
            let flow = FlowState {
                indices,
                adjacency: &adjacency,
                triangles: &triangles,
                live_triangles: &adjacency.counts,
                used: &used,
            };
            seed_count += append_seed_triangles(
                &mut seeds[seed_count..],
                &meshlet,
                sink.vertices,
                &flow,
                corner,
            );

            let best_seed = select_seed_triangle(
                &seeds,
                seed_count,
                indices,
                &triangles,
                &adjacency.counts,
                corner,
            );
            if best_seed != u32::MAX {
                best_triangle = best_seed;
            }
        }

        let a = indices[best_triangle as usize * 3];
        let b = indices[best_triangle as usize * 3 + 1];
        let c = indices[best_triangle as usize * 3 + 2];

        if sink.append(&mut meshlet, [a, b, c], &mut used, meshlet_offset, split) {
            meshlet_offset += 1;
            cone_acc = Cone::default();
        }

        // drop the emitted triangle from each vertex's adjacency list, which also
        // decrements the live counts
        for k in 0..3 {
            let index = indices[best_triangle as usize * 3 + k] as usize;
            let begin = adjacency.offsets[index] as usize;
            let size = adjacency.counts[index] as usize;
            for i in 0..size {
                if adjacency.data[begin + i] == best_triangle {
                    adjacency.data[begin + i] = adjacency.data[begin + size - 1];
                    adjacency.counts[index] -= 1;
                    break;
                }
            }
        }

        cone_acc.px += triangles[best_triangle as usize].px;
        cone_acc.py += triangles[best_triangle as usize].py;
        cone_acc.pz += triangles[best_triangle as usize].pz;
        cone_acc.nx += triangles[best_triangle as usize].nx;
        cone_acc.ny += triangles[best_triangle as usize].ny;
        cone_acc.nz += triangles[best_triangle as usize].nz;

        emitted_flags[best_triangle as usize] = 1;
    }

    if meshlet.triangle_count != 0 {
        sink.meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    meshlet_offset
}

/// Builds meshlets by greedy flow with one triangle budget. Convenience for
/// [`build_meshlets_flex`] with `min_triangles == max_triangles` and no splits.
pub fn build_meshlets(
    output: &mut MeshletBuffers,
    indices: &[u32],
    positions: &Positions,
    max_vertices: usize,
    max_triangles: usize,
    cone_weight: f32,
) -> usize {
    let options = MeshletOptions {
        max_vertices,
        min_triangles: max_triangles,
        max_triangles,
        cone_weight,
        split_factor: 0.0,
    };
    build_meshlets_flex(output, indices, positions, &options)
}

/// Builds meshlets by a trivial sequential scan of the index buffer (no
/// positions needed). Returns the meshlet count.
pub fn build_meshlets_scan(
    output: &mut MeshletBuffers,
    indices: &[u32],
    vertex_count: usize,
    max_vertices: usize,
    max_triangles: usize,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices);

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;

    let mut sink = MeshletSink {
        meshlets: output.meshlets,
        vertices: output.vertices,
        triangles: output.triangles,
        max_vertices,
        max_triangles,
    };

    for corners in indices.chunks_exact(3) {
        let abc = [corners[0], corners[1], corners[2]];
        meshlet_offset += sink.append(&mut meshlet, abc, &mut used, meshlet_offset, false) as usize;
    }

    if meshlet.triangle_count != 0 {
        sink.meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    meshlet_offset
}

/// Builds meshlets by sorting triangles and splitting them with a
/// surface-area-heuristic BVH for spatial locality.
///
/// Arguments match [`build_meshlets_flex`] except scoring uses `fill_weight`
/// (the relative cost of leaving meshlets partially filled) instead of a cone
/// weight. Returns the meshlet count.
pub fn build_meshlets_spatial(
    output: &mut MeshletBuffers,
    indices: &[u32],
    positions: &Positions,
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((3..=256).contains(&max_vertices));
    debug_assert!(min_triangles >= 1 && min_triangles <= max_triangles && max_triangles <= 512);

    if indices.is_empty() {
        return 0;
    }

    let vertex_count = positions.count;
    let face_count = indices.len() / 3;
    let vertex_stride = positions.stride / std::mem::size_of::<f32>();

    let mut centroids = vec![0.0f32; face_count * 3];
    // one spare box past the last face; the split code never indexes it
    let mut boxes = vec![
        Box {
            min: [0.0; 3],
            max: [0.0; 3]
        };
        face_count + 1
    ];
    bvh_prepare(
        &mut boxes,
        &mut centroids,
        indices,
        face_count,
        positions.data,
        vertex_stride,
    );

    let mut axes = vec![0u32; face_count * 3];
    let mut temp = vec![0u32; face_count];
    for k in 0..3 {
        let keys_start = k * face_count;
        let mut histogram = [[0u32; 3]; 1024];
        compute_histogram(&mut histogram, &centroids[keys_start..], face_count);

        for (slot, value) in temp.iter_mut().enumerate() {
            *value = slot as u32;
        }

        let order = &mut axes[k * face_count..(k + 1) * face_count];
        let keys = &centroids[keys_start..];
        radix_pass(order, &temp, keys, face_count, &mut histogram, 0);
        radix_pass(&mut temp, order, keys, face_count, &mut histogram, 1);
        radix_pass(order, &temp, keys, face_count, &mut histogram, 2);
    }

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices);

    let mut boundary = vec![0u8; face_count];
    let mut areas = vec![0.0f32; face_count * 2];
    let mut split_vertices = vec![0u32; face_count];
    let mut sides = vec![0u8; face_count];

    {
        let (axis_x, rest) = axes.split_at_mut(face_count);
        let (axis_y, axis_z) = rest.split_at_mut(face_count);
        let mut scratch = BvhScratch {
            areas: &mut areas,
            vertices: &mut split_vertices,
            temp: &mut temp,
            sides: &mut sides,
        };
        let mut config = BvhConfig {
            boxes: &boxes,
            used: &mut used,
            indices,
            max_vertices,
            min_triangles,
            max_triangles,
            fill_weight,
        };
        bvh_split(
            [axis_x, axis_y, axis_z],
            &mut boundary,
            face_count,
            0,
            &mut scratch,
            &mut config,
        );
    }

    let meshlet_count: usize = boundary.iter().map(|&b| b as usize).sum();
    let meshlet_bound = build_meshlets_bound(indices.len(), max_vertices, min_triangles);

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;
    let mut meshlet_pending = meshlet_count;

    let mut sink = MeshletSink {
        meshlets: output.meshlets,
        vertices: output.vertices,
        triangles: output.triangles,
        max_vertices,
        max_triangles,
    };

    for i in 0..face_count {
        let mut split = i > 0 && boundary[i] == 1;
        if split
            && meshlet_count > meshlet_bound
            && meshlet_offset + meshlet_pending >= meshlet_bound
        {
            split = false;
        }

        let index = axes[i] as usize;
        let a = indices[index * 3];
        let b = indices[index * 3 + 1];
        let c = indices[index * 3 + 2];

        meshlet_offset +=
            sink.append(&mut meshlet, [a, b, c], &mut used, meshlet_offset, split) as usize;
        meshlet_pending -= boundary[i] as usize;
    }

    if meshlet.triangle_count != 0 {
        sink.meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    meshlet_offset
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// Meshlet descriptor in the C ABI layout, for field-by-field comparison
    /// with the oracle.
    #[repr(C)]
    #[derive(Clone, Copy, Default, PartialEq, Debug)]
    struct CMeshlet {
        vertex_offset: u32,
        triangle_offset: u32,
        vertex_count: u32,
        triangle_count: u32,
    }

    extern "C" {
        fn meshopt_buildMeshletsBound(
            index_count: usize,
            max_vertices: usize,
            max_triangles: usize,
        ) -> usize;
        fn meshopt_buildMeshletsFlex(
            meshlets: *mut CMeshlet,
            meshlet_vertices: *mut u32,
            meshlet_triangles: *mut u8,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            max_vertices: usize,
            min_triangles: usize,
            max_triangles: usize,
            cone_weight: f32,
            split_factor: f32,
        ) -> usize;
        fn meshopt_buildMeshletsScan(
            meshlets: *mut CMeshlet,
            meshlet_vertices: *mut u32,
            meshlet_triangles: *mut u8,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            max_vertices: usize,
            max_triangles: usize,
        ) -> usize;
        fn meshopt_buildMeshletsSpatial(
            meshlets: *mut CMeshlet,
            meshlet_vertices: *mut u32,
            meshlet_triangles: *mut u8,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            max_vertices: usize,
            min_triangles: usize,
            max_triangles: usize,
            fill_weight: f32,
        ) -> usize;
    }

    /// Builds a random small mesh: indices, positions, vertex count, and byte
    /// stride.
    fn random_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, Vec<f32>, usize, usize) {
        let vertex_count = rng.gen_range(3usize..=200);
        let stride_floats = rng.gen_range(3usize..=6);
        let mut positions = vec![0.0f32; stride_floats * vertex_count];
        for v in &mut positions {
            *v = rng.gen_range(-10.0f32..10.0);
        }
        let triangle_count = rng.gen_range(1usize..=300);
        let indices: Vec<u32> = (0..triangle_count * 3)
            .map(|_| rng.gen_range(0..vertex_count) as u32)
            .collect();
        (indices, positions, vertex_count, stride_floats * 4)
    }

    /// Asserts the two builder outputs match meshlet by meshlet over each
    /// meshlet's used vertex and triangle ranges.
    fn check(got: (&[Meshlet], &[u32], &[u8], usize), want: (&[CMeshlet], &[u32], &[u8], usize)) {
        let (got_m, got_v, got_t, got_n) = got;
        let (want_m, want_v, want_t, want_n) = want;
        assert_eq!(got_n, want_n);
        for k in 0..got_n {
            assert_eq!(got_m[k].vertex_offset, want_m[k].vertex_offset);
            assert_eq!(got_m[k].triangle_offset, want_m[k].triangle_offset);
            assert_eq!(got_m[k].vertex_count, want_m[k].vertex_count);
            assert_eq!(got_m[k].triangle_count, want_m[k].triangle_count);
            let vo = got_m[k].vertex_offset as usize;
            let vc = got_m[k].vertex_count as usize;
            assert_eq!(got_v[vo..vo + vc], want_v[vo..vo + vc]);
            let to = got_m[k].triangle_offset as usize;
            let tc = got_m[k].triangle_count as usize * 3;
            assert_eq!(got_t[to..to + tc], want_t[to..to + tc]);
        }
    }

    /// The flex and scan builders reproduce the oracle across random meshes and
    /// limits.
    #[test]
    fn build_meshlets_flex_and_scan_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(170);
        for _ in 0..2500 {
            let (indices, positions, vertex_count, stride) = random_mesh(&mut rng);
            let max_vertices = rng.gen_range(3usize..=64);
            let max_triangles = rng.gen_range(1usize..=128);
            let min_triangles = rng.gen_range(1..=max_triangles);
            let cone_weight = rng.gen_range(0.0f32..1.0);
            let split_factor = if rng.gen_bool(0.5) {
                0.0
            } else {
                rng.gen_range(0.5f32..3.0)
            };

            assert_eq!(
                build_meshlets_bound(indices.len(), max_vertices, min_triangles),
                unsafe { meshopt_buildMeshletsBound(indices.len(), max_vertices, min_triangles) }
            );

            let bound = build_meshlets_bound(indices.len(), max_vertices, min_triangles);
            let mut gm = vec![Meshlet::default(); bound];
            let mut gv = vec![0u32; bound * max_vertices];
            let mut gt = vec![0u8; bound * max_triangles * 3];
            let options = MeshletOptions {
                max_vertices,
                min_triangles,
                max_triangles,
                cone_weight,
                split_factor,
            };
            let gn = build_meshlets_flex(
                &mut MeshletBuffers {
                    meshlets: &mut gm,
                    vertices: &mut gv,
                    triangles: &mut gt,
                },
                &indices,
                &Positions {
                    data: &positions,
                    count: vertex_count,
                    stride,
                },
                &options,
            );

            let mut wm = vec![CMeshlet::default(); bound];
            let mut wv = vec![0u32; bound * max_vertices];
            let mut wt = vec![0u8; bound * max_triangles * 3];
            let wn = unsafe {
                meshopt_buildMeshletsFlex(
                    wm.as_mut_ptr(),
                    wv.as_mut_ptr(),
                    wt.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                    max_vertices,
                    min_triangles,
                    max_triangles,
                    cone_weight,
                    split_factor,
                )
            };
            check((&gm, &gv, &gt, gn), (&wm, &wv, &wt, wn));

            // scan variant
            let sbound = build_meshlets_bound(indices.len(), max_vertices, max_triangles);
            let mut gm = vec![Meshlet::default(); sbound];
            let mut gv = vec![0u32; sbound * max_vertices];
            let mut gt = vec![0u8; sbound * max_triangles * 3];
            let gn = build_meshlets_scan(
                &mut MeshletBuffers {
                    meshlets: &mut gm,
                    vertices: &mut gv,
                    triangles: &mut gt,
                },
                &indices,
                vertex_count,
                max_vertices,
                max_triangles,
            );
            let mut wm = vec![CMeshlet::default(); sbound];
            let mut wv = vec![0u32; sbound * max_vertices];
            let mut wt = vec![0u8; sbound * max_triangles * 3];
            let wn = unsafe {
                meshopt_buildMeshletsScan(
                    wm.as_mut_ptr(),
                    wv.as_mut_ptr(),
                    wt.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    max_vertices,
                    max_triangles,
                )
            };
            check((&gm, &gv, &gt, gn), (&wm, &wv, &wt, wn));
        }
    }

    /// The spatial builder reproduces the oracle across random meshes and limits.
    #[test]
    fn build_meshlets_spatial_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(171);
        for _ in 0..2500 {
            let (indices, positions, vertex_count, stride) = random_mesh(&mut rng);
            let max_vertices = rng.gen_range(3usize..=64);
            let max_triangles = rng.gen_range(1usize..=128);
            let min_triangles = rng.gen_range(1..=max_triangles);
            let fill_weight = rng.gen_range(0.0f32..1.0);

            let bound = build_meshlets_bound(indices.len(), max_vertices, min_triangles);
            let mut gm = vec![Meshlet::default(); bound];
            let mut gv = vec![0u32; bound * max_vertices];
            let mut gt = vec![0u8; bound * max_triangles * 3];
            let gn = build_meshlets_spatial(
                &mut MeshletBuffers {
                    meshlets: &mut gm,
                    vertices: &mut gv,
                    triangles: &mut gt,
                },
                &indices,
                &Positions {
                    data: &positions,
                    count: vertex_count,
                    stride,
                },
                max_vertices,
                min_triangles,
                max_triangles,
                fill_weight,
            );

            let mut wm = vec![CMeshlet::default(); bound];
            let mut wv = vec![0u32; bound * max_vertices];
            let mut wt = vec![0u8; bound * max_triangles * 3];
            let wn = unsafe {
                meshopt_buildMeshletsSpatial(
                    wm.as_mut_ptr(),
                    wv.as_mut_ptr(),
                    wt.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                    max_vertices,
                    min_triangles,
                    max_triangles,
                    fill_weight,
                )
            };
            check((&gm, &gv, &gt, gn), (&wm, &wv, &wt, wn));
        }
    }
}
