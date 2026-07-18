//! Mesh simplification: reduce triangle count while preserving shape (and
//! optionally vertex attributes) via quadric-error-metric edge collapses, plus
//! coarser grid-based variants for point clouds and sloppy decimation.
//!
//! The edge simplifier welds vertices by position, classifies each as
//! manifold/border/seam/complex/locked, accumulates a quadric per vertex (and
//! per attribute), then repeatedly collapses the lowest-error edges until a
//! target triangle count or error is reached. It is based on Garland and
//! Heckbert, "Surface Simplification Using Quadric Error Metrics" (1997).

use std::mem::size_of;

/// Lock border vertices, preventing the mesh outline from shrinking.
pub const SIMPLIFY_LOCK_BORDER: u32 = 1 << 0;
/// Treat the index buffer as a sparse subset of a larger vertex buffer.
pub const SIMPLIFY_SPARSE: u32 = 1 << 1;
/// Interpret `target_error` as an absolute distance rather than a fraction of
/// the mesh extent.
pub const SIMPLIFY_ERROR_ABSOLUTE: u32 = 1 << 2;
/// Remove small disconnected components below the error threshold.
pub const SIMPLIFY_PRUNE: u32 = 1 << 3;
/// Regularize the triangulation with a moderate vertex weight.
pub const SIMPLIFY_REGULARIZE: u32 = 1 << 4;
/// Allow collapsing seam and locked vertices when topology permits.
pub const SIMPLIFY_PERMISSIVE: u32 = 1 << 5;
/// Regularize the triangulation with a light vertex weight.
pub const SIMPLIFY_REGULARIZE_LIGHT: u32 = 1 << 6;

/// Lock this vertex in place (per-vertex flag in the lock array).
pub const SIMPLIFY_VERTEX_LOCK: u8 = 1 << 0;
/// Protect this vertex from permissive seam/border relaxation.
pub const SIMPLIFY_VERTEX_PROTECT: u8 = 1 << 1;
/// Raise the regularization weight for this vertex.
pub const SIMPLIFY_VERTEX_PRIORITY: u8 = 1 << 2;

/// Solve for optimal vertex positions/attributes and write them back.
const SIMPLIFY_INTERNAL_SOLVE: u32 = 1 << 29;
/// Emit per-triangle kind/loop debug bits instead of plain indices.
const SIMPLIFY_INTERNAL_DEBUG: u32 = 1 << 30;

/// Maximum number of vertex attributes a quadric can carry.
const MAX_ATTRIBUTES: usize = 32;

/// Position data for a vertex buffer: a strided float array.
pub struct VertexData<'a> {
    /// Position floats; vertex `i` starts at `i * stride / 4`.
    pub positions: &'a [f32],
    /// Vertex count.
    pub count: usize,
    /// Byte stride between consecutive vertices.
    pub stride: usize,
}

/// Vertex attributes with per-channel weights.
pub struct Attributes<'a> {
    /// Attribute floats, strided like the positions.
    pub data: &'a [f32],
    /// Byte stride between consecutive vertices.
    pub stride: usize,
    /// One weight per attribute channel; channels with weight 0 are ignored.
    pub weights: &'a [f32],
    /// Number of attribute channels.
    pub count: usize,
}

/// Simplification stopping criteria.
pub struct SimplifyTarget {
    /// Desired index count (a multiple of 3, at most the input count).
    pub target_index_count: usize,
    /// Error budget; meaning depends on [`SIMPLIFY_ERROR_ABSOLUTE`].
    pub target_error: f32,
    /// Bitwise-or of the `SIMPLIFY_*` option flags.
    pub options: u32,
}

/// Vertex classification governing which collapses are allowed.
const KIND_MANIFOLD: u8 = 0; // interior vertex, no attribute seam or boundary
const KIND_BORDER: u8 = 1; // on a boundary, with exactly two open edges
const KIND_SEAM: u8 = 2; // on an attribute seam, with exactly two seam edges
const KIND_COMPLEX: u8 = 3; // movable only if all its wedges move to the target
const KIND_LOCKED: u8 = 4; // cannot move
const KIND_COUNT: usize = 5;

/// Whether kind A may collapse onto kind B (rows are A, columns B).
const CAN_COLLAPSE: [[u8; KIND_COUNT]; KIND_COUNT] = [
    [1, 1, 1, 1, 1],
    [0, 1, 0, 0, 1],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0],
];

/// Whether an edge between kinds A and B has a guaranteed opposite half-edge.
const HAS_OPPOSITE: [[u8; KIND_COUNT]; KIND_COUNT] = [
    [1, 1, 1, 1, 1],
    [1, 0, 1, 0, 0],
    [1, 1, 1, 0, 1],
    [1, 0, 0, 0, 0],
    [1, 0, 1, 0, 0],
];

/// A directed half-edge: the other two corners of a triangle.
#[derive(Clone, Copy, Default)]
struct Edge {
    next: u32,
    prev: u32,
}

/// Per-vertex adjacency listing the half-edges leaving each vertex.
struct EdgeAdjacency {
    offsets: Vec<u32>,
    data: Vec<Edge>,
}

impl EdgeAdjacency {
    /// Allocates the offset table and edge storage.
    fn new(index_count: usize, vertex_count: usize) -> Self {
        EdgeAdjacency {
            offsets: vec![0u32; vertex_count + 1],
            data: vec![Edge::default(); index_count],
        }
    }

    /// Rebuilds the adjacency for the (possibly welded) index buffer; `remap`
    /// welds indices to canonical vertices when present.
    fn update(&mut self, indices: &[u32], vertex_count: usize, remap: Option<&[u32]>) {
        let canonical = |v: u32| -> usize { remap.map_or(v, |r| r[v as usize]) as usize };

        // counts go into offsets[1..], offset by one slot
        for slot in self.offsets[1..=vertex_count].iter_mut() {
            *slot = 0;
        }
        for &index in indices {
            self.offsets[1 + canonical(index)] += 1;
        }

        let mut offset = 0u32;
        for slot in self.offsets[1..=vertex_count].iter_mut() {
            let count = *slot;
            *slot = offset;
            offset += count;
        }

        // cursors live in offsets[1..]; they advance as edges are scattered
        for corners in indices.chunks_exact(3) {
            let a = canonical(corners[0]);
            let b = canonical(corners[1]);
            let c = canonical(corners[2]);

            let oa = self.offsets[1 + a] as usize;
            self.data[oa] = Edge {
                next: b as u32,
                prev: c as u32,
            };
            self.offsets[1 + a] += 1;

            let ob = self.offsets[1 + b] as usize;
            self.data[ob] = Edge {
                next: c as u32,
                prev: a as u32,
            };
            self.offsets[1 + b] += 1;

            let oc = self.offsets[1 + c] as usize;
            self.data[oc] = Edge {
                next: a as u32,
                prev: b as u32,
            };
            self.offsets[1 + c] += 1;
        }

        self.offsets[0] = 0;
    }

    /// Half-edges leaving vertex `v`.
    fn edges(&self, v: u32) -> &[Edge] {
        let begin = self.offsets[v as usize] as usize;
        let end = self.offsets[v as usize + 1] as usize;
        &self.data[begin..end]
    }
}

/// Whether a half-edge a->b exists in the position-only adjacency.
fn has_edge(adjacency: &EdgeAdjacency, a: u32, b: u32) -> bool {
    adjacency.edges(a).iter().any(|e| e.next == b)
}

/// Whether an edge a->b exists across all wedges of `a`, comparing welded ends.
fn has_edge_welded(
    adjacency: &EdgeAdjacency,
    a: u32,
    b: u32,
    remap: &[u32],
    wedge: &[u32],
) -> bool {
    let mut v = a;
    loop {
        for e in adjacency.edges(v) {
            if remap[e.next as usize] == remap[b as usize] {
                return true;
            }
        }
        v = wedge[v as usize];
        if v == a {
            return false;
        }
    }
}

/// A custom open-addressing hash over vertex ids.
trait Hasher2 {
    /// Hash of the entry identified by `key`.
    fn hash(&self, key: u32) -> u32;
    /// Whether the entries `lhs` and `rhs` compare equal.
    fn equal(&self, lhs: u32, rhs: u32) -> bool;
}

/// Rounds `count` up to a power-of-two table size with ~20% headroom.
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1usize;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

/// Finds the slot for `key` (its own slot if absent), by quadratic probing.
fn hash_lookup(table: &[u32], hasher: &impl Hasher2, key: u32, empty: u32) -> usize {
    let hashmod = table.len() - 1;
    let mut bucket = (hasher.hash(key) as usize) & hashmod;
    for probe in 0..=hashmod {
        let item = table[bucket];
        if item == empty || hasher.equal(item, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }
    unreachable!("hash table is full");
}

/// Hashes vertices by quantized position, treating positions as bit patterns.
struct PositionHasher<'a> {
    positions: &'a [f32],
    stride: usize,
    sparse_remap: Option<&'a [u32]>,
}

impl PositionHasher<'_> {
    /// Float offset of `index`'s position, resolving the sparse remap first.
    fn base(&self, index: u32) -> usize {
        let ri = self.sparse_remap.map_or(index, |r| r[index as usize]);
        ri as usize * self.stride
    }
}

impl Hasher2 for PositionHasher<'_> {
    fn hash(&self, index: u32) -> u32 {
        let base = self.base(index);
        let mut x = self.positions[base].to_bits();
        let mut y = self.positions[base + 1].to_bits();
        let mut z = self.positions[base + 2].to_bits();

        // collapse negative zero to zero so equal positions hash equally
        x = if x == 0x8000_0000 { 0 } else { x };
        y = if y == 0x8000_0000 { 0 } else { y };
        z = if z == 0x8000_0000 { 0 } else { z };

        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)
    }

    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let l = self.base(lhs);
        let r = self.base(rhs);
        self.positions[l] == self.positions[r]
            && self.positions[l + 1] == self.positions[r + 1]
            && self.positions[l + 2] == self.positions[r + 2]
    }
}

/// Hashes dense vertex ids while reverse-mapping them to sparse indices.
struct RemapHasher<'a> {
    remap: &'a [u32],
}

impl Hasher2 for RemapHasher<'_> {
    fn hash(&self, id: u32) -> u32 {
        id.wrapping_mul(0x5bd1_e995)
    }
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        self.remap[lhs as usize] == rhs
    }
}

/// Builds a forward remap welding each vertex to a canonical vertex with the
/// same position, and an optional cyclic wedge list of co-located vertices.
fn build_position_remap(
    remap: &mut [u32],
    wedge: Option<&mut [u32]>,
    positions: &[f32],
    stride: usize,
    sparse_remap: Option<&[u32]>,
) {
    let vertex_count = remap.len();
    let hasher = PositionHasher {
        positions,
        stride: stride / size_of::<f32>(),
        sparse_remap,
    };

    let table_size = hash_buckets(vertex_count);
    let mut table = vec![u32::MAX; table_size];

    for (i, remap_slot) in remap.iter_mut().enumerate() {
        let index = i as u32;
        let slot = hash_lookup(&table, &hasher, index, u32::MAX);
        if table[slot] == u32::MAX {
            table[slot] = index;
        }
        *remap_slot = table[slot];
    }

    let Some(wedge) = wedge else {
        return;
    };

    for (i, w) in wedge.iter_mut().enumerate() {
        *w = i as u32;
    }
    for (i, &ri) in remap.iter().enumerate() {
        if ri != i as u32 {
            let r = ri as usize;
            wedge[i] = wedge[r];
            wedge[r] = i as u32;
        }
    }
}

/// Computes a dense remap of the referenced vertices and rewrites `indices` to
/// the dense space, returning the dense->original map and the dense count.
fn build_sparse_remap(indices: &mut [u32], vertex_count: usize) -> (Vec<u32>, usize) {
    let mut filter = vec![0u8; vertex_count.div_ceil(8)];

    let mut unique = 0usize;
    for &index in indices.iter() {
        let bit = 1u8 << (index % 8);
        unique += ((filter[index as usize / 8] & bit) == 0) as usize;
        filter[index as usize / 8] |= bit;
    }

    let mut remap = vec![0u32; unique];
    let mut offset = 0usize;

    let revremap_size = hash_buckets(unique);
    let mut revremap = vec![u32::MAX; revremap_size];

    for index_slot in indices.iter_mut() {
        let index = *index_slot;
        let hasher = RemapHasher { remap: &remap };
        let bucket = hash_lookup(&revremap, &hasher, index, u32::MAX);
        if revremap[bucket] == u32::MAX {
            remap[offset] = index;
            revremap[bucket] = offset as u32;
            offset += 1;
        }
        *index_slot = revremap[bucket];
    }

    (remap, unique)
}

/// Output arrays of [`classify_vertices`].
struct Classification<'a> {
    kind: &'a mut [u8],
    loops: &'a mut [u32],
    loopback: &'a mut [u32],
}

/// Read-only inputs to vertex classification besides the topology.
struct ClassifyInputs<'a> {
    adjacency: &'a EdgeAdjacency,
    remap: &'a [u32],
    wedge: &'a [u32],
    vertex_lock: Option<&'a [u8]>,
    sparse_remap: Option<&'a [u32]>,
    options: u32,
}

/// Assigns each vertex a [`KIND_*`] class from its open-edge and seam structure.
fn classify_vertices(class: &mut Classification, inputs: &ClassifyInputs) {
    let vertex_count = class.kind.len();
    let adjacency = inputs.adjacency;
    let remap = inputs.remap;
    let wedge = inputs.wedge;

    class.loops.fill(u32::MAX);
    class.loopback.fill(u32::MAX);

    // openinc/openout: incoming/outgoing open half-edge per vertex, or the
    // vertex itself once it has more than one (which locks it)
    let openinc = &mut class.loopback;
    let openout = &mut class.loops;

    for vertex in 0..vertex_count as u32 {
        for j in adjacency.offsets[vertex as usize]..adjacency.offsets[vertex as usize + 1] {
            let target = adjacency.data[j as usize].next;

            if target == vertex {
                openinc[vertex as usize] = vertex;
                openout[vertex as usize] = vertex;
            } else if !has_edge(adjacency, target, vertex) {
                openinc[target as usize] = if openinc[target as usize] == u32::MAX {
                    vertex
                } else {
                    target
                };
                openout[vertex as usize] = if openout[vertex as usize] == u32::MAX {
                    target
                } else {
                    vertex
                };
            }
        }
    }

    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            if wedge[i] == i as u32 {
                let openi = openinc[i];
                let openo = openout[i];

                if openi == u32::MAX && openo == u32::MAX {
                    class.kind[i] = KIND_MANIFOLD;
                } else if openi != u32::MAX
                    && openo != u32::MAX
                    && remap[openi as usize] == remap[openo as usize]
                    && openi != i as u32
                {
                    class.kind[i] = KIND_SEAM;
                } else if openi != i as u32 && openo != i as u32 {
                    class.kind[i] = KIND_BORDER;
                } else {
                    class.kind[i] = KIND_LOCKED;
                }
            } else if wedge[wedge[i] as usize] == i as u32 {
                let w = wedge[i] as usize;
                let openiv = openinc[i];
                let openov = openout[i];
                let openiw = openinc[w];
                let openow = openout[w];

                if openiv != u32::MAX
                    && openiv != i as u32
                    && openov != u32::MAX
                    && openov != i as u32
                    && openiw != u32::MAX
                    && openiw != w as u32
                    && openow != u32::MAX
                    && openow != w as u32
                {
                    if remap[openiv as usize] == remap[openow as usize]
                        && remap[openov as usize] == remap[openiw as usize]
                        && remap[openiv as usize] != remap[openov as usize]
                    {
                        class.kind[i] = KIND_SEAM;
                    } else {
                        class.kind[i] = KIND_LOCKED;
                    }
                } else {
                    class.kind[i] = KIND_LOCKED;
                }
            } else {
                class.kind[i] = KIND_LOCKED;
            }
        } else {
            class.kind[i] = class.kind[remap[i] as usize];
        }
    }

    if inputs.options & SIMPLIFY_PERMISSIVE != 0 {
        for (i, &ri) in remap.iter().enumerate() {
            if class.kind[i] != KIND_SEAM && class.kind[i] != KIND_LOCKED {
                continue;
            }
            if ri != i as u32 {
                class.kind[i] = class.kind[ri as usize];
                continue;
            }

            let mut protect = false;

            let mut v = i as u32;
            loop {
                let rv = inputs.sparse_remap.map_or(v, |r| r[v as usize]);
                protect |= inputs
                    .vertex_lock
                    .is_some_and(|lock| lock[rv as usize] & SIMPLIFY_VERTEX_PROTECT != 0);
                v = wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }

            loop {
                for e in adjacency.edges(v) {
                    protect |= !has_edge_welded(adjacency, e.next, v, remap, wedge);
                }
                v = wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }

            class.kind[i] = if protect { class.kind[i] } else { KIND_COMPLEX };
        }
    }

    if let Some(lock) = inputs.vertex_lock {
        for i in 0..vertex_count {
            let ri = inputs.sparse_remap.map_or(i as u32, |r| r[i]);
            if lock[ri as usize] & SIMPLIFY_VERTEX_LOCK != 0 {
                class.kind[remap[i] as usize] = KIND_LOCKED;
            }
        }
        for (i, &ri) in remap.iter().enumerate() {
            if class.kind[ri as usize] == KIND_LOCKED {
                class.kind[i] = KIND_LOCKED;
            }
        }
    }

    if inputs.options & SIMPLIFY_LOCK_BORDER != 0 {
        for k in class.kind.iter_mut() {
            if *k == KIND_BORDER {
                *k = KIND_LOCKED;
            }
        }
    }
}

/// A 3D point or vector.
#[derive(Clone, Copy, Default)]
struct Vector3 {
    x: f32,
    y: f32,
    z: f32,
}

/// Copies and unit-normalizes positions into [0,1], returning the mesh extent.
fn rescale_positions(
    result: Option<&mut [Vector3]>,
    positions: &[f32],
    vertex_count: usize,
    stride: usize,
    sparse_remap: Option<&[u32]>,
    out_offset: Option<&mut [f32; 3]>,
) -> f32 {
    let stride_float = stride / size_of::<f32>();
    let mut minv = [f32::MAX; 3];
    let mut maxv = [-f32::MAX; 3];

    let read = |i: usize| -> [f32; 3] {
        let ri = sparse_remap.map_or(i as u32, |r| r[i]);
        let base = ri as usize * stride_float;
        [positions[base], positions[base + 1], positions[base + 2]]
    };

    // first pass: gather bounds (and copy raw positions if requested)
    if let Some(result) = result {
        for (i, slot) in result.iter_mut().enumerate().take(vertex_count) {
            let v = read(i);
            slot.x = v[0];
            slot.y = v[1];
            slot.z = v[2];
            for j in 0..3 {
                minv[j] = if minv[j] > v[j] { v[j] } else { minv[j] };
                maxv[j] = if maxv[j] < v[j] { v[j] } else { maxv[j] };
            }
        }

        let extent = mesh_extent(&minv, &maxv);
        let scale = if extent == 0.0 { 0.0 } else { 1.0 / extent };
        for slot in result.iter_mut().take(vertex_count) {
            slot.x = (slot.x - minv[0]) * scale;
            slot.y = (slot.y - minv[1]) * scale;
            slot.z = (slot.z - minv[2]) * scale;
        }
        if let Some(out_offset) = out_offset {
            *out_offset = [minv[0], minv[1], minv[2]];
        }
        return extent;
    }

    for i in 0..vertex_count {
        let v = read(i);
        for j in 0..3 {
            minv[j] = if minv[j] > v[j] { v[j] } else { minv[j] };
            maxv[j] = if maxv[j] < v[j] { v[j] } else { maxv[j] };
        }
    }

    let extent = mesh_extent(&minv, &maxv);
    if let Some(out_offset) = out_offset {
        *out_offset = [minv[0], minv[1], minv[2]];
    }
    extent
}

/// The largest axis extent, clamped at zero.
fn mesh_extent(minv: &[f32; 3], maxv: &[f32; 3]) -> f32 {
    let mut extent = 0.0f32;
    extent = if (maxv[0] - minv[0]) < extent {
        extent
    } else {
        maxv[0] - minv[0]
    };
    extent = if (maxv[1] - minv[1]) < extent {
        extent
    } else {
        maxv[1] - minv[1]
    };
    extent = if (maxv[2] - minv[2]) < extent {
        extent
    } else {
        maxv[2] - minv[2]
    };
    extent
}

/// The used attribute channels: per-channel weights and the channel index map.
struct AttributeLayout<'a> {
    weights: &'a [f32],
    count: usize,
    remap: &'a [u32],
}

/// Copies and weights the used attribute channels into a packed buffer.
fn rescale_attributes(
    result: &mut [f32],
    data: &[f32],
    vertex_count: usize,
    stride: usize,
    layout: &AttributeLayout,
    sparse_remap: Option<&[u32]>,
) {
    let stride_float = stride / size_of::<f32>();
    for i in 0..vertex_count {
        let ri = sparse_remap.map_or(i as u32, |r| r[i]);
        for k in 0..layout.count {
            let rk = layout.remap[k] as usize;
            let a = data[ri as usize * stride_float + rk];
            result[i * layout.count + k] = a * layout.weights[rk];
        }
    }
}

/// A quadric error matrix in homogeneous form plus its accumulated weight.
#[derive(Clone, Copy, Default)]
struct Quadric {
    a00: f32,
    a11: f32,
    a22: f32,
    a10: f32,
    a20: f32,
    a21: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    c: f32,
    w: f32,
}

/// A per-attribute gradient plane.
#[derive(Clone, Copy, Default)]
struct QuadricGrad {
    gx: f32,
    gy: f32,
    gz: f32,
    gw: f32,
}

/// Weighted-average accumulator for a grid cell (position and color).
#[derive(Clone, Copy, Default)]
struct Reservoir {
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    g: f32,
    b: f32,
    w: f32,
}

/// A candidate edge collapse; `payload` holds the bidirectional flag while
/// picking and the packed error afterward.
#[derive(Clone, Copy, Default)]
struct Collapse {
    v0: u32,
    v1: u32,
    payload: u32,
}

impl Collapse {
    /// Whether the collapse may run in either direction, the meaning of
    /// `payload` before ranking.
    fn bidi(&self) -> bool {
        self.payload != 0
    }
    /// The collapse error, reading `payload` as the packed float it holds after
    /// ranking.
    fn error(&self) -> f32 {
        f32::from_bits(self.payload)
    }
    /// Packs `error` into `payload`, replacing the bidirectional flag.
    fn set_error(&mut self, error: f32) {
        self.payload = error.to_bits();
    }
}

/// Normalizes `v` in place, returning its original length.
fn normalize(v: &mut Vector3) -> f32 {
    let length = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if length > 0.0 {
        v.x /= length;
        v.y /= length;
        v.z /= length;
    }
    length
}

/// Adds quadric `r` into `q`.
fn quadric_add(q: &mut Quadric, r: &Quadric) {
    q.a00 += r.a00;
    q.a11 += r.a11;
    q.a22 += r.a22;
    q.a10 += r.a10;
    q.a20 += r.a20;
    q.a21 += r.a21;
    q.b0 += r.b0;
    q.b1 += r.b1;
    q.b2 += r.b2;
    q.c += r.c;
    q.w += r.w;
}

/// Adds gradient `r` into `g`.
fn quadric_grad_add(g: &mut QuadricGrad, r: &QuadricGrad) {
    g.gx += r.gx;
    g.gy += r.gy;
    g.gz += r.gz;
    g.gw += r.gw;
}

/// Adds a gradient row into another, per attribute.
fn quadric_grad_add_row(g: &mut [QuadricGrad], r: &[QuadricGrad], attribute_count: usize) {
    for k in 0..attribute_count {
        g[k].gx += r[k].gx;
        g[k].gy += r[k].gy;
        g[k].gz += r[k].gz;
        g[k].gw += r[k].gw;
    }
}

/// Evaluates the quadric form at point `v`.
fn quadric_eval(q: &Quadric, v: &Vector3) -> f32 {
    let mut rx = q.b0;
    let mut ry = q.b1;
    let mut rz = q.b2;

    rx += q.a10 * v.y;
    ry += q.a21 * v.z;
    rz += q.a20 * v.x;

    rx *= 2.0;
    ry *= 2.0;
    rz *= 2.0;

    rx += q.a00 * v.x;
    ry += q.a11 * v.y;
    rz += q.a22 * v.z;

    let mut r = q.c;
    r += rx * v.x;
    r += ry * v.y;
    r += rz * v.z;
    r
}

/// Normalized positional error of the quadric at `v`.
fn quadric_error(q: &Quadric, v: &Vector3) -> f32 {
    let r = quadric_eval(q, v);
    let s = if q.w == 0.0 { 0.0 } else { 1.0 / q.w };
    r.abs() * s
}

/// Combined positional and attribute error at `v` with attribute values `va`.
fn quadric_error_attr(
    q: &Quadric,
    g: &[QuadricGrad],
    attribute_count: usize,
    v: &Vector3,
    va: &[f32],
) -> f32 {
    let mut r = quadric_eval(q, v);
    for k in 0..attribute_count {
        let a = va[k];
        let grad = v.x * g[k].gx + v.y * g[k].gy + v.z * g[k].gz + g[k].gw;
        r += a * (a * q.w - 2.0 * grad);
    }
    r.abs()
}

/// Builds a quadric from a weighted plane (a, b, c, d) with normal (a, b, c).
fn quadric_from_plane(q: &mut Quadric, a: f32, b: f32, c: f32, d: f32, w: f32) {
    let aw = a * w;
    let bw = b * w;
    let cw = c * w;
    let dw = d * w;

    q.a00 = a * aw;
    q.a11 = b * bw;
    q.a22 = c * cw;
    q.a10 = a * bw;
    q.a20 = a * cw;
    q.a21 = b * cw;
    q.b0 = a * dw;
    q.b1 = b * dw;
    q.b2 = c * dw;
    q.c = d * dw;
    q.w = w;
}

/// Builds a quadric pulling toward point (x, y, z) with weight `w`.
fn quadric_from_point(q: &mut Quadric, x: f32, y: f32, z: f32, w: f32) {
    q.a00 = w;
    q.a11 = w;
    q.a22 = w;
    q.a10 = 0.0;
    q.a20 = 0.0;
    q.a21 = 0.0;
    q.b0 = -x * w;
    q.b1 = -y * w;
    q.b2 = -z * w;
    q.c = (x * x + y * y + z * z) * w;
    q.w = w;
}

/// Builds a triangle plane quadric, weighted by sqrt(area) times `weight`.
fn quadric_from_triangle(q: &mut Quadric, p0: &Vector3, p1: &Vector3, p2: &Vector3, weight: f32) {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let mut normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = normalize(&mut normal);
    let distance = normal.x * p0.x + normal.y * p0.y + normal.z * p0.z;
    quadric_from_plane(
        q,
        normal.x,
        normal.y,
        normal.z,
        -distance,
        area.sqrt() * weight,
    );
}

/// Builds a quadric constraining an edge's perpendicular plane.
fn quadric_from_triangle_edge(
    q: &mut Quadric,
    p0: &Vector3,
    p1: &Vector3,
    p2: &Vector3,
    weight: f32,
) {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let lengthsq = p10.x * p10.x + p10.y * p10.y + p10.z * p10.z;
    let length = lengthsq.sqrt();

    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };
    let p20p = p20.x * p10.x + p20.y * p10.y + p20.z * p10.z;

    let mut perp = Vector3 {
        x: p20.x * lengthsq - p10.x * p20p,
        y: p20.y * lengthsq - p10.y * p20p,
        z: p20.z * lengthsq - p10.z * p20p,
    };
    normalize(&mut perp);
    let distance = perp.x * p0.x + perp.y * p0.y + perp.z * p0.z;
    quadric_from_plane(q, perp.x, perp.y, perp.z, -distance, length * weight);
}

/// Builds an attribute quadric and gradients encoding `(eval(pos) - attr)^2`.
fn quadric_from_attributes(
    q: &mut Quadric,
    g: &mut [QuadricGrad],
    p0: &Vector3,
    p1: &Vector3,
    p2: &Vector3,
    va: [&[f32]; 3],
    attribute_count: usize,
) {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).sqrt() * 0.5;
    let w = area;

    let v0 = p10;
    let v1 = p20;
    let d00 = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z;
    let d01 = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z;
    let d11 = v1.x * v1.x + v1.y * v1.y + v1.z * v1.z;
    let denom = d00 * d11 - d01 * d01;
    let denomr = if denom == 0.0 { 0.0 } else { 1.0 / denom };

    let gx1 = (d11 * v0.x - d01 * v1.x) * denomr;
    let gx2 = (d00 * v1.x - d01 * v0.x) * denomr;
    let gy1 = (d11 * v0.y - d01 * v1.y) * denomr;
    let gy2 = (d00 * v1.y - d01 * v0.y) * denomr;
    let gz1 = (d11 * v0.z - d01 * v1.z) * denomr;
    let gz2 = (d00 * v1.z - d01 * v0.z) * denomr;

    *q = Quadric::default();
    q.w = w;

    for (k, gk) in g.iter_mut().enumerate().take(attribute_count) {
        let a0 = va[0][k];
        let a1 = va[1][k];
        let a2 = va[2][k];

        let gx = gx1 * (a1 - a0) + gx2 * (a2 - a0);
        let gy = gy1 * (a1 - a0) + gy2 * (a2 - a0);
        let gz = gz1 * (a1 - a0) + gz2 * (a2 - a0);
        let gw = a0 - p0.x * gx - p0.y * gy - p0.z * gz;

        q.a00 += w * (gx * gx);
        q.a11 += w * (gy * gy);
        q.a22 += w * (gz * gz);
        q.a10 += w * (gy * gx);
        q.a20 += w * (gz * gx);
        q.a21 += w * (gz * gy);
        q.b0 += w * (gx * gw);
        q.b1 += w * (gy * gw);
        q.b2 += w * (gz * gw);
        q.c += w * (gw * gw);

        gk.gx = w * gx;
        gk.gy = w * gy;
        gk.gz = w * gz;
        gk.gw = w * gw;
    }
}

/// Computes the area-weighted volume-preservation gradient of a triangle.
fn quadric_volume_gradient(g: &mut QuadricGrad, p0: &Vector3, p1: &Vector3, p2: &Vector3) {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let mut normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = normalize(&mut normal) * 0.5;

    g.gx = normal.x * area;
    g.gy = normal.y * area;
    g.gz = normal.z * area;
    g.gw = (-p0.x * normal.x - p0.y * normal.y - p0.z * normal.z) * area;
}

/// Solves for the position minimizing the quadric, optionally constrained by a
/// volume gradient; returns whether the matrix was well-conditioned.
fn quadric_solve(p: &mut Vector3, q: &Quadric, gv: &QuadricGrad) -> bool {
    let (a00, a11, a22) = (q.a00, q.a11, q.a22);
    let (a10, a20, a21) = (q.a10, q.a20, q.a21);
    let (x0, x1, x2) = (-q.b0, -q.b1, -q.b2);

    let eps = 1e-6 * q.w;

    let d0 = a00;
    let l10 = a10 / d0;
    let l20 = a20 / d0;

    let d1 = a11 - a10 * l10;
    let dl21 = a21 - a20 * l10;
    let l21 = dl21 / d1;

    let d2 = a22 - a20 * l20 - dl21 * l21;

    let y0 = x0;
    let y1 = x1 - l10 * y0;
    let y2 = x2 - l20 * y0 - l21 * y1;

    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    let (a30, a31, a32) = (gv.gx, gv.gy, gv.gz);
    let x3 = -gv.gw;

    let l30 = a30 / d0;
    let dl31 = a31 - a30 * l10;
    let l31 = dl31 / d1;
    let dl32 = a32 - a30 * l20 - dl31 * l21;
    let l32 = dl32 / d2;
    let d3 = 0.0 - a30 * l30 - dl31 * l31 - dl32 * l32;

    let y3 = x3 - l30 * y0 - l31 * y1 - l32 * y2;
    let z3 = if d3.abs() > eps { y3 / d3 } else { 0.0 };

    let lambda = z3;
    let pz = z2 - l32 * lambda;
    let py = z1 - l21 * pz - l31 * lambda;
    let px = z0 - l10 * py - l20 * pz - l30 * lambda;

    p.x = px;
    p.y = py;
    p.z = pz;

    d0.abs() > eps && d1.abs() > eps && d2.abs() > eps
}

/// Folds an attribute quadric and its gradients into a vertex quadric.
fn quadric_reduce_attributes(
    q: &mut Quadric,
    a: &Quadric,
    g: &[QuadricGrad],
    attribute_count: usize,
) {
    q.a00 += a.a00 * q.w;
    q.a11 += a.a11 * q.w;
    q.a22 += a.a22 * q.w;
    q.a10 += a.a10 * q.w;
    q.a20 += a.a20 * q.w;
    q.a21 += a.a21 * q.w;
    q.b0 += a.b0 * q.w;
    q.b1 += a.b1 * q.w;
    q.b2 += a.b2 * q.w;

    let iaw = if a.w == 0.0 { 0.0 } else { q.w / a.w };

    for grad in g.iter().take(attribute_count) {
        q.a00 -= (grad.gx * grad.gx) * iaw;
        q.a11 -= (grad.gy * grad.gy) * iaw;
        q.a22 -= (grad.gz * grad.gz) * iaw;
        q.a10 -= (grad.gx * grad.gy) * iaw;
        q.a20 -= (grad.gx * grad.gz) * iaw;
        q.a21 -= (grad.gy * grad.gz) * iaw;
        q.b0 -= (grad.gx * grad.gw) * iaw;
        q.b1 -= (grad.gy * grad.gw) * iaw;
        q.b2 -= (grad.gz * grad.gw) * iaw;
    }
}

/// Welded topology metadata shared by the collapse passes.
struct Topology<'a> {
    remap: &'a [u32],
    wedge: &'a [u32],
    kind: &'a [u8],
    loops: &'a [u32],
    loopback: &'a [u32],
}

/// Attribute quadrics and gradients (empty when there are no attributes).
struct AttributeQuadrics<'a> {
    quadrics: &'a [Quadric],
    gradients: &'a [QuadricGrad],
    count: usize,
}

/// Accumulates a triangle plane quadric (and volume gradient) into its vertices.
fn fill_face_quadrics(
    vertex_quadrics: &mut [Quadric],
    volume_gradients: Option<&mut [QuadricGrad]>,
    indices: &[u32],
    positions: &[Vector3],
    remap: &[u32],
) {
    let mut volume_gradients = volume_gradients;
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let mut q = Quadric::default();
        quadric_from_triangle(&mut q, &positions[i0], &positions[i1], &positions[i2], 1.0);

        quadric_add(&mut vertex_quadrics[remap[i0] as usize], &q);
        quadric_add(&mut vertex_quadrics[remap[i1] as usize], &q);
        quadric_add(&mut vertex_quadrics[remap[i2] as usize], &q);

        if let Some(gradients) = volume_gradients.as_deref_mut() {
            let mut gv = QuadricGrad::default();
            quadric_volume_gradient(&mut gv, &positions[i0], &positions[i1], &positions[i2]);
            quadric_grad_add(&mut gradients[remap[i0] as usize], &gv);
            quadric_grad_add(&mut gradients[remap[i1] as usize], &gv);
            quadric_grad_add(&mut gradients[remap[i2] as usize], &gv);
        }
    }
}

/// Adds a small regularizing point quadric to each primary vertex.
fn fill_vertex_quadrics(
    vertex_quadrics: &mut [Quadric],
    positions: &[Vector3],
    remap: &[u32],
    vertex_lock: Option<&[u8]>,
    sparse_remap: Option<&[u32]>,
    options: u32,
) {
    let factor = if options & SIMPLIFY_REGULARIZE_LIGHT != 0 {
        1e-2
    } else if options & SIMPLIFY_REGULARIZE != 0 {
        1e-1
    } else {
        1e-7
    };

    for i in 0..positions.len() {
        if remap[i] != i as u32 {
            continue;
        }
        let ri = sparse_remap.map_or(i as u32, |r| r[i]);
        let priority =
            vertex_lock.is_some_and(|lock| lock[ri as usize] & SIMPLIFY_VERTEX_PRIORITY != 0);

        let p = positions[i];
        let w = vertex_quadrics[i].w * (if priority { 1.0 } else { factor });

        let mut q = Quadric::default();
        quadric_from_point(&mut q, p.x, p.y, p.z, w);
        quadric_add(&mut vertex_quadrics[i], &q);
    }
}

/// Adds border/seam edge quadrics that resist edge motion.
fn fill_edge_quadrics(
    vertex_quadrics: &mut [Quadric],
    indices: &[u32],
    positions: &[Vector3],
    topo: &Topology,
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    for tri in indices.chunks_exact(3) {
        for e in 0..3 {
            let i0 = tri[e] as usize;
            let i1 = tri[NEXT[e]] as usize;

            let k0 = topo.kind[i0];
            let k1 = topo.kind[i1];

            if k0 != KIND_BORDER && k0 != KIND_SEAM && k1 != KIND_BORDER && k1 != KIND_SEAM {
                continue;
            }
            if (k0 == KIND_BORDER || k0 == KIND_SEAM) && topo.loops[i0] != i1 as u32 {
                continue;
            }
            if (k1 == KIND_BORDER || k1 == KIND_SEAM) && topo.loopback[i1] != i0 as u32 {
                continue;
            }

            let i2 = tri[NEXT[e + 1]] as usize;

            // a seam edge is visited from both of its opposite half-edges, so
            // 0.5 sums to 1 across the pair; borders have no opposite and are
            // pinned much harder
            const EDGE_WEIGHT_SEAM: f32 = 0.5;
            const EDGE_WEIGHT_BORDER: f32 = 10.0;
            let edge_weight = if k0 == KIND_BORDER || k1 == KIND_BORDER {
                EDGE_WEIGHT_BORDER
            } else {
                EDGE_WEIGHT_SEAM
            };

            let mut q = Quadric::default();
            quadric_from_triangle_edge(
                &mut q,
                &positions[i0],
                &positions[i1],
                &positions[i2],
                edge_weight,
            );

            let mut qt = Quadric::default();
            quadric_from_triangle(
                &mut qt,
                &positions[i0],
                &positions[i1],
                &positions[i2],
                edge_weight,
            );
            // fold the triangle quadric in with zero weight: it adds its error
            // terms but no normalization weight, so the edge and triangle errors
            // stay on one scale and stabilize collapses in either direction
            qt.w = 0.0;
            quadric_add(&mut q, &qt);

            quadric_add(&mut vertex_quadrics[topo.remap[i0] as usize], &q);
            quadric_add(&mut vertex_quadrics[topo.remap[i1] as usize], &q);
        }
    }
}

/// Accumulates per-triangle attribute quadrics into their vertices.
fn fill_attribute_quadrics(
    attribute_quadrics: &mut [Quadric],
    attribute_gradients: &mut [QuadricGrad],
    indices: &[u32],
    positions: &[Vector3],
    attributes: &[f32],
    attribute_count: usize,
) {
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let mut qa = Quadric::default();
        let mut g = [QuadricGrad::default(); MAX_ATTRIBUTES];
        let va = [
            &attributes[i0 * attribute_count..],
            &attributes[i1 * attribute_count..],
            &attributes[i2 * attribute_count..],
        ];
        quadric_from_attributes(
            &mut qa,
            &mut g,
            &positions[i0],
            &positions[i1],
            &positions[i2],
            va,
            attribute_count,
        );

        quadric_add(&mut attribute_quadrics[i0], &qa);
        quadric_add(&mut attribute_quadrics[i1], &qa);
        quadric_add(&mut attribute_quadrics[i2], &qa);

        quadric_grad_add_row(
            &mut attribute_gradients[i0 * attribute_count..],
            &g,
            attribute_count,
        );
        quadric_grad_add_row(
            &mut attribute_gradients[i1 * attribute_count..],
            &g,
            attribute_count,
        );
        quadric_grad_add_row(
            &mut attribute_gradients[i2 * attribute_count..],
            &g,
            attribute_count,
        );
    }
}

/// Whether triangle ABC flips when C is replaced with D.
fn has_triangle_flip(a: &Vector3, b: &Vector3, c: &Vector3, d: &Vector3) -> bool {
    let eb = Vector3 {
        x: b.x - a.x,
        y: b.y - a.y,
        z: b.z - a.z,
    };
    let ec = Vector3 {
        x: c.x - a.x,
        y: c.y - a.y,
        z: c.z - a.z,
    };
    let ed = Vector3 {
        x: d.x - a.x,
        y: d.y - a.y,
        z: d.z - a.z,
    };

    let nbc = Vector3 {
        x: eb.y * ec.z - eb.z * ec.y,
        y: eb.z * ec.x - eb.x * ec.z,
        z: eb.x * ec.y - eb.y * ec.x,
    };
    let nbd = Vector3 {
        x: eb.y * ed.z - eb.z * ed.y,
        y: eb.z * ed.x - eb.x * ed.z,
        z: eb.x * ed.y - eb.y * ed.x,
    };

    let ndp = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
    let abc = nbc.x * nbc.x + nbc.y * nbc.y + nbc.z * nbc.z;
    let abd = nbd.x * nbd.x + nbd.y * nbd.y + nbd.z * nbd.z;

    ndp <= 0.25 * (abc * abd).sqrt()
}

/// Whether collapsing i0 onto i1 (welded ends) flips any adjacent triangle.
fn has_triangle_flips_collapse(
    adjacency: &EdgeAdjacency,
    positions: &[Vector3],
    collapse_remap: &[u32],
    i0: u32,
    i1: u32,
) -> bool {
    let v0 = &positions[i0 as usize];
    let v1 = &positions[i1 as usize];

    for e in adjacency.edges(i0) {
        let a = collapse_remap[e.next as usize];
        let b = collapse_remap[e.prev as usize];

        if a == i1 || b == i1 || a == b {
            continue;
        }
        if has_triangle_flip(&positions[a as usize], &positions[b as usize], v0, v1) {
            return true;
        }
    }
    false
}

/// Whether moving i0 to position `v1` flips any adjacent triangle.
fn has_triangle_flips_move(
    adjacency: &EdgeAdjacency,
    positions: &[Vector3],
    i0: u32,
    v1: &Vector3,
) -> bool {
    let v0 = &positions[i0 as usize];
    for e in adjacency.edges(i0) {
        if has_triangle_flip(
            &positions[e.next as usize],
            &positions[e.prev as usize],
            v0,
            v1,
        ) {
            return true;
        }
    }
    false
}

/// Distance from i0 to its farthest one-ring neighbor.
fn neighborhood_radius(adjacency: &EdgeAdjacency, positions: &[Vector3], i0: u32) -> f32 {
    let v0 = &positions[i0 as usize];
    let mut result = 0.0f32;
    for e in adjacency.edges(i0) {
        let va = &positions[e.next as usize];
        let vb = &positions[e.prev as usize];
        let da = (va.x - v0.x) * (va.x - v0.x)
            + (va.y - v0.y) * (va.y - v0.y)
            + (va.z - v0.z) * (va.z - v0.z);
        let db = (vb.x - v0.x) * (vb.x - v0.x)
            + (vb.y - v0.y) * (vb.y - v0.y)
            + (vb.z - v0.z) * (vb.z - v0.z);
        result = if result < da { da } else { result };
        result = if result < db { db } else { result };
    }
    result.sqrt()
}

/// Resolves a complex collapse to the wedge matching the target via loop data.
fn complex_target(v: u32, target: u32, remap: &[u32], loops: &[u32], loopback: &[u32]) -> u32 {
    let r = remap[target as usize];
    if loops[v as usize] != u32::MAX && remap[loops[v as usize] as usize] == r {
        loops[v as usize]
    } else if loopback[v as usize] != u32::MAX && remap[loopback[v as usize] as usize] == r {
        loopback[v as usize]
    } else {
        target
    }
}

/// Upper bound on the number of collapse candidates per pass.
fn bound_edge_collapses(
    adjacency: &EdgeAdjacency,
    vertex_count: usize,
    index_count: usize,
    kind: &[u8],
) -> usize {
    let mut dual_count = 0usize;
    for (i, &k) in kind.iter().enumerate().take(vertex_count) {
        let e = (adjacency.offsets[i + 1] - adjacency.offsets[i]) as usize;
        dual_count += if k == KIND_MANIFOLD || k == KIND_SEAM {
            e
        } else {
            0
        };
    }
    (index_count - dual_count / 2) + 3
}

/// Collects collapsible edges, tagging each as bidirectional or one-way.
fn pick_edge_collapses(collapses: &mut [Collapse], indices: &[u32], topo: &Topology) -> usize {
    const NEXT: [usize; 3] = [1, 2, 0];
    let mut count = 0usize;

    for tri in indices.chunks_exact(3) {
        if count + 3 > collapses.len() {
            break;
        }

        for e in 0..3 {
            let i0 = tri[e];
            let i1 = tri[NEXT[e]];

            if topo.remap[i0 as usize] == topo.remap[i1 as usize] {
                continue;
            }

            let k0 = topo.kind[i0 as usize];
            let k1 = topo.kind[i1 as usize];

            if CAN_COLLAPSE[k0 as usize][k1 as usize] | CAN_COLLAPSE[k1 as usize][k0 as usize] == 0
            {
                continue;
            }
            if HAS_OPPOSITE[k0 as usize][k1 as usize] != 0
                && topo.remap[i1 as usize] > topo.remap[i0 as usize]
            {
                continue;
            }
            if (k0 == KIND_BORDER || k0 == KIND_SEAM)
                && k1 != KIND_MANIFOLD
                && topo.loops[i0 as usize] != i1
            {
                continue;
            }
            if (k1 == KIND_BORDER || k1 == KIND_SEAM)
                && k0 != KIND_MANIFOLD
                && topo.loopback[i1 as usize] != i0
            {
                continue;
            }

            if CAN_COLLAPSE[k0 as usize][k1 as usize] & CAN_COLLAPSE[k1 as usize][k0 as usize] != 0
            {
                collapses[count] = Collapse {
                    v0: i0,
                    v1: i1,
                    payload: 1,
                };
                count += 1;
            } else {
                let forward = CAN_COLLAPSE[k0 as usize][k1 as usize] != 0;
                let e0 = if forward { i0 } else { i1 };
                let e1 = if forward { i1 } else { i0 };
                collapses[count] = Collapse {
                    v0: e0,
                    v1: e1,
                    payload: 0,
                };
                count += 1;
            }
        }
    }

    count
}

/// Scores each collapse with its quadric error, choosing the cheaper direction.
fn rank_edge_collapses(
    collapses: &mut [Collapse],
    positions: &[Vector3],
    attributes: &[f32],
    vertex_quadrics: &[Quadric],
    attr: &AttributeQuadrics,
    topo: &Topology,
) {
    let attribute_count = attr.count;
    for c in collapses.iter_mut() {
        let i0 = c.v0;
        let i1 = c.v1;
        let bidi = c.bidi();

        let mut ei = quadric_error(
            &vertex_quadrics[topo.remap[i0 as usize] as usize],
            &positions[i1 as usize],
        );
        let mut ej = if bidi {
            quadric_error(
                &vertex_quadrics[topo.remap[i1 as usize] as usize],
                &positions[i0 as usize],
            )
        } else {
            f32::MAX
        };

        if attribute_count != 0 {
            let attr_err = |v: u32, t: u32| -> f32 {
                quadric_error_attr(
                    &attr.quadrics[v as usize],
                    &attr.gradients[v as usize * attribute_count..],
                    attribute_count,
                    &positions[t as usize],
                    &attributes[t as usize * attribute_count..],
                )
            };

            ei += attr_err(i0, i1);
            ej += if bidi { attr_err(i1, i0) } else { 0.0 };

            if topo.kind[i0 as usize] == KIND_SEAM {
                let s0 = topo.wedge[i0 as usize];
                let s1 = if topo.loops[i0 as usize] == i1 {
                    topo.loopback[s0 as usize]
                } else {
                    topo.loops[s0 as usize]
                };
                let s1 = if s1 != u32::MAX {
                    s1
                } else {
                    topo.wedge[i1 as usize]
                };

                ei += attr_err(s0, s1);
                ej += if bidi { attr_err(s1, s0) } else { 0.0 };
            } else {
                if topo.kind[i0 as usize] == KIND_COMPLEX {
                    let mut v = topo.wedge[i0 as usize];
                    while v != i0 {
                        let t = complex_target(v, i1, topo.remap, topo.loops, topo.loopback);
                        ei += attr_err(v, t);
                        v = topo.wedge[v as usize];
                    }
                }
                if topo.kind[i1 as usize] == KIND_COMPLEX && bidi {
                    let mut v = topo.wedge[i1 as usize];
                    while v != i1 {
                        let t = complex_target(v, i0, topo.remap, topo.loops, topo.loopback);
                        ej += attr_err(v, t);
                        v = topo.wedge[v as usize];
                    }
                }
            }
        }

        let rev = bidi && (ej < ei);
        c.v0 = if rev { i1 } else { i0 };
        c.v1 = if rev { i0 } else { i1 };
        c.set_error(if ej < ei { ej } else { ei });
    }
}

/// Counting-sorts collapses by error into ascending `sort_order`.
fn sort_edge_collapses(sort_order: &mut [u32], collapses: &[Collapse]) {
    // the key is the top 12 bits of the error's float bits (8 exponent, 4
    // mantissa); the exact order is not critical, and clamping to SORT_BINS caps
    // the exponent range so the histogram stays small for errors well above 1
    const SORT_BITS: u32 = 12;
    const SORT_BINS: usize = 2048 + 512;

    let mut histogram = [0u32; SORT_BINS];
    let bin = |error_bits: u32| -> usize {
        // shift out the sign bit (error is non-negative) before taking the key
        let key = (error_bits << 1) >> (32 - SORT_BITS);
        (key as usize).min(SORT_BINS - 1)
    };

    for c in collapses.iter() {
        histogram[bin(c.payload)] += 1;
    }

    let mut sum = 0u32;
    for h in histogram.iter_mut() {
        let count = *h;
        *h = sum;
        sum += count;
    }

    for (i, c) in collapses.iter().enumerate() {
        let key = bin(c.payload);
        sort_order[histogram[key] as usize] = i as u32;
        histogram[key] += 1;
    }
}

/// Mutable collapse bookkeeping for one pass.
struct CollapseState<'a> {
    remap: &'a mut [u32],
    locked: &'a mut [u8],
}

/// The ranked collapses and the order they should be applied in.
struct RankedCollapses<'a> {
    collapses: &'a [Collapse],
    order: &'a [u32],
}

/// Per-pass collapse budget.
struct CollapseLimits {
    triangle_goal: usize,
    error_limit: f32,
}

/// Applies collapses in error order, respecting locks, flips, and the budget;
/// returns the number of edges actually collapsed.
fn perform_edge_collapses(
    state: &mut CollapseState,
    ranked: &RankedCollapses,
    topo: &Topology,
    positions: &[Vector3],
    adjacency: &EdgeAdjacency,
    limits: &CollapseLimits,
    result_error: &mut f32,
) -> usize {
    let collapses = ranked.collapses;
    let collapse_count = collapses.len();
    let mut edge_collapses = 0usize;
    let mut triangle_collapses = 0usize;
    let mut edge_collapse_goal = limits.triangle_goal / 2;

    for &order in ranked.order.iter() {
        let c = &collapses[order as usize];

        if c.error() > limits.error_limit {
            break;
        }
        if triangle_collapses >= limits.triangle_goal {
            break;
        }

        let error_goal = if edge_collapse_goal < collapse_count {
            1.5 * collapses[ranked.order[edge_collapse_goal] as usize].error()
        } else {
            f32::MAX
        };

        if c.error() > error_goal
            && c.error() > *result_error
            && triangle_collapses > limits.triangle_goal / 6
        {
            break;
        }

        let i0 = c.v0;
        let i1 = c.v1;
        let r0 = topo.remap[i0 as usize];
        let r1 = topo.remap[i1 as usize];
        let kind = topo.kind[i0 as usize];

        if state.locked[r0 as usize] | state.locked[r1 as usize] != 0 {
            continue;
        }

        if has_triangle_flips_collapse(adjacency, positions, state.remap, r0, r1) {
            edge_collapse_goal += 1;
            continue;
        }

        if kind == KIND_COMPLEX {
            let mut v = i0;
            loop {
                let t = complex_target(v, i1, topo.remap, topo.loops, topo.loopback);
                state.remap[v as usize] = t;
                v = topo.wedge[v as usize];
                if v == i0 {
                    break;
                }
            }
        } else if kind == KIND_SEAM {
            let s0 = topo.wedge[i0 as usize];
            let s1 = if topo.loops[i0 as usize] == i1 {
                topo.loopback[s0 as usize]
            } else {
                topo.loops[s0 as usize]
            };
            let s1 = if s1 != u32::MAX {
                s1
            } else {
                topo.wedge[i1 as usize]
            };

            state.remap[i0 as usize] = i1;
            state.remap[s0 as usize] = s1;
        } else {
            state.remap[i0 as usize] = i1;
        }

        state.locked[r0 as usize] = 1;
        state.locked[r1 as usize] = 1;

        triangle_collapses += if kind == KIND_BORDER { 1 } else { 2 };
        edge_collapses += 1;

        *result_error = if *result_error < c.error() {
            c.error()
        } else {
            *result_error
        };
    }

    edge_collapses
}

/// All quadric buffers that an edge collapse pass mutates.
struct QuadricStore<'a> {
    vertex: &'a mut [Quadric],
    volume_gradients: Option<&'a mut [QuadricGrad]>,
    attribute: &'a mut [Quadric],
    attribute_gradients: &'a mut [QuadricGrad],
    attribute_count: usize,
}

/// Merges quadrics of collapsed vertices into their targets.
fn update_quadrics(
    store: &mut QuadricStore,
    collapse_remap: &[u32],
    positions: &[Vector3],
    remap: &[u32],
    vertex_error: &mut f32,
) {
    let attribute_count = store.attribute_count;
    for (i, &ci) in collapse_remap.iter().enumerate() {
        if ci == i as u32 {
            continue;
        }

        let i0 = i as u32;
        let i1 = ci;
        let r0 = remap[i0 as usize];
        let r1 = remap[i1 as usize];

        if i0 == r0 {
            let q = store.vertex[r0 as usize];
            quadric_add(&mut store.vertex[r1 as usize], &q);

            if let Some(gradients) = store.volume_gradients.as_deref_mut() {
                let g = gradients[r0 as usize];
                quadric_grad_add(&mut gradients[r1 as usize], &g);
            }
        }

        if attribute_count != 0 {
            let qa = store.attribute[i0 as usize];
            quadric_add(&mut store.attribute[i1 as usize], &qa);

            let (src, dst) = grad_rows(
                store.attribute_gradients,
                i0 as usize,
                i1 as usize,
                attribute_count,
            );
            quadric_grad_add_row(dst, src, attribute_count);

            if i0 == r0 {
                let derr = quadric_error(&store.vertex[r0 as usize], &positions[r1 as usize]);
                *vertex_error = if *vertex_error < derr {
                    derr
                } else {
                    *vertex_error
                };
            }
        }
    }
}

/// Borrows two distinct attribute-gradient rows as (source `i0`, dest `i1`).
fn grad_rows(
    gradients: &mut [QuadricGrad],
    i0: usize,
    i1: usize,
    count: usize,
) -> (&[QuadricGrad], &mut [QuadricGrad]) {
    debug_assert_ne!(i0, i1);
    if i0 < i1 {
        let (low, high) = gradients.split_at_mut(i1 * count);
        (&low[i0 * count..i0 * count + count], &mut high[..count])
    } else {
        let (low, high) = gradients.split_at_mut(i0 * count);
        (&high[..count], &mut low[i1 * count..i1 * count + count])
    }
}

/// Remaps the index buffer through the collapse map, dropping degenerate faces.
fn remap_index_buffer(indices: &mut [u32], collapse_remap: &[u32], remap: &[u32]) -> usize {
    let mut write = 0usize;
    let face_count = indices.len() / 3;
    for f in 0..face_count {
        let v0 = collapse_remap[indices[f * 3] as usize];
        let v1 = collapse_remap[indices[f * 3 + 1] as usize];
        let v2 = collapse_remap[indices[f * 3 + 2] as usize];

        let r0 = remap[v0 as usize];
        let r1 = remap[v1 as usize];
        let r2 = remap[v2 as usize];

        if r0 != r1 && r0 != r2 && r1 != r2 {
            indices[write] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
    }
    write
}

/// Updates edge-loop targets after a collapse pass.
fn remap_edge_loops(loops: &mut [u32], collapse_remap: &[u32]) {
    for i in 0..loops.len() {
        if loops[i] != u32::MAX {
            let l = loops[i] as usize;
            let r = collapse_remap[l];
            if i as u32 == r {
                loops[i] = if loops[l] != u32::MAX {
                    collapse_remap[loops[l] as usize]
                } else {
                    u32::MAX
                };
            } else {
                loops[i] = r;
            }
        }
    }
}

/// Path-compressing union-find lookup.
fn follow(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }
    index
}

/// Labels each vertex with a sequential connected-component id; returns count.
fn build_components(components: &mut [u32], indices: &[u32], remap: &[u32]) -> usize {
    let vertex_count = components.len();
    for (i, c) in components.iter_mut().enumerate() {
        *c = i as u32;
    }

    const NEXT: [usize; 4] = [1, 2, 0, 1];
    for tri in indices.chunks_exact(3) {
        for e in 0..3 {
            let r0 = follow(components, remap[tri[e] as usize]);
            let r1 = follow(components, remap[tri[NEXT[e]] as usize]);
            if r0 != r1 {
                let (small, large) = if r0 < r1 { (r0, r1) } else { (r1, r0) };
                components[large as usize] = small;
            }
        }
    }

    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            components[i] = follow(components, i as u32);
        }
    }

    let mut next_component = 0u32;
    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            let root = components[i];
            components[i] = if root == i as u32 {
                let c = next_component;
                next_component += 1;
                c
            } else {
                components[root as usize]
            };
        } else {
            components[i] = components[remap[i] as usize];
        }
    }

    next_component as usize
}

/// Computes a bounding-sphere squared radius per component into `errors[..n]`.
fn measure_components(
    errors: &mut [f32],
    component_count: usize,
    components: &[u32],
    positions: &[Vector3],
) {
    for e in errors[..component_count * 4].iter_mut() {
        *e = 0.0;
    }

    for (i, v) in positions.iter().enumerate() {
        let c = components[i] as usize;
        errors[c * 4] += v.x;
        errors[c * 4 + 1] += v.y;
        errors[c * 4 + 2] += v.z;
        errors[c * 4 + 3] += 1.0;
    }

    for i in 0..component_count {
        let w = errors[i * 4 + 3];
        let iw = if w == 0.0 { 0.0 } else { 1.0 / w };
        errors[i * 4] *= iw;
        errors[i * 4 + 1] *= iw;
        errors[i * 4 + 2] *= iw;
        errors[i * 4 + 3] = 0.0;
    }

    for (i, v) in positions.iter().enumerate() {
        let c = components[i] as usize;
        let dx = v.x - errors[c * 4];
        let dy = v.y - errors[c * 4 + 1];
        let dz = v.z - errors[c * 4 + 2];
        let r = dx * dx + dy * dy + dz * dz;
        errors[c * 4 + 3] = if errors[c * 4 + 3] < r {
            r
        } else {
            errors[c * 4 + 3]
        };
    }

    for i in 0..component_count {
        errors[i] = errors[i * 4 + 3];
    }
}

/// Drops triangles in components whose error is at or below `error_cutoff`,
/// updating `nexterror` to the smallest surviving component error.
fn prune_components(
    indices: &mut [u32],
    index_count: usize,
    components: &[u32],
    component_errors: &[f32],
    error_cutoff: f32,
    nexterror: &mut f32,
) -> usize {
    let mut write = 0usize;
    let mut min_error = f32::MAX;

    for f in 0..index_count / 3 {
        let v0 = indices[f * 3];
        let v1 = indices[f * 3 + 1];
        let v2 = indices[f * 3 + 2];
        let c = components[v0 as usize] as usize;

        if component_errors[c] > error_cutoff {
            min_error = if min_error > component_errors[c] {
                component_errors[c]
            } else {
                min_error
            };
            indices[write] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
    }

    *nexterror = min_error;
    write
}

/// Hashes vertices by their grid-cell id.
struct CellHasher<'a> {
    vertex_ids: &'a [u32],
}

impl Hasher2 for CellHasher<'_> {
    fn hash(&self, i: u32) -> u32 {
        murmur_finalize(self.vertex_ids[i as usize])
    }
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        self.vertex_ids[lhs as usize] == self.vertex_ids[rhs as usize]
    }
}

/// Hashes raw cell ids.
struct IdHasher;

impl Hasher2 for IdHasher {
    fn hash(&self, id: u32) -> u32 {
        murmur_finalize(id)
    }
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        lhs == rhs
    }
}

/// Hashes triangles by their (already cell-remapped) vertex triple.
struct TriangleHasher<'a> {
    indices: &'a [u32],
}

impl Hasher2 for TriangleHasher<'_> {
    fn hash(&self, i: u32) -> u32 {
        let tri = &self.indices[i as usize * 3..];
        tri[0].wrapping_mul(73_856_093)
            ^ tri[1].wrapping_mul(19_349_663)
            ^ tri[2].wrapping_mul(83_492_791)
    }
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let lt = &self.indices[lhs as usize * 3..];
        let rt = &self.indices[rhs as usize * 3..];
        lt[0] == rt[0] && lt[1] == rt[1] && lt[2] == rt[2]
    }
}

/// MurmurHash2 finalizer.
fn murmur_finalize(mut h: u32) -> u32 {
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h
}

/// Quantizes each vertex position to a grid cell id (locked vertices stay apart).
fn compute_vertex_ids(
    vertex_ids: &mut [u32],
    positions: &[Vector3],
    vertex_lock: Option<&[u8]>,
    grid_size: i32,
) {
    let cell_scale = (grid_size - 1) as f32;
    for (i, v) in positions.iter().enumerate() {
        let xi = (v.x * cell_scale + 0.5) as i32;
        let yi = (v.y * cell_scale + 0.5) as i32;
        let zi = (v.z * cell_scale + 0.5) as i32;

        vertex_ids[i] = if vertex_lock.is_some_and(|lock| lock[i] & SIMPLIFY_VERTEX_LOCK != 0) {
            (1 << 30) | i as u32
        } else {
            ((xi as u32) << 20) | ((yi as u32) << 10) | zi as u32
        };
    }
}

/// Counts triangles whose three vertices land in distinct cells.
fn count_triangles(vertex_ids: &[u32], indices: &[u32]) -> usize {
    let mut result = 0usize;
    for tri in indices.chunks_exact(3) {
        let id0 = vertex_ids[tri[0] as usize];
        let id1 = vertex_ids[tri[1] as usize];
        let id2 = vertex_ids[tri[2] as usize];
        result += ((id0 != id1) & (id0 != id2) & (id1 != id2)) as usize;
    }
    result
}

/// Assigns each vertex a dense cell index; returns the number of cells.
fn fill_vertex_cells(table: &mut [u32], vertex_cells: &mut [u32], vertex_ids: &[u32]) -> usize {
    let hasher = CellHasher { vertex_ids };
    table.fill(u32::MAX);
    let mut result = 0usize;
    for i in 0..vertex_cells.len() {
        let slot = hash_lookup(table, &hasher, i as u32, u32::MAX);
        if table[slot] == u32::MAX {
            table[slot] = i as u32;
            vertex_cells[i] = result as u32;
            result += 1;
        } else {
            vertex_cells[i] = vertex_cells[table[slot] as usize];
        }
    }
    result
}

/// Counts distinct cell ids.
fn count_vertex_cells(table: &mut [u32], vertex_ids: &[u32]) -> usize {
    let hasher = IdHasher;
    table.fill(u32::MAX);
    let mut result = 0usize;
    for &id in vertex_ids {
        let slot = hash_lookup(table, &hasher, id, u32::MAX);
        result += (table[slot] == u32::MAX) as usize;
        table[slot] = id;
    }
    result
}

/// Accumulates a triangle quadric per cell, weighting single-cell triangles.
fn fill_cell_quadrics(
    cell_quadrics: &mut [Quadric],
    indices: &[u32],
    positions: &[Vector3],
    vertex_cells: &[u32],
) {
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let c0 = vertex_cells[i0];
        let c1 = vertex_cells[i1];
        let c2 = vertex_cells[i2];
        let single_cell = (c0 == c1) & (c0 == c2);

        let mut q = Quadric::default();
        quadric_from_triangle(
            &mut q,
            &positions[i0],
            &positions[i1],
            &positions[i2],
            if single_cell { 3.0 } else { 1.0 },
        );

        if single_cell {
            quadric_add(&mut cell_quadrics[c0 as usize], &q);
        } else {
            quadric_add(&mut cell_quadrics[c0 as usize], &q);
            quadric_add(&mut cell_quadrics[c1 as usize], &q);
            quadric_add(&mut cell_quadrics[c2 as usize], &q);
        }
    }
}

/// Averages positions (and colors) of all vertices in each cell.
fn fill_cell_reservoirs(
    cell_reservoirs: &mut [Reservoir],
    positions: &[Vector3],
    colors: Option<(&[f32], usize)>,
    vertex_cells: &[u32],
) {
    for (i, v) in positions.iter().enumerate() {
        let r = &mut cell_reservoirs[vertex_cells[i] as usize];
        let color = colors.map_or([0.0, 0.0, 0.0], |(data, stride)| {
            let base = i * stride;
            [data[base], data[base + 1], data[base + 2]]
        });
        r.x += v.x;
        r.y += v.y;
        r.z += v.z;
        r.r += color[0];
        r.g += color[1];
        r.b += color[2];
        r.w += 1.0;
    }

    for r in cell_reservoirs.iter_mut() {
        let iw = if r.w == 0.0 { 0.0 } else { 1.0 / r.w };
        r.x *= iw;
        r.y *= iw;
        r.z *= iw;
        r.r *= iw;
        r.g *= iw;
        r.b *= iw;
    }
}

/// Picks the lowest-quadric-error vertex as each cell's representative.
fn fill_cell_remap_quadric(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_quadrics: &[Quadric],
    positions: &[Vector3],
) {
    cell_remap.fill(u32::MAX);
    for (i, v) in positions.iter().enumerate() {
        let cell = vertex_cells[i] as usize;
        let error = quadric_error(&cell_quadrics[cell], v);
        if cell_remap[cell] == u32::MAX || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

/// Picks each cell's representative by position-plus-color reservoir error.
fn fill_cell_remap_reservoir(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_reservoirs: &[Reservoir],
    positions: &[Vector3],
    colors: Option<(&[f32], usize)>,
    color_weight: f32,
) {
    cell_remap.fill(u32::MAX);
    for (i, v) in positions.iter().enumerate() {
        let cell = vertex_cells[i] as usize;
        let r = &cell_reservoirs[cell];
        let color = colors.map_or([0.0, 0.0, 0.0], |(data, stride)| {
            let base = i * stride;
            [data[base], data[base + 1], data[base + 2]]
        });

        let pos_error =
            (v.x - r.x) * (v.x - r.x) + (v.y - r.y) * (v.y - r.y) + (v.z - r.z) * (v.z - r.z);
        let col_error = (color[0] - r.r) * (color[0] - r.r)
            + (color[1] - r.g) * (color[1] - r.g)
            + (color[2] - r.b) * (color[2] - r.b);
        let error = pos_error + color_weight * col_error;

        if cell_remap[cell] == u32::MAX || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

/// Emits deduplicated, cell-remapped triangles; returns the index count.
fn filter_triangles(
    destination: &mut [u32],
    tritable: &mut [u32],
    indices: &[u32],
    vertex_cells: &[u32],
    cell_remap: &[u32],
) -> usize {
    tritable.fill(u32::MAX);
    let mut result = 0usize;

    for tri in indices.chunks_exact(3) {
        let c0 = vertex_cells[tri[0] as usize];
        let c1 = vertex_cells[tri[1] as usize];
        let c2 = vertex_cells[tri[2] as usize];

        if c0 != c1 && c0 != c2 && c1 != c2 {
            let mut a = cell_remap[c0 as usize];
            let mut b = cell_remap[c1 as usize];
            let mut c = cell_remap[c2 as usize];

            if b < a && b < c {
                let t = a;
                a = b;
                b = c;
                c = t;
            } else if c < a && c < b {
                let t = c;
                c = b;
                b = a;
                a = t;
            }

            destination[result * 3] = a;
            destination[result * 3 + 1] = b;
            destination[result * 3 + 2] = c;

            let hasher = TriangleHasher {
                indices: destination,
            };
            let slot = hash_lookup(tritable, &hasher, result as u32, u32::MAX);
            if tritable[slot] == u32::MAX {
                tritable[slot] = result as u32;
                result += 1;
            }
        }
    }

    result * 3
}

/// Three-point interpolation search step.
fn interpolate(y: f32, x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let num = (y1 - y) * (x1 - x2) * (x1 - x0) * (y2 - y0);
    let den = (y2 - y) * (x1 - x2) * (y0 - y1) + (y0 - y) * (x1 - x0) * (y1 - y2);
    x1 + if den == 0.0 { 0.0 } else { num / den }
}

/// Solves for optimal positions of updatable manifold vertices and applies the
/// move when it stays inside the neighborhood, avoids flips, and keeps error low.
fn solve_positions(
    positions: &mut [Vector3],
    vertex_quadrics: &[Quadric],
    volume_gradients: Option<&[QuadricGrad]>,
    attr: &AttributeQuadrics,
    topo: &Topology,
    adjacency: &EdgeAdjacency,
    vertex_update: &[u8],
) {
    let attribute_count = attr.count;
    for i in 0..positions.len() {
        if vertex_update[i] == 0 {
            continue;
        }
        if topo.kind[i] == KIND_LOCKED || topo.kind[i] == KIND_SEAM || topo.kind[i] == KIND_BORDER {
            continue;
        }
        if topo.remap[i] != i as u32 {
            positions[i] = positions[topo.remap[i] as usize];
            continue;
        }

        let vp = positions[i];

        let mut q = vertex_quadrics[i];
        let mut gv = QuadricGrad::default();

        let mut r = Quadric::default();
        quadric_from_point(&mut r, vp.x, vp.y, vp.z, q.w * 1e-4);
        quadric_add(&mut q, &r);

        if attribute_count != 0 {
            let mut v = i as u32;
            loop {
                quadric_reduce_attributes(
                    &mut q,
                    &attr.quadrics[v as usize],
                    &attr.gradients[v as usize * attribute_count..],
                    attribute_count,
                );
                v = topo.wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }
            if let Some(vg) = volume_gradients {
                gv = vg[i];
            }
        }

        let mut p = Vector3::default();
        if !quadric_solve(&mut p, &q, &gv) {
            continue;
        }

        let nr = neighborhood_radius(adjacency, positions, i as u32);
        let dp =
            (p.x - vp.x) * (p.x - vp.x) + (p.y - vp.y) * (p.y - vp.y) + (p.z - vp.z) * (p.z - vp.z);
        if dp > nr * nr {
            continue;
        }

        if has_triangle_flips_move(adjacency, positions, i as u32, &p) {
            continue;
        }

        if quadric_error(&vertex_quadrics[i], &p)
            > quadric_error(&vertex_quadrics[i], &vp) * 1.5 + 1e-6
        {
            continue;
        }

        positions[i] = p;
    }
}

/// Solves for optimal attribute values per wedge given the solved positions.
fn solve_attributes(
    positions: &[Vector3],
    attributes: &mut [f32],
    attr: &AttributeQuadrics,
    topo: &Topology,
    vertex_update: &[u8],
) {
    let attribute_count = attr.count;
    for i in 0..positions.len() {
        if vertex_update[i] == 0 || topo.remap[i] != i as u32 {
            continue;
        }

        for k in 0..attribute_count {
            let mut shared = u32::MAX;

            if topo.kind[i] == KIND_COMPLEX {
                shared = i as u32;
                let mut v = topo.wedge[i];
                while v != i as u32 {
                    if attributes[v as usize * attribute_count + k]
                        != attributes[i * attribute_count + k]
                    {
                        shared = u32::MAX;
                    } else if shared != u32::MAX
                        && attr.quadrics[v as usize].w > attr.quadrics[shared as usize].w
                    {
                        shared = v;
                    }
                    v = topo.wedge[v as usize];
                }
            }

            let mut v = i as u32;
            loop {
                let source = if shared == u32::MAX { v } else { shared };
                let p = positions[i];
                let a = &attr.quadrics[source as usize];
                let g = &attr.gradients[source as usize * attribute_count + k];
                let iw = if a.w == 0.0 { 0.0 } else { 1.0 / a.w };
                let av = (g.gx * p.x + g.gy * p.y + g.gz * p.z + g.gw) * iw;
                attributes[v as usize * attribute_count + k] = av;
                v = topo.wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }
        }
    }
}

/// Destination buffers that the solve path writes optimized values back into.
struct WriteBack<'a> {
    positions: &'a mut [f32],
    positions_stride: usize,
    attributes: &'a mut [f32],
    attributes_stride: usize,
    weights: &'a [f32],
}

/// Read-only context for [`finalize_vertices`].
struct FinalizeMeta<'a> {
    attribute_count: usize,
    attribute_remap: &'a [u32],
    sparse_remap: Option<&'a [u32]>,
    scale: f32,
    offset: [f32; 3],
    kind: &'a [u8],
    update: &'a [u8],
    lock: Option<&'a [u8]>,
}

/// Writes solved positions/attributes back into the caller's buffers, undoing
/// the internal rescaling and skipping externally locked vertices.
fn finalize_vertices(
    out: &mut WriteBack,
    solved_positions: &[Vector3],
    solved_attributes: &[f32],
    meta: &FinalizeMeta,
) {
    let pos_stride_float = out.positions_stride / size_of::<f32>();
    let attr_stride_float = out.attributes_stride / size_of::<f32>();
    let attribute_count = meta.attribute_count;

    for i in 0..solved_positions.len() {
        if meta.update[i] == 0 {
            continue;
        }
        let ri = meta.sparse_remap.map_or(i as u32, |r| r[i]);
        if meta
            .lock
            .is_some_and(|lock| lock[ri as usize] & SIMPLIFY_VERTEX_LOCK != 0)
        {
            continue;
        }

        if meta.kind[i] != KIND_LOCKED {
            let p = solved_positions[i];
            let base = ri as usize * pos_stride_float;
            out.positions[base] = p.x * meta.scale + meta.offset[0];
            out.positions[base + 1] = p.y * meta.scale + meta.offset[1];
            out.positions[base + 2] = p.z * meta.scale + meta.offset[2];
        }

        if attribute_count != 0 {
            let base = ri as usize * attr_stride_float;
            for k in 0..attribute_count {
                let rk = meta.attribute_remap[k] as usize;
                out.attributes[base + rk] =
                    solved_attributes[i * attribute_count + k] / out.weights[rk];
            }
        }
    }
}

/// Simplifies a mesh with optional attributes; returns (index count, error).
/// When `writeback` is present and the solve option is set, optimized vertex
/// positions and attributes are written back into those buffers.
fn simplify_edge(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &VertexData,
    attributes: Option<&Attributes>,
    vertex_lock: Option<&[u8]>,
    target: &SimplifyTarget,
    writeback: Option<&mut WriteBack>,
) -> (usize, f32) {
    let index_count = indices.len();
    let options = target.options;
    let mut vertex_count = vertices.count;

    let result = &mut destination[..index_count];
    result.copy_from_slice(indices);

    let sparse_remap = if options & SIMPLIFY_SPARSE != 0 {
        let (remap, dense) = build_sparse_remap(result, vertex_count);
        vertex_count = dense;
        Some(remap)
    } else {
        None
    };
    let sparse_remap = sparse_remap.as_deref();

    let mut adjacency = EdgeAdjacency::new(index_count, vertex_count);
    adjacency.update(result, vertex_count, None);

    let mut remap = vec![0u32; vertex_count];
    let mut wedge = vec![0u32; vertex_count];
    build_position_remap(
        &mut remap,
        Some(&mut wedge),
        vertices.positions,
        vertices.stride,
        sparse_remap,
    );

    let mut kind = vec![0u8; vertex_count];
    let mut loops = vec![0u32; vertex_count];
    let mut loopback = vec![0u32; vertex_count];
    {
        let mut class = Classification {
            kind: &mut kind,
            loops: &mut loops,
            loopback: &mut loopback,
        };
        let inputs = ClassifyInputs {
            adjacency: &adjacency,
            remap: &remap,
            wedge: &wedge,
            vertex_lock,
            sparse_remap,
            options,
        };
        classify_vertices(&mut class, &inputs);
    }

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    let mut vertex_offset = [0.0f32; 3];
    let vertex_scale = rescale_positions(
        Some(&mut vertex_positions),
        vertices.positions,
        vertex_count,
        vertices.stride,
        sparse_remap,
        Some(&mut vertex_offset),
    );

    let mut attribute_remap = [0u32; MAX_ATTRIBUTES];
    let mut attribute_count = 0usize;
    let mut vertex_attributes: Vec<f32> = Vec::new();
    if let Some(attributes) = attributes {
        for i in 0..attributes.count {
            if attributes.weights[i] > 0.0 {
                attribute_remap[attribute_count] = i as u32;
                attribute_count += 1;
            }
        }
        vertex_attributes = vec![0.0f32; vertex_count * attribute_count];
        let layout = AttributeLayout {
            weights: attributes.weights,
            count: attribute_count,
            remap: &attribute_remap[..attribute_count],
        };
        rescale_attributes(
            &mut vertex_attributes,
            attributes.data,
            vertex_count,
            attributes.stride,
            &layout,
            sparse_remap,
        );
    }

    let mut vertex_quadrics = vec![Quadric::default(); vertex_count];
    let mut attribute_quadrics = vec![
        Quadric::default();
        if attribute_count != 0 {
            vertex_count
        } else {
            0
        }
    ];
    let mut attribute_gradients = vec![
        QuadricGrad::default();
        if attribute_count != 0 {
            vertex_count * attribute_count
        } else {
            0
        }
    ];
    let mut volume_gradients = if attribute_count != 0 && options & SIMPLIFY_INTERNAL_SOLVE != 0 {
        vec![QuadricGrad::default(); vertex_count]
    } else {
        Vec::new()
    };
    let use_volume = !volume_gradients.is_empty();

    fill_face_quadrics(
        &mut vertex_quadrics,
        if use_volume {
            Some(&mut volume_gradients)
        } else {
            None
        },
        result,
        &vertex_positions,
        &remap,
    );
    fill_vertex_quadrics(
        &mut vertex_quadrics,
        &vertex_positions,
        &remap,
        vertex_lock,
        sparse_remap,
        options,
    );
    {
        let topo = Topology {
            remap: &remap,
            wedge: &wedge,
            kind: &kind,
            loops: &loops,
            loopback: &loopback,
        };
        fill_edge_quadrics(&mut vertex_quadrics, result, &vertex_positions, &topo);
    }
    if attribute_count != 0 {
        fill_attribute_quadrics(
            &mut attribute_quadrics,
            &mut attribute_gradients,
            result,
            &vertex_positions,
            &vertex_attributes,
            attribute_count,
        );
    }

    let mut components: Vec<u32> = Vec::new();
    let mut component_errors: Vec<f32> = Vec::new();
    let mut component_count = 0usize;
    let mut component_nexterror = 0.0f32;
    if options & SIMPLIFY_PRUNE != 0 {
        components = vec![0u32; vertex_count];
        component_count = build_components(&mut components, result, &remap);
        component_errors = vec![0.0f32; component_count * 4];
        measure_components(
            &mut component_errors,
            component_count,
            &components,
            &vertex_positions,
        );
        component_nexterror = f32::MAX;
        for &e in &component_errors[..component_count] {
            component_nexterror = if component_nexterror > e {
                e
            } else {
                component_nexterror
            };
        }
    }

    let collapse_capacity = bound_edge_collapses(&adjacency, vertex_count, index_count, &kind);
    let mut edge_collapses = vec![Collapse::default(); collapse_capacity];
    let mut collapse_order = vec![0u32; collapse_capacity];
    let mut collapse_remap = vec![0u32; vertex_count];
    let mut collapse_locked = vec![0u8; vertex_count];

    let mut result_count = index_count;
    let mut result_error = 0.0f32;
    let mut vertex_error = 0.0f32;

    let error_scale = if options & SIMPLIFY_ERROR_ABSOLUTE != 0 {
        vertex_scale
    } else {
        1.0
    };
    let error_limit = (target.target_error * target.target_error) / (error_scale * error_scale);

    while result_count > target.target_index_count {
        adjacency.update(&result[..result_count], vertex_count, Some(&remap));

        let topo = Topology {
            remap: &remap,
            wedge: &wedge,
            kind: &kind,
            loops: &loops,
            loopback: &loopback,
        };
        let edge_collapse_count =
            pick_edge_collapses(&mut edge_collapses, &result[..result_count], &topo);
        if edge_collapse_count == 0 {
            break;
        }

        {
            let attr = AttributeQuadrics {
                quadrics: &attribute_quadrics,
                gradients: &attribute_gradients,
                count: attribute_count,
            };
            rank_edge_collapses(
                &mut edge_collapses[..edge_collapse_count],
                &vertex_positions,
                &vertex_attributes,
                &vertex_quadrics,
                &attr,
                &topo,
            );
        }

        sort_edge_collapses(
            &mut collapse_order[..edge_collapse_count],
            &edge_collapses[..edge_collapse_count],
        );

        let triangle_collapse_goal = (result_count - target.target_index_count) / 3;

        for (i, slot) in collapse_remap.iter_mut().enumerate() {
            *slot = i as u32;
        }
        collapse_locked.fill(0);

        let collapses = {
            let mut state = CollapseState {
                remap: &mut collapse_remap,
                locked: &mut collapse_locked,
            };
            let ranked = RankedCollapses {
                collapses: &edge_collapses[..edge_collapse_count],
                order: &collapse_order[..edge_collapse_count],
            };
            let limits = CollapseLimits {
                triangle_goal: triangle_collapse_goal,
                error_limit,
            };
            perform_edge_collapses(
                &mut state,
                &ranked,
                &topo,
                &vertex_positions,
                &adjacency,
                &limits,
                &mut result_error,
            )
        };

        if collapses == 0 {
            break;
        }

        {
            let mut store = QuadricStore {
                vertex: &mut vertex_quadrics,
                volume_gradients: if use_volume {
                    Some(&mut volume_gradients)
                } else {
                    None
                },
                attribute: &mut attribute_quadrics,
                attribute_gradients: &mut attribute_gradients,
                attribute_count,
            };
            update_quadrics(
                &mut store,
                &collapse_remap,
                &vertex_positions,
                &remap,
                &mut vertex_error,
            );
        }

        vertex_error = if attribute_count == 0 {
            result_error
        } else {
            vertex_error
        };

        remap_edge_loops(&mut loops, &collapse_remap);
        remap_edge_loops(&mut loopback, &collapse_remap);

        result_count = remap_index_buffer(&mut result[..result_count], &collapse_remap, &remap);

        if options & SIMPLIFY_PRUNE != 0
            && result_count > target.target_index_count
            && component_nexterror <= vertex_error
        {
            result_count = prune_components(
                &mut result[..result_count],
                result_count,
                &components,
                &component_errors,
                vertex_error,
                &mut component_nexterror,
            );
        }
    }

    let mut component_nextstale = true;
    while options & SIMPLIFY_PRUNE != 0
        && result_count > target.target_index_count
        && component_nexterror <= error_limit
    {
        let component_cutoff = if component_nexterror * 1.5 < error_limit {
            component_nexterror * 1.5
        } else {
            error_limit
        };

        let mut component_maxerror = 0.0f32;
        for &e in &component_errors[..component_count] {
            if e > component_maxerror && e <= component_cutoff {
                component_maxerror = e;
            }
        }

        let new_count = prune_components(
            &mut result[..result_count],
            result_count,
            &components,
            &component_errors,
            component_cutoff,
            &mut component_nexterror,
        );
        if new_count == result_count && !component_nextstale {
            break;
        }

        component_nextstale = false;
        result_count = new_count;
        result_error = if result_error < component_maxerror {
            component_maxerror
        } else {
            result_error
        };
        vertex_error = if vertex_error < component_maxerror {
            component_maxerror
        } else {
            vertex_error
        };
    }

    if options & SIMPLIFY_INTERNAL_SOLVE != 0 {
        if let Some(writeback) = writeback {
            collapse_locked.fill(0);
            for &v in &result[..result_count] {
                collapse_locked[remap[v as usize] as usize] = 1;
                collapse_locked[v as usize] = 1;
            }

            adjacency.update(&result[..result_count], vertex_count, Some(&remap));

            let topo = Topology {
                remap: &remap,
                wedge: &wedge,
                kind: &kind,
                loops: &loops,
                loopback: &loopback,
            };
            let attr = AttributeQuadrics {
                quadrics: &attribute_quadrics,
                gradients: &attribute_gradients,
                count: attribute_count,
            };
            solve_positions(
                &mut vertex_positions,
                &vertex_quadrics,
                if use_volume {
                    Some(&volume_gradients)
                } else {
                    None
                },
                &attr,
                &topo,
                &adjacency,
                &collapse_locked,
            );
            if attribute_count != 0 {
                solve_attributes(
                    &vertex_positions,
                    &mut vertex_attributes,
                    &attr,
                    &topo,
                    &collapse_locked,
                );
            }

            let mut out = WriteBack {
                positions: writeback.positions,
                positions_stride: writeback.positions_stride,
                attributes: writeback.attributes,
                attributes_stride: writeback.attributes_stride,
                weights: writeback.weights,
            };
            let meta = FinalizeMeta {
                attribute_count,
                attribute_remap: &attribute_remap[..attribute_count],
                sparse_remap,
                scale: vertex_scale,
                offset: vertex_offset,
                kind: &kind,
                update: &collapse_locked,
                lock: vertex_lock,
            };
            finalize_vertices(&mut out, &vertex_positions, &vertex_attributes, &meta);
        }
    }

    if options & SIMPLIFY_INTERNAL_DEBUG != 0 && sparse_remap.is_none() {
        for f in 0..result_count / 3 {
            let a = result[f * 3] as usize;
            let b = result[f * 3 + 1] as usize;
            let c = result[f * 3 + 2] as usize;
            result[f * 3] |= ((kind[a] as u32) << 28)
                | ((loops[a] == b as u32 || loopback[b] == a as u32) as u32) << 31;
            result[f * 3 + 1] |= ((kind[b] as u32) << 28)
                | ((loops[b] == c as u32 || loopback[c] == b as u32) as u32) << 31;
            result[f * 3 + 2] |= ((kind[c] as u32) << 28)
                | ((loops[c] == a as u32 || loopback[a] == c as u32) as u32) << 31;
        }
    }

    if let Some(sparse_remap) = sparse_remap {
        for slot in result[..result_count].iter_mut() {
            *slot = sparse_remap[*slot as usize];
        }
    }

    let out_error = result_error.sqrt() * error_scale;
    (result_count, out_error)
}

/// Simplifies a mesh by quadric-error edge collapses. Returns the resulting
/// index count and the linear error. `destination` must hold `indices.len()`.
pub fn simplify(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &VertexData,
    target: &SimplifyTarget,
) -> (usize, f32) {
    debug_assert!(target.options & SIMPLIFY_INTERNAL_SOLVE == 0);
    simplify_edge(destination, indices, vertices, None, None, target, None)
}

/// Simplifies a mesh while preserving weighted vertex attributes.
pub fn simplify_with_attributes(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &VertexData,
    attributes: &Attributes,
    vertex_lock: Option<&[u8]>,
    target: &SimplifyTarget,
) -> (usize, f32) {
    debug_assert!(target.options & SIMPLIFY_INTERNAL_SOLVE == 0);
    simplify_edge(
        destination,
        indices,
        vertices,
        Some(attributes),
        vertex_lock,
        target,
        None,
    )
}

/// Mutable position buffer for the in-place updating simplifier.
pub struct VertexDataMut<'a> {
    /// Position floats; updated in place with the solved positions.
    pub positions: &'a mut [f32],
    /// Vertex count.
    pub count: usize,
    /// Byte stride between consecutive vertices.
    pub stride: usize,
}

/// Mutable attribute buffer for the in-place updating simplifier.
pub struct AttributesMut<'a> {
    /// Attribute floats; updated in place with the solved attributes.
    pub data: &'a mut [f32],
    /// Byte stride between consecutive vertices.
    pub stride: usize,
    /// One weight per attribute channel.
    pub weights: &'a [f32],
    /// Number of attribute channels.
    pub count: usize,
}

/// Simplifies in place, additionally solving for and writing back optimized
/// vertex positions and attributes. `indices`, `vertices`, and `attributes` are
/// all modified; returns the resulting index count and the linear error.
pub fn simplify_with_update(
    indices: &mut [u32],
    vertices: &mut VertexDataMut,
    attributes: &mut AttributesMut,
    vertex_lock: Option<&[u8]>,
    target: &SimplifyTarget,
) -> (usize, f32) {
    // the read phase needs the original positions/attributes while finalization
    // writes the solved values back, so the inputs are copied for reading
    let index_source = indices.to_vec();
    let positions_source = vertices.positions.to_vec();
    let attributes_source = attributes.data.to_vec();

    let solve_target = SimplifyTarget {
        target_index_count: target.target_index_count,
        target_error: target.target_error,
        options: target.options | SIMPLIFY_INTERNAL_SOLVE,
    };

    let vertex_data = VertexData {
        positions: &positions_source,
        count: vertices.count,
        stride: vertices.stride,
    };
    let attribute_data = if attributes.count != 0 {
        Some(Attributes {
            data: &attributes_source,
            stride: attributes.stride,
            weights: attributes.weights,
            count: attributes.count,
        })
    } else {
        None
    };

    let mut writeback = WriteBack {
        positions: vertices.positions,
        positions_stride: vertices.stride,
        attributes: attributes.data,
        attributes_stride: attributes.stride,
        weights: attributes.weights,
    };

    simplify_edge(
        indices,
        &index_source,
        &vertex_data,
        attribute_data.as_ref(),
        vertex_lock,
        &solve_target,
        Some(&mut writeback),
    )
}

/// Inputs to the grid-based binary search shared by sloppy and point modes.
struct GridSearch {
    target: usize,
    interpolation_passes: i32,
}

/// Simplifies aggressively by collapsing vertices into a uniform grid.
pub fn simplify_sloppy(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &VertexData,
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
) -> (usize, f32) {
    let index_count = indices.len();
    let vertex_count = vertices.count;
    let target_cell_count = target_index_count / 6;

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        vertices.positions,
        vertex_count,
        vertices.stride,
        None,
        None,
    );

    let mut vertex_ids = vec![0u32; vertex_count];

    let search = GridSearch {
        target: target_index_count / 3,
        interpolation_passes: 5,
    };

    let mut min_grid = (1.0
        / if target_error < 1e-3 {
            1e-3
        } else if target_error < 1.0 {
            target_error
        } else {
            1.0
        }) as i32;
    let mut max_grid = 1025;
    let mut min_triangles = 0usize;
    let mut max_triangles = index_count / 3;

    if min_grid > 1 || vertex_lock.is_some() {
        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
        min_triangles = count_triangles(&vertex_ids, indices);
    }

    let mut next_grid_size = ((target_cell_count as f32).sqrt() + 0.5) as i32;

    for pass in 0..10 + search.interpolation_passes {
        if min_triangles >= search.target || max_grid - min_grid <= 1 {
            break;
        }

        let mut grid_size = next_grid_size;
        grid_size = if grid_size <= min_grid {
            min_grid + 1
        } else if grid_size >= max_grid {
            max_grid - 1
        } else {
            grid_size
        };

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, grid_size);
        let triangles = count_triangles(&vertex_ids, indices);

        let tip = interpolate(
            (target_index_count / 3) as f32,
            min_grid as f32,
            min_triangles as f32,
            grid_size as f32,
            triangles as f32,
            max_grid as f32,
            max_triangles as f32,
        );

        if triangles <= search.target {
            min_grid = grid_size;
            min_triangles = triangles;
        } else {
            max_grid = grid_size;
            max_triangles = triangles;
        }

        next_grid_size = if pass < search.interpolation_passes {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_triangles == 0 {
        return (0, 1.0);
    }

    let table_size = hash_buckets(vertex_count);
    let mut table = vec![u32::MAX; table_size];
    let mut vertex_cells = vec![0u32; vertex_count];

    compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    let mut cell_quadrics = vec![Quadric::default(); cell_count];
    fill_cell_quadrics(
        &mut cell_quadrics,
        indices,
        &vertex_positions,
        &vertex_cells,
    );

    let mut cell_remap = vec![0u32; cell_count];
    let mut cell_errors = vec![0.0f32; cell_count];
    fill_cell_remap_quadric(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_quadrics,
        &vertex_positions,
    );

    let mut result_error = 0.0f32;
    for &e in &cell_errors {
        result_error = if result_error < e { e } else { result_error };
    }

    let tritable_size = hash_buckets(min_triangles);
    let mut tritable = vec![u32::MAX; tritable_size];
    let write = filter_triangles(
        destination,
        &mut tritable,
        indices,
        &vertex_cells,
        &cell_remap,
    );

    (write, result_error.sqrt())
}

/// Simplifies a point cloud by collapsing points into a uniform grid.
pub fn simplify_points(
    destination: &mut [u32],
    vertices: &VertexData,
    colors: Option<(&[f32], usize)>,
    color_weight: f32,
    target_vertex_count: usize,
) -> usize {
    let vertex_count = vertices.count;
    let target_cell_count = target_vertex_count;
    if target_cell_count == 0 {
        return 0;
    }

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        vertices.positions,
        vertex_count,
        vertices.stride,
        None,
        None,
    );

    let mut vertex_ids = vec![0u32; vertex_count];
    let table_size = hash_buckets(vertex_count);
    let mut table = vec![u32::MAX; table_size];

    let interpolation_passes = 5;
    let mut min_grid = 0;
    let mut max_grid = 1025;
    let mut min_vertices = 0usize;
    let mut max_vertices = vertex_count;

    let colors_stride = colors.map(|(data, stride)| (data, stride / size_of::<f32>()));

    let mut next_grid_size = ((target_cell_count as f32).sqrt() + 0.5) as i32;

    for pass in 0..10 + interpolation_passes {
        let mut grid_size = next_grid_size;
        grid_size = if grid_size <= min_grid {
            min_grid + 1
        } else if grid_size >= max_grid {
            max_grid - 1
        } else {
            grid_size
        };

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, grid_size);
        let vertices_count = count_vertex_cells(&mut table, &vertex_ids);

        let tip = interpolate(
            target_vertex_count as f32,
            min_grid as f32,
            min_vertices as f32,
            grid_size as f32,
            vertices_count as f32,
            max_grid as f32,
            max_vertices as f32,
        );

        if vertices_count <= target_vertex_count {
            min_grid = grid_size;
            min_vertices = vertices_count;
        } else {
            max_grid = grid_size;
            max_vertices = vertices_count;
        }

        if vertices_count == target_vertex_count || max_grid - min_grid <= 1 {
            break;
        }

        next_grid_size = if pass < interpolation_passes {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_vertices == 0 {
        return 0;
    }

    let mut vertex_cells = vec![0u32; vertex_count];
    compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, min_grid);
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    let mut cell_reservoirs = vec![Reservoir::default(); cell_count];
    fill_cell_reservoirs(
        &mut cell_reservoirs,
        &vertex_positions,
        colors_stride,
        &vertex_cells,
    );

    let mut cell_remap = vec![0u32; cell_count];
    let mut cell_errors = vec![0.0f32; cell_count];

    let color_weight_scaled = color_weight
        * (if min_grid == 1 {
            1.0
        } else {
            1.0 / (min_grid - 1) as f32
        });
    fill_cell_remap_reservoir(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_reservoirs,
        &vertex_positions,
        colors_stride,
        color_weight_scaled * color_weight_scaled,
    );

    destination[..cell_count].copy_from_slice(&cell_remap);
    cell_count
}

/// Removes small disconnected components below `target_error`; returns the
/// surviving index count.
pub fn simplify_prune(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &VertexData,
    target_error: f32,
) -> usize {
    let index_count = indices.len();
    let vertex_count = vertices.count;

    let result = &mut destination[..index_count];
    result.copy_from_slice(indices);

    let mut remap = vec![0u32; vertex_count];
    build_position_remap(&mut remap, None, vertices.positions, vertices.stride, None);

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        vertices.positions,
        vertex_count,
        vertices.stride,
        None,
        None,
    );

    let mut components = vec![0u32; vertex_count];
    let component_count = build_components(&mut components, result, &remap);

    let mut component_errors = vec![0.0f32; component_count * 4];
    measure_components(
        &mut component_errors,
        component_count,
        &components,
        &vertex_positions,
    );

    let mut component_nexterror = 0.0f32;
    prune_components(
        result,
        index_count,
        &components,
        &component_errors,
        target_error * target_error,
        &mut component_nexterror,
    )
}

/// Returns the largest axis extent of the position bounding box, the unit in
/// which absolute simplification errors are expressed.
pub fn simplify_scale(positions: &[f32], vertex_count: usize, stride: usize) -> f32 {
    rescale_positions(None, positions, vertex_count, stride, None, None)
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_simplify(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            target_index_count: usize,
            target_error: f32,
            options: u32,
            result_error: *mut f32,
        ) -> usize;
        fn meshopt_simplifyWithAttributes(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            vertex_attributes: *const f32,
            vertex_attributes_stride: usize,
            attribute_weights: *const f32,
            attribute_count: usize,
            vertex_lock: *const u8,
            target_index_count: usize,
            target_error: f32,
            options: u32,
            result_error: *mut f32,
        ) -> usize;
        fn meshopt_simplifySloppy(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            vertex_lock: *const u8,
            target_index_count: usize,
            target_error: f32,
            result_error: *mut f32,
        ) -> usize;
        fn meshopt_simplifyPoints(
            destination: *mut u32,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            vertex_colors: *const f32,
            vertex_colors_stride: usize,
            color_weight: f32,
            target_vertex_count: usize,
        ) -> usize;
        fn meshopt_simplifyPrune(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            target_error: f32,
        ) -> usize;
        fn meshopt_simplifyScale(
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        ) -> f32;
        fn meshopt_simplifyWithUpdate(
            indices: *mut u32,
            index_count: usize,
            vertex_positions: *mut f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            vertex_attributes: *mut f32,
            vertex_attributes_stride: usize,
            attribute_weights: *const f32,
            attribute_count: usize,
            vertex_lock: *const u8,
            target_index_count: usize,
            target_error: f32,
            options: u32,
            result_error: *mut f32,
        ) -> usize;
    }

    /// Builds a small random grid mesh (a jittered n-by-n manifold with a
    /// border) plus one detached triangle, exercising the border, prune, and
    /// collapse paths.
    fn make_mesh(rng: &mut ChaCha8Rng) -> (Vec<u32>, Vec<f32>, usize) {
        let n = rng.gen_range(4usize..=12);
        let mut positions = Vec::new();
        for y in 0..n {
            for x in 0..n {
                positions.push(x as f32 / (n - 1) as f32 + rng.gen_range(-0.01f32..0.01));
                positions.push(y as f32 / (n - 1) as f32 + rng.gen_range(-0.01f32..0.01));
                positions.push(rng.gen_range(-0.05f32..0.05));
            }
        }
        let mut indices = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let a = (y * n + x) as u32;
                let b = (y * n + x + 1) as u32;
                let c = ((y + 1) * n + x) as u32;
                let d = ((y + 1) * n + x + 1) as u32;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        // a small detached component
        let base = positions.len() as u32 / 3;
        positions.extend_from_slice(&[5.0, 5.0, 5.0, 5.1, 5.0, 5.0, 5.0, 5.1, 5.0]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
        let vertex_count = positions.len() / 3;
        (indices, positions, vertex_count)
    }

    /// Differential test of the plain simplifier against the C reference across
    /// the option matrix (lock-border, prune, regularize, absolute error,
    /// permissive) and random targets, asserting identical indices and error.
    #[test]
    fn simplify_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(180);
        let option_set = [
            0u32,
            SIMPLIFY_LOCK_BORDER,
            SIMPLIFY_PRUNE,
            SIMPLIFY_REGULARIZE,
            SIMPLIFY_ERROR_ABSOLUTE,
            SIMPLIFY_PERMISSIVE,
        ];
        for _ in 0..600 {
            let (indices, positions, vertex_count) = make_mesh(&mut rng);
            let target_ratio = rng.gen_range(0.1f32..0.9);
            let target_index_count = (((indices.len() / 3) as f32 * target_ratio) as usize) * 3;
            let target_error = rng.gen_range(0.0f32..0.5);
            let options = option_set[rng.gen_range(0..option_set.len())];

            let mut got = vec![0u32; indices.len()];
            let vd = VertexData {
                positions: &positions,
                count: vertex_count,
                stride: 12,
            };
            let tgt = SimplifyTarget {
                target_index_count,
                target_error,
                options,
            };
            let (gn, ge) = simplify(&mut got, &indices, &vd, &tgt);

            let mut want = vec![0u32; indices.len()];
            let mut we = 0.0f32;
            let wn = unsafe {
                meshopt_simplify(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    12,
                    target_index_count,
                    target_error,
                    options,
                    &mut we,
                )
            };

            assert_eq!(gn, wn, "count mismatch");
            assert_eq!(got[..gn], want[..wn]);
            assert_eq!(ge.to_bits(), we.to_bits(), "error mismatch {ge} vs {we}");
        }
    }

    /// Differential test of attribute-aware simplification against the C
    /// reference over random attribute channels and weights, asserting identical
    /// indices and error.
    #[test]
    fn simplify_with_attributes_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(181);
        for _ in 0..400 {
            let (indices, positions, vertex_count) = make_mesh(&mut rng);
            let attribute_count = rng.gen_range(1usize..=4);
            let stride_floats = attribute_count;
            let mut attributes = vec![0.0f32; vertex_count * stride_floats];
            for a in &mut attributes {
                *a = rng.gen_range(-1.0f32..1.0);
            }
            let weights: Vec<f32> = (0..attribute_count)
                .map(|_| rng.gen_range(0.0f32..1.0))
                .collect();
            let target_index_count =
                (((indices.len() / 3) as f32 * rng.gen_range(0.1f32..0.9)) as usize) * 3;
            let target_error = rng.gen_range(0.0f32..0.5);

            let mut got = vec![0u32; indices.len()];
            let vd = VertexData {
                positions: &positions,
                count: vertex_count,
                stride: 12,
            };
            let attr = Attributes {
                data: &attributes,
                stride: stride_floats * 4,
                weights: &weights,
                count: attribute_count,
            };
            let tgt = SimplifyTarget {
                target_index_count,
                target_error,
                options: 0,
            };
            let (gn, ge) = simplify_with_attributes(&mut got, &indices, &vd, &attr, None, &tgt);

            let mut want = vec![0u32; indices.len()];
            let mut we = 0.0f32;
            let wn = unsafe {
                meshopt_simplifyWithAttributes(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    12,
                    attributes.as_ptr(),
                    stride_floats * 4,
                    weights.as_ptr(),
                    attribute_count,
                    std::ptr::null(),
                    target_index_count,
                    target_error,
                    0,
                    &mut we,
                )
            };

            assert_eq!(gn, wn, "count mismatch");
            assert_eq!(got[..gn], want[..wn]);
            assert_eq!(ge.to_bits(), we.to_bits());
        }
    }

    /// Differential test of the in-place updating simplifier against the C
    /// reference, asserting the surviving indices and the solved positions and
    /// attributes match bit for bit.
    #[test]
    fn simplify_with_update_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(183);
        for _ in 0..400 {
            let (indices, base_positions, vertex_count) = make_mesh(&mut rng);
            let attribute_count = rng.gen_range(0usize..=3);
            let stride_floats = attribute_count.max(1);
            let mut base_attributes = vec![0.0f32; vertex_count * stride_floats];
            for a in &mut base_attributes {
                *a = rng.gen_range(-1.0f32..1.0);
            }
            let weights: Vec<f32> = (0..attribute_count)
                .map(|_| rng.gen_range(0.1f32..1.0))
                .collect();
            let target_index_count =
                (((indices.len() / 3) as f32 * rng.gen_range(0.2f32..0.8)) as usize) * 3;
            let target_error = rng.gen_range(0.0f32..0.5);

            // mine: operate on private copies
            let mut gi = indices.clone();
            let mut gp = base_positions.clone();
            let mut ga = base_attributes.clone();
            let (gn, ge) = {
                let mut vd = VertexDataMut {
                    positions: &mut gp,
                    count: vertex_count,
                    stride: 12,
                };
                let mut attr = AttributesMut {
                    data: &mut ga,
                    stride: stride_floats * 4,
                    weights: &weights,
                    count: attribute_count,
                };
                let tgt = SimplifyTarget {
                    target_index_count,
                    target_error,
                    options: 0,
                };
                simplify_with_update(&mut gi, &mut vd, &mut attr, None, &tgt)
            };

            // oracle: operate on its own copies
            let mut wi = indices.clone();
            let mut wp = base_positions.clone();
            let mut wa = base_attributes.clone();
            let mut we = 0.0f32;
            let wn = unsafe {
                meshopt_simplifyWithUpdate(
                    wi.as_mut_ptr(),
                    indices.len(),
                    wp.as_mut_ptr(),
                    vertex_count,
                    12,
                    wa.as_mut_ptr(),
                    stride_floats * 4,
                    weights.as_ptr(),
                    attribute_count,
                    std::ptr::null(),
                    target_index_count,
                    target_error,
                    0,
                    &mut we,
                )
            };

            assert_eq!(gn, wn, "update count");
            assert_eq!(gi[..gn], wi[..wn], "update indices");
            let gpb: Vec<u32> = gp.iter().map(|f| f.to_bits()).collect();
            let wpb: Vec<u32> = wp.iter().map(|f| f.to_bits()).collect();
            assert_eq!(gpb, wpb, "update positions");
            let gab: Vec<u32> = ga.iter().map(|f| f.to_bits()).collect();
            let wab: Vec<u32> = wa.iter().map(|f| f.to_bits()).collect();
            assert_eq!(gab, wab, "update attributes");
            assert_eq!(ge.to_bits(), we.to_bits(), "update error");
        }
    }

    /// Differential test of the sloppy, points, prune, and scale entry points
    /// against the C reference on the same random meshes.
    #[test]
    fn simplify_sloppy_points_prune_scale_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(182);
        for _ in 0..400 {
            let (indices, positions, vertex_count) = make_mesh(&mut rng);

            // scale
            let gs = simplify_scale(&positions, vertex_count, 12);
            let ws = unsafe { meshopt_simplifyScale(positions.as_ptr(), vertex_count, 12) };
            assert_eq!(gs.to_bits(), ws.to_bits());

            // sloppy
            let target_index_count =
                (((indices.len() / 3) as f32 * rng.gen_range(0.1f32..0.6)) as usize).max(1) * 3;
            let target_error = rng.gen_range(0.0f32..0.5);
            let mut got = vec![0u32; indices.len()];
            let vd = VertexData {
                positions: &positions,
                count: vertex_count,
                stride: 12,
            };
            let (gn, ge) = simplify_sloppy(
                &mut got,
                &indices,
                &vd,
                None,
                target_index_count,
                target_error,
            );
            let mut want = vec![0u32; indices.len()];
            let mut we = 0.0f32;
            let wn = unsafe {
                meshopt_simplifySloppy(
                    want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    12,
                    std::ptr::null(),
                    target_index_count,
                    target_error,
                    &mut we,
                )
            };
            assert_eq!(gn, wn, "sloppy count");
            assert_eq!(got[..gn], want[..wn], "sloppy indices");
            assert_eq!(ge.to_bits(), we.to_bits(), "sloppy error");

            // prune
            let mut gotp = vec![0u32; indices.len()];
            let gpn = simplify_prune(&mut gotp, &indices, &vd, 0.5);
            let mut wantp = vec![0u32; indices.len()];
            let wpn = unsafe {
                meshopt_simplifyPrune(
                    wantp.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    12,
                    0.5,
                )
            };
            assert_eq!(gpn, wpn, "prune count");
            assert_eq!(gotp[..gpn], wantp[..wpn], "prune indices");

            // points
            let target_vertex_count = rng.gen_range(1..=vertex_count);
            let mut gotv = vec![0u32; vertex_count];
            let gvn = simplify_points(&mut gotv, &vd, None, 0.0, target_vertex_count);
            let mut wantv = vec![0u32; vertex_count];
            let wvn = unsafe {
                meshopt_simplifyPoints(
                    wantv.as_mut_ptr(),
                    positions.as_ptr(),
                    vertex_count,
                    12,
                    std::ptr::null(),
                    0,
                    0.0,
                    target_vertex_count,
                )
            };
            assert_eq!(gvn, wvn, "points count");
            assert_eq!(gotv[..gvn], wantv[..wvn], "points indices");
        }
    }
}
