//! Generation of index buffers and vertex remaps: welding duplicate vertices,
//! building shadow / adjacency / tessellation index buffers, and rewriting an
//! index buffer to a provoking-vertex layout.
//!
//! Deduplication uses an open-addressed hash table over vertex contents, hashed
//! with the spatial hash of Teschner et al., "Optimized Spatial Hashing for
//! Collision Detection of Deformable Objects" (2003). The adjacency buffer
//! follows McDonald and Kilgard, "Crack-Free Point-Normal Triangles" (2010), and
//! the provoking-vertex pass supports Hable, "Variable Rate Shading with
//! Visibility Buffer Rendering" (2024).

/// One vertex attribute stream for the multi-stream remap and filter functions.
pub struct Stream<'a> {
    /// Attribute bytes; vertex `i` starts at byte `i * stride`.
    pub data: &'a [u8],
    /// Number of bytes per vertex that participate in comparison.
    pub size: usize,
    /// Distance in bytes between consecutive vertices.
    pub stride: usize,
}

/// Hashes four bytes at a time with the MurmurHash2 mixing step.
///
/// Only whole 4-byte groups are mixed; any trailing bytes are ignored. This is a
/// bucket hash backed by an exact byte comparison, so dropping the tail only
/// affects bucket distribution, never correctness.
fn hash_update4(mut h: u32, key: &[u8]) -> u32 {
    const M: u32 = 0x5bd1_e995;
    const R: u32 = 24;

    for chunk in key.chunks_exact(4) {
        let mut k = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h = h.wrapping_mul(M);
        h ^= k;
    }

    h
}

/// A key type that an open-addressed table can mark as empty.
trait Slot: Copy + PartialEq {
    /// The sentinel stored in unused buckets.
    const EMPTY: Self;
}

impl Slot for u32 {
    const EMPTY: Self = u32::MAX;
}

impl Slot for u64 {
    const EMPTY: Self = u64::MAX;
}

/// Hashes and compares keys for an open-addressed table.
trait Hasher<K> {
    /// Maps a key to a bucket hash.
    fn hash(&self, key: K) -> usize;
    /// Reports whether a stored key and a query key are equal.
    fn equal(&self, stored: K, key: K) -> bool;
}

/// Smallest power of two that keeps the table at most 80 percent full.
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

/// Returns the bucket for `key`: either the matching entry or the first empty
/// slot, found by quadratic probing.
fn hash_lookup<K: Slot, H: Hasher<K>>(table: &[K], hasher: &H, key: K) -> usize {
    let hashmod = table.len() - 1;
    let mut bucket = hasher.hash(key) & hashmod;

    for probe in 0..=hashmod {
        let entry = table[bucket];
        if entry == K::EMPTY || hasher.equal(entry, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full");
}

/// Hashes vertices by the raw bytes of one attribute buffer.
struct VertexHasher<'a> {
    vertices: &'a [u8],
    size: usize,
    stride: usize,
}

impl Hasher<u32> for VertexHasher<'_> {
    fn hash(&self, index: u32) -> usize {
        let base = index as usize * self.stride;
        hash_update4(0, &self.vertices[base..base + self.size]) as usize
    }

    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let l = lhs as usize * self.stride;
        let r = rhs as usize * self.stride;
        self.vertices[l..l + self.size] == self.vertices[r..r + self.size]
    }
}

/// Hashes vertices by the raw bytes of several attribute streams combined.
struct StreamHasher<'a> {
    streams: &'a [Stream<'a>],
}

impl Hasher<u32> for StreamHasher<'_> {
    fn hash(&self, index: u32) -> usize {
        let mut h = 0u32;
        for stream in self.streams {
            let base = index as usize * stream.stride;
            h = hash_update4(h, &stream.data[base..base + stream.size]);
        }
        h as usize
    }

    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        self.streams.iter().all(|stream| {
            let l = lhs as usize * stream.stride;
            let r = rhs as usize * stream.stride;
            stream.data[l..l + stream.size] == stream.data[r..r + stream.size]
        })
    }
}

/// Hashes vertices by position, normalizing negative zero, with an optional
/// caller predicate to refine equality.
struct CustomHasher<'a> {
    positions: &'a [f32],
    stride_float: usize,
    callback: Option<&'a dyn Fn(u32, u32) -> bool>,
}

impl Hasher<u32> for CustomHasher<'_> {
    fn hash(&self, index: u32) -> usize {
        let base = index as usize * self.stride_float;
        let canonical = |bits: u32| if bits == 0x8000_0000 { 0 } else { bits };

        let mut x = canonical(self.positions[base].to_bits());
        let mut y = canonical(self.positions[base + 1].to_bits());
        let mut z = canonical(self.positions[base + 2].to_bits());

        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791)) as usize
    }

    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let l = lhs as usize * self.stride_float;
        let r = rhs as usize * self.stride_float;
        if self.positions[l] != self.positions[r]
            || self.positions[l + 1] != self.positions[r + 1]
            || self.positions[l + 2] != self.positions[r + 2]
        {
            return false;
        }
        match self.callback {
            Some(callback) => callback(lhs, rhs),
            None => true,
        }
    }
}

/// Hashes vertices by the exact bit pattern of their three position floats.
///
/// Unlike [`CustomHasher`] this does not normalize negative zero; it mirrors a
/// byte comparison of the position data, so signed zeros are distinct.
struct PositionBitsHasher<'a> {
    positions: &'a [f32],
    stride_float: usize,
}

impl Hasher<u32> for PositionBitsHasher<'_> {
    fn hash(&self, index: u32) -> usize {
        let base = index as usize * self.stride_float;
        let mut bytes = [0u8; 12];
        bytes[0..4].copy_from_slice(&self.positions[base].to_le_bytes());
        bytes[4..8].copy_from_slice(&self.positions[base + 1].to_le_bytes());
        bytes[8..12].copy_from_slice(&self.positions[base + 2].to_le_bytes());
        hash_update4(0, &bytes) as usize
    }

    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let l = lhs as usize * self.stride_float;
        let r = rhs as usize * self.stride_float;
        self.positions[l].to_bits() == self.positions[r].to_bits()
            && self.positions[l + 1].to_bits() == self.positions[r + 1].to_bits()
            && self.positions[l + 2].to_bits() == self.positions[r + 2].to_bits()
    }
}

/// Hashes directed edges by their endpoints' canonical (position-welded) ids.
struct EdgeHasher<'a> {
    remap: &'a [u32],
}

impl Hasher<u64> for EdgeHasher<'_> {
    fn hash(&self, edge: u64) -> usize {
        let mut h1 = self.remap[(edge >> 32) as usize];
        let mut h2 = self.remap[edge as u32 as usize];
        const M: u32 = 0x5bd1_e995;

        h1 ^= h2 >> 18;
        h1 = h1.wrapping_mul(M);
        h2 ^= h1 >> 22;
        h2 = h2.wrapping_mul(M);
        h1 ^= h2 >> 17;
        h1 = h1.wrapping_mul(M);
        h2 ^= h1 >> 19;
        h2 = h2.wrapping_mul(M);

        h2 as usize
    }

    fn equal(&self, lhs: u64, rhs: u64) -> bool {
        self.remap[(lhs >> 32) as usize] == self.remap[(rhs >> 32) as usize]
            && self.remap[lhs as u32 as usize] == self.remap[rhs as u32 as usize]
    }
}

/// A triangle identified by its three welded vertex ids, for duplicate removal.
#[derive(Clone, Copy, PartialEq)]
struct TriangleKey {
    a: u32,
    b: u32,
    c: u32,
}

impl Slot for TriangleKey {
    const EMPTY: Self = TriangleKey {
        a: u32::MAX,
        b: u32::MAX,
        c: u32::MAX,
    };
}

/// Hashes canonicalized triangles by their three ids.
struct TriangleKeyHasher;

impl Hasher<TriangleKey> for TriangleKeyHasher {
    fn hash(&self, key: TriangleKey) -> usize {
        (key.a.wrapping_mul(73856093) ^ key.b.wrapping_mul(19349663) ^ key.c.wrapping_mul(83492791))
            as usize
    }

    fn equal(&self, stored: TriangleKey, key: TriangleKey) -> bool {
        stored == key
    }
}

/// Returns the original index of corner `i`, treating `None` as the identity.
fn corner(indices: Option<&[u32]>, i: usize) -> u32 {
    match indices {
        Some(indices) => indices[i],
        None => i as u32,
    }
}

/// Builds a remap that points each vertex at the first vertex it is equal to.
///
/// Walking the index buffer, each not-yet-mapped vertex is assigned the next
/// free output slot the first time its content is seen, and later vertices with
/// equal content share that slot. Returns the number of unique vertices.
fn generate_vertex_remap_with<H: Hasher<u32>>(
    remap: &mut [u32],
    indices: Option<&[u32]>,
    index_count: usize,
    hasher: &H,
) -> usize {
    remap.fill(u32::MAX);
    let mut table = vec![u32::MAX; hash_buckets(remap.len())];
    let mut next_vertex = 0u32;

    for i in 0..index_count {
        let index = corner(indices, i);
        if remap[index as usize] != u32::MAX {
            continue;
        }

        let bucket = hash_lookup(&table, hasher, index);
        if table[bucket] == u32::MAX {
            table[bucket] = index;
            remap[index as usize] = next_vertex;
            next_vertex += 1;
        } else {
            remap[index as usize] = remap[table[bucket] as usize];
        }
    }

    next_vertex as usize
}

/// Builds a vertex remap that welds vertices with identical attribute bytes.
///
/// `remap` has one entry per vertex (its length is the vertex count). `indices`
/// is the index buffer, or `None` for an identity sequence. `vertices` holds
/// `remap.len()` tightly packed vertices of `vertex_size` bytes each. Returns
/// the unique vertex count.
pub fn generate_vertex_remap(
    remap: &mut [u32],
    indices: Option<&[u32]>,
    vertices: &[u8],
    vertex_size: usize,
) -> usize {
    debug_assert!((1..=256).contains(&vertex_size));
    let index_count = indices.map_or(remap.len(), <[u32]>::len);
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_size,
    };
    generate_vertex_remap_with(remap, indices, index_count, &hasher)
}

/// Builds a vertex remap that welds vertices identical across all `streams`.
/// Arguments otherwise match [`generate_vertex_remap`].
pub fn generate_vertex_remap_multi(
    remap: &mut [u32],
    indices: Option<&[u32]>,
    streams: &[Stream],
) -> usize {
    debug_assert!((1..=16).contains(&streams.len()));
    let index_count = indices.map_or(remap.len(), <[u32]>::len);
    let hasher = StreamHasher { streams };
    generate_vertex_remap_with(remap, indices, index_count, &hasher)
}

/// Builds a vertex remap that welds vertices by position, optionally refined by
/// `callback(a, b)` which must agree for two equal-position vertices to weld.
///
/// `positions` holds positions with a stride of `vertex_positions_stride` bytes;
/// other arguments match [`generate_vertex_remap`].
pub fn generate_vertex_remap_custom(
    remap: &mut [u32],
    indices: Option<&[u32]>,
    positions: &[f32],
    vertex_positions_stride: usize,
    callback: Option<&dyn Fn(u32, u32) -> bool>,
) -> usize {
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    let index_count = indices.map_or(remap.len(), <[u32]>::len);
    let hasher = CustomHasher {
        positions,
        stride_float: vertex_positions_stride / std::mem::size_of::<f32>(),
        callback,
    };
    generate_vertex_remap_with(remap, indices, index_count, &hasher)
}

/// Rewrites a vertex buffer into the order given by a remap.
///
/// Vertex `i` is copied to slot `remap[i]` unless `remap[i]` is [`u32::MAX`].
/// `vertices` and `destination` hold `remap.len()` vertices of `vertex_size`
/// bytes; the destination is filled up to the unique vertex count.
pub fn remap_vertex_buffer(
    destination: &mut [u8],
    vertices: &[u8],
    vertex_size: usize,
    remap: &[u32],
) {
    debug_assert!((1..=256).contains(&vertex_size));
    for (i, &target) in remap.iter().enumerate() {
        if target != u32::MAX {
            let to = target as usize * vertex_size;
            let from = i * vertex_size;
            destination[to..to + vertex_size].copy_from_slice(&vertices[from..from + vertex_size]);
        }
    }
}

/// Rewrites an index buffer through a remap.
///
/// `destination[i] = remap[indices[i]]`, with `None` indices treated as the
/// identity. `destination` and `indices` (when present) have equal length.
pub fn remap_index_buffer(destination: &mut [u32], indices: Option<&[u32]>, remap: &[u32]) {
    for (i, slot) in destination.iter_mut().enumerate() {
        *slot = remap[corner(indices, i) as usize];
    }
}

/// Drops degenerate and duplicate triangles, keeping the first of each unique
/// triangle under the given vertex remap.
fn filter_index_buffer_with(destination: &mut [u32], indices: &[u32], remap: &[u32]) -> usize {
    let face_count = indices.len() / 3;
    let mut table = vec![TriangleKey::EMPTY; hash_buckets(face_count)];
    let hasher = TriangleKeyHasher;
    let mut write = 0;

    for triangle in indices.chunks_exact(3) {
        let (a, b, c) = (triangle[0], triangle[1], triangle[2]);
        let mut ra = remap[a as usize];
        let mut rb = remap[b as usize];
        let mut rc = remap[c as usize];

        if ra == rb || ra == rc || rb == rc {
            continue;
        }

        // rotate so the smallest id leads, preserving winding, to canonicalize
        if rb < ra && rb < rc {
            (ra, rb, rc) = (rb, rc, ra);
        } else if rc < ra && rc < rb {
            (ra, rb, rc) = (rc, ra, rb);
        }

        let key = TriangleKey {
            a: ra,
            b: rb,
            c: rc,
        };
        let bucket = hash_lookup(&table, &hasher, key);
        if table[bucket].a != u32::MAX {
            continue;
        }
        table[bucket] = key;

        destination[write] = a;
        destination[write + 1] = b;
        destination[write + 2] = c;
        write += 3;
    }

    write
}

/// Removes degenerate and duplicate triangles, welding vertices by attribute
/// bytes to decide which triangles are duplicates.
///
/// `vertices` holds `vertex_count` vertices of `vertex_size` comparison bytes at
/// `vertex_stride` apart. `destination` has room for `indices.len()` indices.
/// Returns the kept index count.
pub fn filter_index_buffer(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_stride,
    };
    let mut remap = vec![0u32; vertex_count];
    generate_vertex_remap_with(&mut remap, Some(indices), indices.len(), &hasher);
    filter_index_buffer_with(destination, indices, &remap)
}

/// Like [`filter_index_buffer`] but welds vertices across several streams.
pub fn filter_index_buffer_multi(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    streams: &[Stream],
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((1..=16).contains(&streams.len()));
    let hasher = StreamHasher { streams };
    let mut remap = vec![0u32; vertex_count];
    generate_vertex_remap_with(&mut remap, Some(indices), indices.len(), &hasher);
    filter_index_buffer_with(destination, indices, &remap)
}

/// Rewrites an index buffer so vertices that share the hashed content collapse
/// to one id, producing a shadow / depth-only index buffer.
fn generate_shadow_buffer_with<H: Hasher<u32>>(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    hasher: &H,
) {
    let mut remap = vec![u32::MAX; vertex_count];
    let mut table = vec![u32::MAX; hash_buckets(vertex_count)];

    for (i, &index) in indices.iter().enumerate() {
        if remap[index as usize] == u32::MAX {
            let bucket = hash_lookup(&table, hasher, index);
            if table[bucket] == u32::MAX {
                table[bucket] = index;
            }
            remap[index as usize] = table[bucket];
        }
        destination[i] = remap[index as usize];
    }
}

/// Builds a shadow index buffer that points equal-position vertices at a shared
/// id, so a depth pass reuses transformed vertices.
///
/// `vertices` holds `vertex_count` vertices of `vertex_size` comparison bytes at
/// `vertex_stride` apart. `destination` has `indices.len()` entries.
pub fn generate_shadow_index_buffer(
    destination: &mut [u32],
    indices: &[u32],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_stride,
    };
    generate_shadow_buffer_with(destination, indices, vertex_count, &hasher);
}

/// Like [`generate_shadow_index_buffer`] but welds across several streams.
pub fn generate_shadow_index_buffer_multi(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    streams: &[Stream],
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((1..=16).contains(&streams.len()));
    let hasher = StreamHasher { streams };
    generate_shadow_buffer_with(destination, indices, vertex_count, &hasher);
}

/// Builds a remap that points each vertex at the first vertex sharing its
/// position (negative zero normalized).
///
/// `positions` holds `vertex_count` positions at `vertex_positions_stride`
/// bytes apart; `destination` has `vertex_count` entries.
pub fn generate_position_remap(
    destination: &mut [u32],
    positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) {
    debug_assert!((12..=256).contains(&vertex_positions_stride));
    let hasher = CustomHasher {
        positions,
        stride_float: vertex_positions_stride / std::mem::size_of::<f32>(),
        callback: None,
    };
    let mut table = vec![u32::MAX; hash_buckets(vertex_count)];

    for (i, slot) in destination.iter_mut().enumerate().take(vertex_count) {
        let bucket = hash_lookup(&table, &hasher, i as u32);
        if table[bucket] == u32::MAX {
            table[bucket] = i as u32;
        }
        *slot = table[bucket];
    }
}

/// Builds the position weld remap used by the adjacency and tessellation passes,
/// comparing the exact position bytes (signed zeros distinct).
fn build_position_remap(
    remap: &mut [u32],
    positions: &[f32],
    vertex_count: usize,
    stride_float: usize,
) {
    let hasher = PositionBitsHasher {
        positions,
        stride_float,
    };
    let mut table = vec![u32::MAX; hash_buckets(vertex_count)];

    for (i, slot) in remap.iter_mut().enumerate().take(vertex_count) {
        let bucket = hash_lookup(&table, &hasher, i as u32);
        if table[bucket] == u32::MAX {
            table[bucket] = i as u32;
        }
        *slot = table[bucket];
    }
}

/// Builds an adjacency index buffer with 6 indices per triangle: each edge is
/// followed by the opposite vertex of the neighboring triangle (or the edge's
/// own start vertex on a boundary).
///
/// `destination` has `2 * indices.len()` entries. `positions` holds
/// `vertex_count` positions at `vertex_positions_stride` bytes apart.
pub fn generate_adjacency_index_buffer(
    destination: &mut [u32],
    indices: &[u32],
    positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));

    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let stride_float = vertex_positions_stride / std::mem::size_of::<f32>();
    let index_count = indices.len();

    let mut remap = vec![0u32; vertex_count];
    build_position_remap(&mut remap, positions, vertex_count, stride_float);
    let hasher = EdgeHasher { remap: &remap };

    let table_size = hash_buckets(index_count);
    let mut edge_table = vec![u64::MAX; table_size];
    let mut opposite_vertex = vec![u32::MAX; table_size];

    for base in (0..index_count).step_by(3) {
        for e in 0..3 {
            let i0 = indices[base + e];
            let i1 = indices[base + NEXT[e]];
            let i2 = indices[base + NEXT[e + 1]];

            let edge = ((i0 as u64) << 32) | i1 as u64;
            let bucket = hash_lookup(&edge_table, &hasher, edge);
            if edge_table[bucket] == u64::MAX {
                edge_table[bucket] = edge;
                opposite_vertex[bucket] = i2;
            }
        }
    }

    for base in (0..index_count).step_by(3) {
        let mut patch = [0u32; 6];
        for e in 0..3 {
            let i0 = indices[base + e];
            let i1 = indices[base + NEXT[e]];

            // look up the oppositely directed edge of the neighbor
            let edge = ((i1 as u64) << 32) | i0 as u64;
            let bucket = hash_lookup(&edge_table, &hasher, edge);

            patch[e * 2] = i0;
            patch[e * 2 + 1] = if edge_table[bucket] == u64::MAX {
                i0
            } else {
                opposite_vertex[bucket]
            };
        }
        let out = base * 2;
        destination[out..out + 6].copy_from_slice(&patch);
    }
}

/// Builds a tessellation control index buffer with 12 indices per triangle: the
/// three corners, the three neighbor edges, and the three dominant (welded)
/// corner ids.
///
/// `destination` has `4 * indices.len()` entries. Position arguments match
/// [`generate_adjacency_index_buffer`].
pub fn generate_tessellation_index_buffer(
    destination: &mut [u32],
    indices: &[u32],
    positions: &[f32],
    vertex_count: usize,
    vertex_positions_stride: usize,
) {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((12..=256).contains(&vertex_positions_stride));

    const NEXT: [usize; 3] = [1, 2, 0];
    let stride_float = vertex_positions_stride / std::mem::size_of::<f32>();
    let index_count = indices.len();

    let mut remap = vec![0u32; vertex_count];
    build_position_remap(&mut remap, positions, vertex_count, stride_float);
    let hasher = EdgeHasher { remap: &remap };

    let table_size = hash_buckets(index_count);
    let mut edge_table = vec![u64::MAX; table_size];

    for base in (0..index_count).step_by(3) {
        for e in 0..3 {
            let i0 = indices[base + e];
            let i1 = indices[base + NEXT[e]];
            let edge = ((i0 as u64) << 32) | i1 as u64;
            let bucket = hash_lookup(&edge_table, &hasher, edge);
            if edge_table[bucket] == u64::MAX {
                edge_table[bucket] = edge;
            }
        }
    }

    for base in (0..index_count).step_by(3) {
        let mut patch = [0u32; 12];
        for e in 0..3 {
            let i0 = indices[base + e];
            let i1 = indices[base + NEXT[e]];

            let edge = ((i1 as u64) << 32) | i0 as u64;
            let bucket = hash_lookup(&edge_table, &hasher, edge);
            // a boundary edge has no neighbor, so it refers to itself
            let opposite = if edge_table[bucket] == u64::MAX {
                edge
            } else {
                edge_table[bucket]
            };

            patch[e] = i0;
            patch[3 + e * 2] = opposite as u32;
            patch[3 + e * 2 + 1] = (opposite >> 32) as u32;
            patch[9 + e] = remap[i0 as usize];
        }
        let out = base * 4;
        destination[out..out + 12].copy_from_slice(&patch);
    }
}

/// Rewrites an index buffer so each triangle's first index is a unique
/// provoking vertex, cloning vertices as needed.
///
/// `destination` has `indices.len()` entries. `reorder` receives, for each
/// emitted vertex, the original vertex to source attributes from; it must hold
/// up to `vertex_count + indices.len() / 3` entries. Returns the number of
/// reorder entries written (the new vertex count).
pub fn generate_provoking_index_buffer(
    destination: &mut [u32],
    reorder: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));

    let index_count = indices.len();
    let mut remap = vec![u32::MAX; vertex_count];

    // 8-bit valence counters; outliers above 255 wrap, which only perturbs the
    // corner heuristic
    let mut valence = vec![0u8; vertex_count];
    for &index in indices {
        valence[index as usize] = valence[index as usize].wrapping_add(1);
    }

    let mut reorder_offset = 0u32;

    for base in (0..index_count).step_by(3) {
        let mut a = indices[base];
        let mut b = indices[base + 1];
        let mut c = indices[base + 2];

        // prefer an unseen provoking vertex, breaking ties toward least valence
        let unseen = |v: u32| {
            if remap[v as usize] == u32::MAX {
                valence[v as usize] as u32
            } else {
                u32::MAX
            }
        };
        let va = unseen(a);
        let vb = unseen(b);
        let vc = unseen(c);

        if vb != u32::MAX && vb <= va && vb <= vc {
            (a, b, c) = (b, c, a);
        } else if vc != u32::MAX && vc <= va && vc <= vb {
            (a, b, c) = (c, a, b);
        }

        let new_index = reorder_offset;
        if remap[a as usize] == u32::MAX {
            remap[a as usize] = new_index;
        }
        reorder[reorder_offset as usize] = a;
        reorder_offset += 1;

        destination[base] = new_index;
        destination[base + 1] = b;
        destination[base + 2] = c;

        valence[a as usize] = valence[a as usize].wrapping_sub(1);
        valence[b as usize] = valence[b as usize].wrapping_sub(1);
        valence[c as usize] = valence[c as usize].wrapping_sub(1);
    }

    // fix up the two non-provoking corners of every triangle; the step pattern
    // 1, 2, 1, 2, ... visits exactly the corners at positions 1 and 2
    let mut step = 1usize;
    let mut i = 1usize;
    while i < index_count {
        let index = destination[i];
        if remap[index as usize] == u32::MAX {
            remap[index as usize] = reorder_offset;
            reorder[reorder_offset as usize] = index;
            reorder_offset += 1;
        }
        destination[i] = remap[index as usize];
        i += step;
        step ^= 3;
    }

    reorder_offset as usize
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[repr(C)]
    struct CStream {
        data: *const u8,
        size: usize,
        stride: usize,
    }

    extern "C" {
        fn meshopt_generateVertexRemap(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
        ) -> usize;
        fn meshopt_generateVertexRemapMulti(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            streams: *const CStream,
            stream_count: usize,
        ) -> usize;
        fn meshopt_remapVertexBuffer(
            destination: *mut u8,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
            remap: *const u32,
        );
        fn meshopt_remapIndexBuffer(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            remap: *const u32,
        );
        fn meshopt_filterIndexBuffer(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
            vertex_stride: usize,
        ) -> usize;
        fn meshopt_generateShadowIndexBuffer(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertices: *const u8,
            vertex_count: usize,
            vertex_size: usize,
            vertex_stride: usize,
        );
        fn meshopt_generatePositionRemap(
            destination: *mut u32,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        );
        fn meshopt_generateAdjacencyIndexBuffer(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        );
        fn meshopt_generateTessellationIndexBuffer(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
        );
        fn meshopt_generateProvokingIndexBuffer(
            destination: *mut u32,
            reorder: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
        ) -> usize;
        fn meshopt_generateVertexRemapCustom(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_positions: *const f32,
            vertex_count: usize,
            vertex_positions_stride: usize,
            callback: Option<extern "C" fn(*mut std::ffi::c_void, u32, u32) -> i32>,
            context: *mut std::ffi::c_void,
        ) -> usize;
        fn meshopt_filterIndexBufferMulti(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            streams: *const CStream,
            stream_count: usize,
        ) -> usize;
        fn meshopt_generateShadowIndexBufferMulti(
            destination: *mut u32,
            indices: *const u32,
            index_count: usize,
            vertex_count: usize,
            streams: *const CStream,
            stream_count: usize,
        );
    }

    /// C-side equality refinement: two vertices are equal only if their auxiliary
    /// byte (passed via `context`) matches. Mirrors the Rust closure below.
    extern "C" fn aux_equal(context: *mut std::ffi::c_void, a: u32, b: u32) -> i32 {
        let aux = context as *const u8;
        unsafe { (*aux.add(a as usize) == *aux.add(b as usize)) as i32 }
    }

    /// Position welding matches the reference remap and unique count, both with
    /// and without the auxiliary-byte callback that further splits vertices
    /// sharing a position.
    #[test]
    fn vertex_remap_custom_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(105);
        for _ in 0..3000 {
            let vertex_count = rng.gen_range(1usize..=200);
            let stride_floats = rng.gen_range(3usize..=6);
            let stride = stride_floats * 4;
            let positions: Vec<f32> = (0..stride_floats * vertex_count)
                .map(|_| rng.gen_range(0..4i32) as f32)
                .collect();
            let aux: Vec<u8> = (0..vertex_count).map(|_| rng.gen_range(0..3u8)).collect();
            let triangle_count = rng.gen_range(0usize..=150);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let use_callback = rng.gen_bool(0.5);

            let mut remap_got = vec![0u32; vertex_count];
            let unique_got = if use_callback {
                let cb = |a: u32, b: u32| aux[a as usize] == aux[b as usize];
                generate_vertex_remap_custom(
                    &mut remap_got,
                    Some(&indices),
                    &positions,
                    stride,
                    Some(&cb),
                )
            } else {
                generate_vertex_remap_custom(
                    &mut remap_got,
                    Some(&indices),
                    &positions,
                    stride,
                    None,
                )
            };

            let mut remap_want = vec![0u32; vertex_count];
            let unique_want = unsafe {
                let (callback, context) = if use_callback {
                    (
                        Some(aux_equal as extern "C" fn(*mut std::ffi::c_void, u32, u32) -> i32),
                        aux.as_ptr() as *mut std::ffi::c_void,
                    )
                } else {
                    (None, std::ptr::null_mut())
                };
                meshopt_generateVertexRemapCustom(
                    remap_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                    callback,
                    context,
                )
            };
            assert_eq!(unique_got, unique_want);
            assert_eq!(remap_got, remap_want);
        }
    }

    /// The multi-stream triangle filter (kept count and indices) and the
    /// multi-stream shadow buffer both match the reference when welding across
    /// several attribute streams.
    #[test]
    fn filter_and_shadow_multi_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(106);
        for _ in 0..2500 {
            let vertex_count = rng.gen_range(3usize..=200);
            let stream_count = rng.gen_range(1usize..=3);
            let sizes: Vec<usize> = (0..stream_count)
                .map(|_| rng.gen_range(1usize..=4) * 4)
                .collect();
            let strides: Vec<usize> = sizes.iter().map(|&s| s + rng.gen_range(0..2) * 4).collect();
            let buffers: Vec<Vec<u8>> = (0..stream_count)
                .map(|s| random_vertices(&mut rng, vertex_count, strides[s]))
                .collect();
            let triangle_count = rng.gen_range(1usize..=150);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let streams: Vec<Stream> = (0..stream_count)
                .map(|s| Stream {
                    data: &buffers[s],
                    size: sizes[s],
                    stride: strides[s],
                })
                .collect();
            let cstreams: Vec<CStream> = (0..stream_count)
                .map(|s| CStream {
                    data: buffers[s].as_ptr(),
                    size: sizes[s],
                    stride: strides[s],
                })
                .collect();

            let mut filt_got = vec![0u32; indices.len()];
            let n_got = filter_index_buffer_multi(&mut filt_got, &indices, vertex_count, &streams);
            let mut filt_want = vec![0u32; indices.len()];
            let n_want = unsafe {
                meshopt_filterIndexBufferMulti(
                    filt_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    cstreams.as_ptr(),
                    stream_count,
                )
            };
            assert_eq!(n_got, n_want);
            assert_eq!(filt_got[..n_got], filt_want[..n_want]);

            let mut shadow_got = vec![0u32; indices.len()];
            generate_shadow_index_buffer_multi(&mut shadow_got, &indices, vertex_count, &streams);
            let mut shadow_want = vec![0u32; indices.len()];
            unsafe {
                meshopt_generateShadowIndexBufferMulti(
                    shadow_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    cstreams.as_ptr(),
                    stream_count,
                )
            };
            assert_eq!(shadow_got, shadow_want);
        }
    }

    /// Random vertices with deliberate duplicates so welding is exercised.
    fn random_vertices(rng: &mut ChaCha8Rng, vertex_count: usize, vertex_size: usize) -> Vec<u8> {
        let mut data = vec![0u8; vertex_count * vertex_size];
        for v in 0..vertex_count {
            if v > 0 && rng.gen_bool(0.35) {
                let source = rng.gen_range(0..v);
                data.copy_within(
                    source * vertex_size..source * vertex_size + vertex_size,
                    v * vertex_size,
                );
            } else {
                for b in &mut data[v * vertex_size..v * vertex_size + vertex_size] {
                    *b = rng.gen_range(0..4u8);
                }
            }
        }
        data
    }

    /// Random triangle corners, each drawn uniformly from the vertex range.
    fn random_indices(
        rng: &mut ChaCha8Rng,
        vertex_count: usize,
        triangle_count: usize,
    ) -> Vec<u32> {
        (0..triangle_count * 3)
            .map(|_| rng.gen_range(0..vertex_count) as u32)
            .collect()
    }

    /// Attribute-byte vertex welding matches the reference remap and unique
    /// count, and remapping the vertex and index buffers through it matches the
    /// reference output.
    #[test]
    fn vertex_remap_and_buffers_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(100);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(1usize..=200);
            let vertex_size = rng.gen_range(1usize..=16) * 4;
            let vertices = random_vertices(&mut rng, vertex_count, vertex_size);
            let triangle_count = rng.gen_range(0usize..=200);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let mut remap_got = vec![0u32; vertex_count];
            let unique_got =
                generate_vertex_remap(&mut remap_got, Some(&indices), &vertices, vertex_size);
            let mut remap_want = vec![0u32; vertex_count];
            let unique_want = unsafe {
                meshopt_generateVertexRemap(
                    remap_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                )
            };
            assert_eq!(unique_got, unique_want);
            assert_eq!(remap_got, remap_want);

            let mut vb_got = vec![0u8; vertex_count * vertex_size];
            remap_vertex_buffer(&mut vb_got, &vertices, vertex_size, &remap_got);
            let mut vb_want = vec![0u8; vertex_count * vertex_size];
            unsafe {
                meshopt_remapVertexBuffer(
                    vb_want.as_mut_ptr(),
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                    remap_want.as_ptr(),
                )
            };
            assert_eq!(
                vb_got[..unique_got * vertex_size],
                vb_want[..unique_want * vertex_size]
            );

            let mut ib_got = vec![0u32; indices.len()];
            remap_index_buffer(&mut ib_got, Some(&indices), &remap_got);
            let mut ib_want = vec![0u32; indices.len()];
            unsafe {
                meshopt_remapIndexBuffer(
                    ib_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    remap_want.as_ptr(),
                )
            };
            assert_eq!(ib_got, ib_want);
        }
    }

    /// Multi-stream vertex welding matches the reference remap and unique count
    /// when a vertex must be equal across every attribute stream.
    #[test]
    fn vertex_remap_multi_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(101);
        for _ in 0..3000 {
            let vertex_count = rng.gen_range(1usize..=200);
            let stream_count = rng.gen_range(1usize..=4);
            let sizes: Vec<usize> = (0..stream_count)
                .map(|_| rng.gen_range(1usize..=4) * 4)
                .collect();
            let strides: Vec<usize> = sizes.iter().map(|&s| s + rng.gen_range(0..2) * 4).collect();
            let buffers: Vec<Vec<u8>> = (0..stream_count)
                .map(|s| random_vertices(&mut rng, vertex_count, strides[s]))
                .collect();

            let triangle_count = rng.gen_range(0usize..=150);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let streams: Vec<Stream> = (0..stream_count)
                .map(|s| Stream {
                    data: &buffers[s],
                    size: sizes[s],
                    stride: strides[s],
                })
                .collect();
            let mut remap_got = vec![0u32; vertex_count];
            let unique_got = generate_vertex_remap_multi(&mut remap_got, Some(&indices), &streams);

            let cstreams: Vec<CStream> = (0..stream_count)
                .map(|s| CStream {
                    data: buffers[s].as_ptr(),
                    size: sizes[s],
                    stride: strides[s],
                })
                .collect();
            let mut remap_want = vec![0u32; vertex_count];
            let unique_want = unsafe {
                meshopt_generateVertexRemapMulti(
                    remap_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                    cstreams.as_ptr(),
                    stream_count,
                )
            };
            assert_eq!(unique_got, unique_want);
            assert_eq!(remap_got, remap_want);
        }
    }

    /// The single-stream triangle filter (kept count and indices) and the
    /// shadow buffer both match the reference.
    #[test]
    fn filter_and_shadow_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(102);
        for _ in 0..3000 {
            let vertex_count = rng.gen_range(3usize..=200);
            let vertex_size = rng.gen_range(1usize..=8) * 4;
            let vertex_stride = vertex_size + rng.gen_range(0..2) * 4;
            let vertices = random_vertices(&mut rng, vertex_count, vertex_stride);
            let triangle_count = rng.gen_range(1usize..=200);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let mut filt_got = vec![0u32; indices.len()];
            let n_got = filter_index_buffer(
                &mut filt_got,
                &indices,
                &vertices,
                vertex_count,
                vertex_size,
                vertex_stride,
            );
            let mut filt_want = vec![0u32; indices.len()];
            let n_want = unsafe {
                meshopt_filterIndexBuffer(
                    filt_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                    vertex_stride,
                )
            };
            assert_eq!(n_got, n_want);
            assert_eq!(filt_got[..n_got], filt_want[..n_want]);

            let mut shadow_got = vec![0u32; indices.len()];
            generate_shadow_index_buffer(
                &mut shadow_got,
                &indices,
                &vertices,
                vertex_count,
                vertex_size,
                vertex_stride,
            );
            let mut shadow_want = vec![0u32; indices.len()];
            unsafe {
                meshopt_generateShadowIndexBuffer(
                    shadow_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertices.as_ptr(),
                    vertex_count,
                    vertex_size,
                    vertex_stride,
                )
            };
            assert_eq!(shadow_got, shadow_want);
        }
    }

    /// The position weld remap, the adjacency buffer (6 indices per triangle),
    /// and the tessellation buffer (12 indices per triangle) all match the
    /// reference.
    #[test]
    fn position_adjacency_tessellation_match_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(103);
        for _ in 0..3000 {
            let vertex_count = rng.gen_range(3usize..=200);
            let stride_floats = rng.gen_range(3usize..=6);
            let stride = stride_floats * 4;
            // small integer-valued positions so welds happen
            let positions: Vec<f32> = (0..stride_floats * vertex_count)
                .map(|_| rng.gen_range(0..4i32) as f32)
                .collect();
            let triangle_count = rng.gen_range(1usize..=150);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);

            let mut pos_got = vec![0u32; vertex_count];
            generate_position_remap(&mut pos_got, &positions, vertex_count, stride);
            let mut pos_want = vec![0u32; vertex_count];
            unsafe {
                meshopt_generatePositionRemap(
                    pos_want.as_mut_ptr(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_eq!(pos_got, pos_want);

            let mut adj_got = vec![0u32; indices.len() * 2];
            generate_adjacency_index_buffer(
                &mut adj_got,
                &indices,
                &positions,
                vertex_count,
                stride,
            );
            let mut adj_want = vec![0u32; indices.len() * 2];
            unsafe {
                meshopt_generateAdjacencyIndexBuffer(
                    adj_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_eq!(adj_got, adj_want);

            let mut tess_got = vec![0u32; indices.len() * 4];
            generate_tessellation_index_buffer(
                &mut tess_got,
                &indices,
                &positions,
                vertex_count,
                stride,
            );
            let mut tess_want = vec![0u32; indices.len() * 4];
            unsafe {
                meshopt_generateTessellationIndexBuffer(
                    tess_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    positions.as_ptr(),
                    vertex_count,
                    stride,
                )
            };
            assert_eq!(tess_got, tess_want);
        }
    }

    /// The provoking-vertex rewrite matches the reference index buffer, reorder
    /// table, and new vertex count.
    #[test]
    fn provoking_index_buffer_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(104);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(3usize..=200);
            let triangle_count = rng.gen_range(1usize..=200);
            let indices = random_indices(&mut rng, vertex_count, triangle_count);
            let reorder_cap = vertex_count + indices.len() / 3;

            let mut dst_got = vec![0u32; indices.len()];
            let mut reorder_got = vec![0u32; reorder_cap];
            let n_got = generate_provoking_index_buffer(
                &mut dst_got,
                &mut reorder_got,
                &indices,
                vertex_count,
            );

            let mut dst_want = vec![0u32; indices.len()];
            let mut reorder_want = vec![0u32; reorder_cap];
            let n_want = unsafe {
                meshopt_generateProvokingIndexBuffer(
                    dst_want.as_mut_ptr(),
                    reorder_want.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    vertex_count,
                )
            };

            assert_eq!(n_got, n_want);
            assert_eq!(dst_got, dst_want);
            assert_eq!(reorder_got[..n_got], reorder_want[..n_want]);
        }
    }
}
