//! Opacity micromap generation: per-triangle subdivision level selection,
//! rasterization of opacity state by sampling an alpha texture, and compaction
//! of the resulting micromap data with deduplication.
//!
//! Micro triangles are visited in the "bird" subdivision order, recursively
//! splitting each triangle into four. Deduplication hashes the quantized
//! triangle UVs and level with MurmurHash2 in an open-addressed table.

/// An alpha texture sampled during rasterization.
pub struct Texture<'a> {
    /// The alpha channel of the first pixel.
    pub data: &'a [u8],
    /// Bytes between consecutive pixels.
    pub stride: usize,
    /// Bytes between consecutive rows.
    pub pitch: usize,
    /// Texture width in pixels.
    pub width: u32,
    /// Texture height in pixels.
    pub height: u32,
}

/// Texture size and subdivision controls for [`opacity_map_measure`].
pub struct MeasureOptions {
    /// Texture width in pixels.
    pub texture_width: u32,
    /// Texture height in pixels.
    pub texture_height: u32,
    /// Maximum subdivision level (0..=12).
    pub max_level: i32,
    /// When positive, adaptively targets micro triangles of about this texel
    /// edge length; 0 uses `max_level` everywhere.
    pub target_edge: f32,
}

/// Number of bytes a micromap entry occupies at a subdivision level.
///
/// Each micro triangle takes 1 bit (2-state) or 2 bits (4-state), and there are
/// `4.pow(level)` of them, rounded up to whole bytes.
fn level_size(level: i32, states: i32) -> usize {
    (((1usize << (level * 2)) * (states as usize >> 1)) + 7) >> 3
}

/// Samples the texture's alpha at `(u, v)` with wrapping and bilinear filtering,
/// returning a value in `[0, 1]`.
fn sample_texture(texture: &Texture, mut u: f32, mut v: f32) -> f32 {
    // wrap only when outside [0, 1], since floor is expensive
    u = if (u - 0.5).abs() > 0.5 {
        u - u.floor()
    } else {
        u
    };
    v = if (v - 0.5).abs() > 0.5 {
        v - v.floor()
    } else {
        v
    };

    let width_fixed = texture.width as f32 * 256.0;
    let height_fixed = texture.height as f32 * 256.0;

    // 16.8 fixed point with texel centers on the integer grid
    let mut uf = (u * width_fixed - 127.5) as i32;
    let mut vf = (v * height_fixed - 127.5) as i32;
    uf = uf.max(0);
    vf = vf.max(0);

    let x = uf >> 8;
    let y = vf >> 8;
    let rx = uf & 255;
    let ry = vf & 255;

    if x as u32 >= texture.width || y as u32 >= texture.height {
        return 0.0;
    }

    let offset = y as usize * texture.pitch + x as usize * texture.stride;
    let offset_x = if x + 1 < texture.width as i32 {
        texture.stride
    } else {
        0
    };
    let offset_y = if y + 1 < texture.height as i32 {
        texture.pitch
    } else {
        0
    };

    let a00 = texture.data[offset] as i32;
    let a10 = texture.data[offset + offset_x] as i32;
    let a01 = texture.data[offset + offset_y] as i32;
    let a11 = texture.data[offset + offset_x + offset_y] as i32;

    // bilinear interpolation in integer space, result is 8.16 fixed point
    let ax0 = a00 * 256 + (a10 - a00) * rx;
    let ax1 = a01 * 256 + (a11 - a01) * rx;
    let axy = ax0 * 256 + (ax1 - ax0) * ry;

    axy as f32 * (1.0 / (255.0 * 65536.0))
}

/// Hashes four bytes at a time with the MurmurHash2 mixing step (trailing bytes
/// ignored, which never occurs here since keys are whole words).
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

/// Smallest power of two at least `count + count / 4` (about 80 percent load).
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

/// Open-addressed lookup returning the bucket for `key`: a matching entry or the
/// first empty slot, by quadratic probing.
fn hash_lookup(
    table: &[u32],
    hash: impl Fn(u32) -> u32,
    equal: impl Fn(u32, u32) -> bool,
    key: u32,
) -> usize {
    let hashmod = table.len() - 1;
    let mut bucket = hash(key) as usize & hashmod;

    for probe in 0..=hashmod {
        let entry = table[bucket];
        if entry == u32::MAX || equal(entry, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full");
}

/// Quantizes a texture coordinate to quarter-texel fixed point for dedup keys.
fn quantize_subpixel(v: f32, size: u32) -> i32 {
    (v * (size as i32 * 4) as f32 + if v >= 0.0 { 0.5 } else { -0.5 }) as i32
}

/// A triangle's quantized UVs and chosen level, the dedup key for measurement.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct TriangleKey {
    uvs: [i32; 6],
    level: i32,
}

/// Hashes a triangle key from its level and quantized UV bytes.
fn triangle_key_hash(key: &TriangleKey) -> u32 {
    let mut bytes = [0u8; 24];
    for (i, &uv) in key.uvs.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&uv.to_le_bytes());
    }
    hash_update4(key.level as u32, &bytes)
}

/// Samples `edgeres` evenly spaced points along an edge and packs the
/// opaque/transparent bit mask in the low bits and the opaque count in bits
/// 16 and up.
fn rasterize_edge(u0: f32, v0: f32, u1: f32, v1: f32, edgeres: i32, texture: &Texture) -> i32 {
    let edge_step = 1.0 / (edgeres + 1) as f32;
    let ud = (u1 - u0) * edge_step;
    let vd = (v1 - v0) * edge_step;

    let mut u = u0;
    let mut v = v0;
    let mut mask = 0i32;
    let mut count = 0i32;

    for i in 0..edgeres {
        u += ud;
        v += vd;
        let alpha = sample_texture(texture, u, v);
        mask |= ((alpha >= 0.5) as i32) << i;
        count += (alpha >= 0.5) as i32;
    }

    mask | (count << 16)
}

/// Writes the opacity state of one micro triangle from its corner and center
/// alpha values, optionally refined by edge samples.
///
/// `corners` are the three corner alphas, `center` the center alpha, and `edges`
/// the three edge sample masks.
fn rasterize_opacity_leaf(
    result: &mut [u8],
    index: usize,
    corners: [f32; 3],
    center: f32,
    edges: [i32; 3],
    edgeres: i32,
    states: i32,
) {
    let [a0, a1, a2] = corners;
    let ac = center;
    let [e0, e1, e2] = edges;

    // coverage estimator trained to minimize error
    let mut coverage = (a0 + a1 + a2) * 0.12 + ac * 0.64;
    if edgeres != 0 {
        let edge_scale = 1.0 / edgeres as f32;
        coverage = ac * 0.22
            + ((e0 >> 16) + (e1 >> 16) + (e2 >> 16)) as f32 * edge_scale * 0.23
            + (a0 + a1 + a2) * 0.03;
    }

    if states == 2 {
        result[index / 8] |= ((coverage >= 0.5) as u8) << (index % 8);
        return;
    }

    let transparent = ((a0 < 0.5) & (a1 < 0.5) & (a2 < 0.5) & (ac < 0.5)) as i32;
    let opaque = ((a0 > 0.5) & (a1 > 0.5) & (a2 > 0.5) & (ac > 0.5)) as i32;

    let unknown = 2 + (coverage >= 0.5) as i32;
    let mut state = if (transparent | opaque) != 0 {
        opaque
    } else {
        unknown
    };

    if edgeres != 0 && (transparent | opaque) != 0 {
        let expected = if opaque != 0 { (1 << edgeres) - 1 } else { 0 };
        let edges_ok = (((e0 & 0xffff) == expected)
            & ((e1 & 0xffff) == expected)
            & ((e2 & 0xffff) == expected)) as i32;
        state = if edges_ok != 0 { state } else { unknown };
    }

    result[index / 4] |= (state << ((index % 4) * 2)) as u8;
}

/// Level-1 fast-path tables. `FAST_EDGES` lists the nine sub-edges (six outer,
/// then three inner) as index pairs into the six sample points. Each
/// `FAST_TRIANGLES` row is one sub triangle: three sample-point indices followed
/// by three `FAST_EDGES` indices, in winding order.
const FAST_EDGES: [[usize; 2]; 9] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 0],
    [5, 1],
    [1, 3],
    [3, 5],
];
const FAST_TRIANGLES: [[usize; 6]; 4] = [
    [0, 1, 5, 0, 6, 5],
    [5, 3, 1, 8, 7, 6],
    [1, 2, 3, 1, 2, 7],
    [3, 5, 4, 8, 4, 3],
];

/// Level-1 rasterization that reuses edge samples across the four sub triangles
/// to reduce sampling.
fn rasterize_opacity_level1(
    result: &mut [u8],
    index: usize,
    edgeres: i32,
    corners: [[f32; 3]; 3],
    texture: &Texture,
    states: i32,
) {
    let [c0, c1, c2] = corners;
    let mut c01 = [(c0[0] + c1[0]) / 2.0, (c0[1] + c1[1]) / 2.0, 0.0];
    let mut c12 = [(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0, 0.0];
    let mut c20 = [(c2[0] + c0[0]) / 2.0, (c2[1] + c0[1]) / 2.0, 0.0];
    c01[2] = sample_texture(texture, c01[0], c01[1]);
    c12[2] = sample_texture(texture, c12[0], c12[1]);
    c20[2] = sample_texture(texture, c20[0], c20[1]);

    let points = [c0, c01, c1, c12, c2, c20];

    let mut edge_masks = [0i32; 9];
    if edgeres > 0 {
        for (mask, edge) in edge_masks.iter_mut().zip(FAST_EDGES) {
            let p0 = points[edge[0]];
            let p1 = points[edge[1]];
            *mask = rasterize_edge(p0[0], p0[1], p1[0], p1[1], edgeres, texture);
        }
    }

    for (i, tri) in FAST_TRIANGLES.iter().enumerate() {
        let p0 = points[tri[0]];
        let p1 = points[tri[1]];
        let p2 = points[tri[2]];

        let uc = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        let vc = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        let ac = sample_texture(texture, uc, vc);

        rasterize_opacity_leaf(
            result,
            index * 4 + i,
            [p0[2], p1[2], p2[2]],
            ac,
            [edge_masks[tri[3]], edge_masks[tri[4]], edge_masks[tri[5]]],
            edgeres,
            states,
        );
    }
}

/// Recursively rasterizes the opacity of a triangle, passing corner alphas down
/// to avoid resampling.
fn rasterize_opacity(
    result: &mut [u8],
    index: usize,
    level: i32,
    edgeres: i32,
    corners: [[f32; 3]; 3],
    texture: &Texture,
    states: i32,
) {
    let [c0, c1, c2] = corners;
    if level == 0 {
        let uc = (c0[0] + c1[0] + c2[0]) * (1.0 / 3.0);
        let vc = (c0[1] + c1[1] + c2[1]) * (1.0 / 3.0);
        let ac = sample_texture(texture, uc, vc);

        let (mut e0, mut e1, mut e2) = (0, 0, 0);
        if edgeres > 0 {
            e0 = rasterize_edge(c0[0], c0[1], c1[0], c1[1], edgeres, texture);
            e1 = rasterize_edge(c1[0], c1[1], c2[0], c2[1], edgeres, texture);
            e2 = rasterize_edge(c2[0], c2[1], c0[0], c0[1], edgeres, texture);
        }

        rasterize_opacity_leaf(
            result,
            index,
            [c0[2], c1[2], c2[2]],
            ac,
            [e0, e1, e2],
            edgeres,
            states,
        );
        return;
    }

    if level == 1 && edgeres > 0 {
        rasterize_opacity_level1(result, index, edgeres, [c0, c1, c2], texture, states);
        return;
    }

    let mut c01 = [(c0[0] + c1[0]) / 2.0, (c0[1] + c1[1]) / 2.0, 0.0];
    let mut c12 = [(c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0, 0.0];
    let mut c20 = [(c2[0] + c0[0]) / 2.0, (c2[1] + c0[1]) / 2.0, 0.0];
    c01[2] = sample_texture(texture, c01[0], c01[1]);
    c12[2] = sample_texture(texture, c12[0], c12[1]);
    c20[2] = sample_texture(texture, c20[0], c20[1]);

    // triangles 1 and 3 have flipped winding (1 is also upside down)
    rasterize_opacity(
        result,
        index * 4,
        level - 1,
        edgeres,
        [c0, c01, c20],
        texture,
        states,
    );
    rasterize_opacity(
        result,
        index * 4 + 1,
        level - 1,
        edgeres,
        [c20, c12, c01],
        texture,
        states,
    );
    rasterize_opacity(
        result,
        index * 4 + 2,
        level - 1,
        edgeres,
        [c01, c1, c12],
        texture,
        states,
    );
    rasterize_opacity(
        result,
        index * 4 + 3,
        level - 1,
        edgeres,
        [c12, c20, c2],
        texture,
        states,
    );
}

/// Returns a negative special index when every micro triangle in an entry has
/// the same state, or 0 when the entry must be stored explicitly.
fn special_index(data: &[u8], level: i32, states: i32) -> i32 {
    let first = (data[0] & if states == 2 { 1 } else { 3 }) as i32;
    let special = -(1 + first);

    if level == 0 {
        return special;
    }

    if level == 1 && states == 2 {
        // a single partially filled byte
        return if (data[0] & 15) as i32 == ((-first) & 15) {
            special
        } else {
            0
        };
    }

    let expected = (first * if states == 2 { 0xff } else { 0x55 }) as u8;
    let size = level_size(level, states);
    for &byte in &data[..size] {
        if byte != expected {
            return 0;
        }
    }

    special
}

/// Computes a subdivision level for each triangle and deduplicates triangles
/// that rasterize to identical UVs.
///
/// `levels` and `sources` receive one entry per unique micromap (up to one per
/// triangle): `levels[k]` is the level and `sources[k]` the triangle to
/// rasterize. `omm_indices` receives, per input triangle, the index of its
/// micromap entry. `indices` is the triangle list and `vertex_uvs` holds texture
/// coordinates with a stride of `vertex_uvs_stride` bytes. Returns the number of
/// unique entries.
pub fn opacity_map_measure(
    levels: &mut [u8],
    sources: &mut [u32],
    omm_indices: &mut [i32],
    indices: &[u32],
    vertex_uvs: &[f32],
    vertex_uvs_stride: usize,
    options: &MeasureOptions,
) -> usize {
    debug_assert!(indices.len().is_multiple_of(3));
    debug_assert!((0..=12).contains(&options.max_level));

    let stride_float = vertex_uvs_stride / std::mem::size_of::<f32>();
    let texture_area = options.texture_width as f32 * options.texture_height as f32;

    let mut table = vec![u32::MAX; hash_buckets(indices.len() / 3)];
    let mut triangles = vec![TriangleKey::default(); indices.len() / 3];
    let mut result = 0usize;

    for (face, corners) in indices.chunks_exact(3).enumerate() {
        let uv = |vertex: u32| -> [f32; 2] {
            let base = vertex as usize * stride_float;
            [vertex_uvs[base], vertex_uvs[base + 1]]
        };
        let [u0, v0] = uv(corners[0]);
        let [u1, v1] = uv(corners[1]);
        let [u2, v2] = uv(corners[2]);

        let mut level = options.max_level;
        if options.target_edge > 0.0 {
            let uv_area =
                ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)).abs() * 0.5 * texture_area;
            let ratio = uv_area.sqrt() / options.target_edge;
            let level_f = (if ratio > 1.0 { ratio } else { 1.0 }).log2();
            level = (level_f + 0.5) as i32;
            level = level.max(0).min(options.max_level);
        }

        let key = TriangleKey {
            uvs: [
                quantize_subpixel(u0, options.texture_width),
                quantize_subpixel(v0, options.texture_height),
                quantize_subpixel(u1, options.texture_width),
                quantize_subpixel(v1, options.texture_height),
                quantize_subpixel(u2, options.texture_width),
                quantize_subpixel(v2, options.texture_height),
            ],
            level,
        };
        // write speculatively so the hasher can compare against it
        triangles[result] = key;

        let bucket = hash_lookup(
            &table,
            |index| triangle_key_hash(&triangles[index as usize]),
            |lhs, rhs| triangles[lhs as usize] == triangles[rhs as usize],
            result as u32,
        );

        if table[bucket] == u32::MAX {
            table[bucket] = result as u32;
            levels[result] = level as u8;
            sources[result] = face as u32;
            result += 1;
        }

        omm_indices[face] = table[bucket] as i32;
    }

    result
}

/// Bytes a micromap entry needs at a subdivision level (0..=12) for a 2- or
/// 4-state format.
pub fn opacity_map_entry_size(level: i32, states: i32) -> usize {
    debug_assert!((0..=12).contains(&level));
    debug_assert!(states == 2 || states == 4);
    level_size(level, states)
}

/// Rasterizes the opacity state of one triangle by sampling an alpha texture.
///
/// `result` receives the micromap entry (zeroed first) and must be at least
/// [`opacity_map_entry_size`] bytes. `level` is the subdivision level (0..=12)
/// and `states` is 2 or 4. `uv0`, `uv1`, `uv2` are the corner texture
/// coordinates; the corner order matters.
pub fn opacity_map_rasterize(
    result: &mut [u8],
    level: i32,
    states: i32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    texture: &Texture,
) {
    debug_assert!((0..=12).contains(&level));
    debug_assert!(states == 2 || states == 4);
    debug_assert!((1..=4).contains(&texture.stride));

    result[..level_size(level, states)].fill(0);

    let texture_area = texture.width as f32 * texture.height as f32;
    let uv_area = ((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]))
        .abs()
        * 0.5
        * texture_area;
    let uv_edge = uv_area.sqrt() / (1i32 << level) as f32;

    // target about 2px between edge samples for equilateral micro triangles
    let edgeres = ((uv_edge * 0.75) as i32).clamp(0, 7);

    let c0 = [uv0[0], uv0[1], sample_texture(texture, uv0[0], uv0[1])];
    let c1 = [uv1[0], uv1[1], sample_texture(texture, uv1[0], uv1[1])];
    let c2 = [uv2[0], uv2[1], sample_texture(texture, uv2[0], uv2[1])];

    rasterize_opacity(result, 0, level, edgeres, [c0, c1, c2], texture, states);
}

/// Compacts and deduplicates micromap data, replacing uniform entries with
/// special indices.
///
/// `data` holds all entries back to back; `levels` and `offsets` describe each
/// of the `omm_count` entries and are updated in place to the compacted layout.
/// `omm_indices` (one per triangle) is rewritten to new indices or special
/// indices (-4..=-1). Returns the number of entries after compaction.
pub fn opacity_map_compact(
    data: &mut [u8],
    levels: &mut [u8],
    offsets: &mut [u32],
    omm_count: usize,
    omm_indices: &mut [i32],
    triangle_count: usize,
    states: i32,
) -> usize {
    debug_assert!(states == 2 || states == 4);

    let data_old = data.to_vec();
    let mut table = vec![u32::MAX; hash_buckets(omm_count)];
    let mut remap = vec![0i32; omm_count];

    let mut next = 0usize;
    let mut offset = 0usize;

    for i in 0..omm_count {
        let level = levels[i] as i32;
        let old_offset = offsets[i] as usize;
        let size = level_size(level, states);

        // collapse uniform entries to a special index
        let special = special_index(&data_old[old_offset..], level, states);
        if special < 0 {
            remap[i] = special;
            continue;
        }

        // write speculatively so the hasher can compare against it
        data[offset..offset + size].copy_from_slice(&data_old[old_offset..old_offset + size]);
        offsets[next] = offset as u32;
        levels[next] = level as u8;

        let bucket = hash_lookup(
            &table,
            |index| entry_hash(&*data, &*offsets, &*levels, states, index),
            |lhs, rhs| entry_equal(&*data, &*offsets, &*levels, states, lhs, rhs),
            next as u32,
        );

        if table[bucket] == u32::MAX {
            table[bucket] = next as u32;
            next += 1;
            offset += size;
        }

        remap[i] = table[bucket] as i32;
    }

    for omm_index in &mut omm_indices[..triangle_count] {
        if *omm_index >= 0 {
            *omm_index = remap[*omm_index as usize];
        }
    }

    next
}

/// Hashes a compacted micromap entry from its level and data bytes.
fn entry_hash(data: &[u8], offsets: &[u32], levels: &[u8], states: i32, index: u32) -> u32 {
    let index = index as usize;
    let offset = offsets[index] as usize;
    let size = level_size(levels[index] as i32, states);
    let key = &data[offset..offset + size];

    let mut h = levels[index] as u32;
    if size < 4 {
        h ^= key[0] as u32 | ((key[size - 1] as u32) << 8);
    } else {
        h = hash_update4(h, key);
    }

    // MurmurHash2 finalizer
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h
}

/// Compares two compacted micromap entries for equality.
fn entry_equal(
    data: &[u8],
    offsets: &[u32],
    levels: &[u8],
    states: i32,
    lhs: u32,
    rhs: u32,
) -> bool {
    let lhs = lhs as usize;
    let rhs = rhs as usize;
    let size = level_size(levels[lhs] as i32, states);
    levels[lhs] == levels[rhs]
        && data[offsets[lhs] as usize..offsets[lhs] as usize + size]
            == data[offsets[rhs] as usize..offsets[rhs] as usize + size]
}

#[cfg(all(test, any(feature = "oracle", feature = "oracle-simd")))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::test_oracle::lock;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        fn meshopt_opacityMapMeasure(
            levels: *mut u8,
            sources: *mut u32,
            omm_indices: *mut i32,
            indices: *const u32,
            index_count: usize,
            vertex_uvs: *const f32,
            vertex_count: usize,
            vertex_uvs_stride: usize,
            texture_width: u32,
            texture_height: u32,
            max_level: i32,
            target_edge: f32,
        ) -> usize;
        fn meshopt_opacityMapEntrySize(level: i32, states: i32) -> usize;
        fn meshopt_opacityMapRasterize(
            result: *mut u8,
            level: i32,
            states: i32,
            uv0: *const f32,
            uv1: *const f32,
            uv2: *const f32,
            texture_data: *const u8,
            texture_stride: usize,
            texture_pitch: usize,
            texture_width: u32,
            texture_height: u32,
        );
        fn meshopt_opacityMapCompact(
            data: *mut u8,
            data_size: usize,
            levels: *mut u8,
            offsets: *mut u32,
            omm_count: usize,
            omm_indices: *mut i32,
            triangle_count: usize,
            states: i32,
        ) -> usize;
    }

    /// Builds a random alpha texture with random dimensions, stride, and row
    /// padding, returning its bytes, stride, pitch, width, and height.
    fn random_texture(rng: &mut ChaCha8Rng) -> (Vec<u8>, usize, usize, u32, u32) {
        let width = rng.gen_range(1u32..=64);
        let height = rng.gen_range(1u32..=64);
        let stride = rng.gen_range(1usize..=4);
        let pitch = stride * width as usize + rng.gen_range(0..2) * stride;
        let mut data = vec![0u8; pitch * height as usize];
        for b in &mut data {
            *b = rng.gen();
        }
        (data, stride, pitch, width, height)
    }

    /// Checks `opacity_map_entry_size` against the C reference for every level
    /// and both state counts.
    #[test]
    fn entry_size_matches_oracle() {
        let _guard = lock();
        for level in 0..=12 {
            for &states in &[2, 4] {
                assert_eq!(opacity_map_entry_size(level, states), unsafe {
                    meshopt_opacityMapEntrySize(level, states)
                });
            }
        }
    }

    /// Checks `opacity_map_rasterize` against the C reference over random
    /// textures, levels, states, and triangle UVs, comparing the packed entries.
    #[test]
    fn rasterize_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(150);
        for _ in 0..6000 {
            let (tex, stride, pitch, width, height) = random_texture(&mut rng);
            let level = rng.gen_range(0i32..=8);
            let states = if rng.gen_bool(0.5) { 2 } else { 4 };
            let uv0 = [rng.gen_range(-0.5f32..1.5), rng.gen_range(-0.5f32..1.5)];
            let uv1 = [rng.gen_range(-0.5f32..1.5), rng.gen_range(-0.5f32..1.5)];
            let uv2 = [rng.gen_range(-0.5f32..1.5), rng.gen_range(-0.5f32..1.5)];

            let size = opacity_map_entry_size(level, states);
            let mut got = vec![0u8; size];
            let texture = Texture {
                data: &tex,
                stride,
                pitch,
                width,
                height,
            };
            opacity_map_rasterize(&mut got, level, states, uv0, uv1, uv2, &texture);

            let mut want = vec![0u8; size];
            unsafe {
                meshopt_opacityMapRasterize(
                    want.as_mut_ptr(),
                    level,
                    states,
                    uv0.as_ptr(),
                    uv1.as_ptr(),
                    uv2.as_ptr(),
                    tex.as_ptr(),
                    stride,
                    pitch,
                    width,
                    height,
                )
            };
            assert_eq!(got, want);
        }
    }

    /// Checks `opacity_map_measure` against the C reference over random meshes,
    /// texture sizes, level caps, and target edge lengths, comparing the levels,
    /// sources, and per-triangle entry indices.
    #[test]
    fn measure_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(151);
        for _ in 0..4000 {
            let vertex_count = rng.gen_range(3usize..=100);
            let uvs: Vec<f32> = (0..vertex_count * 2)
                .map(|_| rng.gen_range(-1.0f32..2.0))
                .collect();
            let triangle_count = rng.gen_range(1usize..=100);
            let indices: Vec<u32> = (0..triangle_count * 3)
                .map(|_| rng.gen_range(0..vertex_count) as u32)
                .collect();
            let width = rng.gen_range(1u32..=256);
            let height = rng.gen_range(1u32..=256);
            let max_level = rng.gen_range(0i32..=12);
            let target_edge = if rng.gen_bool(0.5) {
                0.0
            } else {
                rng.gen_range(0.5f32..16.0)
            };

            let options = MeasureOptions {
                texture_width: width,
                texture_height: height,
                max_level,
                target_edge,
            };
            let mut gl = vec![0u8; triangle_count];
            let mut gs = vec![0u32; triangle_count];
            let mut gi = vec![0i32; triangle_count];
            let gn = opacity_map_measure(&mut gl, &mut gs, &mut gi, &indices, &uvs, 8, &options);

            let mut wl = vec![0u8; triangle_count];
            let mut ws = vec![0u32; triangle_count];
            let mut wi = vec![0i32; triangle_count];
            let wn = unsafe {
                meshopt_opacityMapMeasure(
                    wl.as_mut_ptr(),
                    ws.as_mut_ptr(),
                    wi.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    uvs.as_ptr(),
                    vertex_count,
                    8,
                    width,
                    height,
                    max_level,
                    target_edge,
                )
            };

            assert_eq!(gn, wn);
            assert_eq!(gl[..gn], wl[..wn]);
            assert_eq!(gs[..gn], ws[..wn]);
            assert_eq!(gi, wi);
        }
    }

    /// Checks `opacity_map_compact` against the C reference over rasterized
    /// micromap sets, comparing the entry count, remapped indices, levels,
    /// offsets, and compacted data region.
    #[test]
    fn compact_matches_oracle() {
        let _guard = lock();
        let mut rng = ChaCha8Rng::seed_from_u64(152);
        for _ in 0..2000 {
            let (tex, stride, pitch, width, height) = random_texture(&mut rng);
            let states = if rng.gen_bool(0.5) { 2 } else { 4 };
            let omm_count = rng.gen_range(1usize..=40);

            // rasterize a set of micromaps to build realistic compact input
            let mut levels = vec![0u8; omm_count];
            let mut offsets = vec![0u32; omm_count];
            let mut data = Vec::new();
            for entry in 0..omm_count {
                let level = rng.gen_range(0i32..=4);
                levels[entry] = level as u8;
                offsets[entry] = data.len() as u32;
                let size = opacity_map_entry_size(level, states);
                let mut buf = vec![0u8; size];
                let texture = Texture {
                    data: &tex,
                    stride,
                    pitch,
                    width,
                    height,
                };
                let uv0 = [rng.gen_range(0.0f32..1.0), rng.gen_range(0.0f32..1.0)];
                let uv1 = [rng.gen_range(0.0f32..1.0), rng.gen_range(0.0f32..1.0)];
                let uv2 = [rng.gen_range(0.0f32..1.0), rng.gen_range(0.0f32..1.0)];
                opacity_map_rasterize(&mut buf, level, states, uv0, uv1, uv2, &texture);
                data.extend_from_slice(&buf);
            }

            let triangle_count = rng.gen_range(1usize..=80);
            let omm_indices: Vec<i32> = (0..triangle_count)
                .map(|_| {
                    if rng.gen_bool(0.2) {
                        -(rng.gen_range(1..=4))
                    } else {
                        rng.gen_range(0..omm_count as i32)
                    }
                })
                .collect();

            let mut gd = data.clone();
            let mut gl = levels.clone();
            let mut go = offsets.clone();
            let mut gi = omm_indices.clone();
            let gn = opacity_map_compact(
                &mut gd,
                &mut gl,
                &mut go,
                omm_count,
                &mut gi,
                triangle_count,
                states,
            );

            let mut wd = data.clone();
            let mut wl = levels.clone();
            let mut wo = offsets.clone();
            let mut wi = omm_indices.clone();
            let wn = unsafe {
                meshopt_opacityMapCompact(
                    wd.as_mut_ptr(),
                    wd.len(),
                    wl.as_mut_ptr(),
                    wo.as_mut_ptr(),
                    omm_count,
                    wi.as_mut_ptr(),
                    triangle_count,
                    states,
                )
            };

            assert_eq!(gn, wn);
            assert_eq!(gi, wi);
            assert_eq!(gl[..gn], wl[..wn]);
            assert_eq!(go[..gn], wo[..wn]);
            // compacted data region must match up to the used length
            let used: usize = (0..gn)
                .map(|k| opacity_map_entry_size(gl[k] as i32, states))
                .sum();
            assert_eq!(gd[..used], wd[..used]);
        }
    }
}
