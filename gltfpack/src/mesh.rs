//! Geometry processing: welding duplicate vertices, vertex-cache and fetch
//! optimization, and the surrounding stream bookkeeping. The reordering and
//! welding algorithms come from the [`optimesh`] crate; this module adapts
//! them to the per-attribute [`Stream`] model.

use crate::cgltf::{node_transform_world, AttributeType, Document, PrimitiveType};
use crate::data::Settings;
use crate::data::{Attr, Instance, MaterialInfo, Mesh, NodeInfo, Stream};
use crate::node::decompose_transform;
use optimesh::indexgenerator::{
    generate_position_remap, generate_vertex_remap_multi, remap_index_buffer,
    Stream as MeshoptStream,
};
use optimesh::quantization::quantize_snorm;
use optimesh::simplifier::simplify_scale;
use optimesh::simplifier::{
    simplify, simplify_points, simplify_sloppy, simplify_with_attributes, Attributes,
    SimplifyTarget, VertexData, SIMPLIFY_LOCK_BORDER, SIMPLIFY_PERMISSIVE, SIMPLIFY_PRUNE,
    SIMPLIFY_REGULARIZE, SIMPLIFY_VERTEX_PROTECT,
};
use optimesh::spatialorder::spatial_sort_remap;
use optimesh::tangentspace::{generate_tangents as meshopt_generate_tangents, VertexStream};
use optimesh::vcacheoptimizer::{optimize_vertex_cache, optimize_vertex_cache_strip};
use optimesh::vfetchoptimizer::optimize_vertex_fetch_remap;

/// Index of the first base or morph stream matching `ty` and set `index`.
fn get_stream(mesh: &Mesh, ty: AttributeType, index: i32) -> Option<usize> {
    mesh.streams
        .iter()
        .position(|s| s.ty == ty && s.index == index)
}

/// The position stream's components flattened to a `[f32]` with one 16-byte
/// vertex per entry, as the simplifier and remap helpers expect.
fn position_floats(mesh: &Mesh, stream_index: usize) -> Vec<f32> {
    mesh.streams[stream_index]
        .data
        .iter()
        .flat_map(|a| a.f)
        .collect()
}

/// Scatters each attribute to its remapped slot and trims to the unique count.
fn remap_attr_stream(data: &mut Vec<Attr>, remap: &[u32], unique: usize) {
    let source = data.clone();
    for (i, &target) in remap.iter().enumerate() {
        if target != u32::MAX {
            data[target as usize] = source[i];
        }
    }
    data.truncate(unique);
}

/// The flattened component bytes of an attribute stream, one 16-byte vertex per
/// entry, for hashing during vertex welding.
fn stream_bytes(stream: &Stream) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(stream.data.len() * 16);
    for a in &stream.data {
        for f in a.f {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    bytes
}

/// Welds vertices that are identical across all base-mesh streams and rewrites
/// the index buffer accordingly.
///
/// When `quantize_tbn` is set, normals and tangents are compared at 8-bit snorm
/// precision (packed into a single interleaved key) so that vertices differing
/// only below the quantization threshold are merged.
pub fn reindex_mesh(mesh: &mut Mesh, quantize_tbn: bool) {
    let total_vertices = mesh.streams[0].data.len();

    // Byte buffers backing the meshopt streams, kept alive for the remap call.
    let mut plain: Vec<Vec<u8>> = Vec::new();
    let mut tbn: Vec<u8> = Vec::new();

    // Records how each meshopt stream draws its bytes, preserving stream order.
    enum Source {
        Plain(usize),
        Tbn,
    }
    let mut order: Vec<Source> = Vec::new();

    for attr in &mesh.streams {
        if attr.target != 0 {
            continue;
        }

        if quantize_tbn && (attr.ty == AttributeType::Normal || attr.ty == AttributeType::Tangent) {
            if tbn.is_empty() {
                tbn = vec![0u8; total_vertices * 8];
                order.push(Source::Tbn);
            }
            let offset = if attr.ty == AttributeType::Normal {
                0
            } else {
                4
            };
            for (i, a) in attr.data.iter().enumerate() {
                for k in 0..4 {
                    tbn[i * 8 + offset + k] = quantize_snorm(a.f[k], 8) as i8 as u8;
                }
            }
        } else {
            order.push(Source::Plain(plain.len()));
            plain.push(stream_bytes(attr));
        }
    }

    if order.is_empty() {
        return;
    }

    let streams: Vec<MeshoptStream> = order
        .iter()
        .map(|s| match s {
            Source::Tbn => MeshoptStream {
                data: &tbn,
                size: 8,
                stride: 8,
            },
            Source::Plain(i) => MeshoptStream {
                data: &plain[*i],
                size: 16,
                stride: 16,
            },
        })
        .collect();

    let mut remap = vec![0u32; total_vertices];
    let unique = generate_vertex_remap_multi(&mut remap, Some(&mesh.indices), &streams);

    let source = mesh.indices.clone();
    remap_index_buffer(&mut mesh.indices, Some(&source), &remap);

    for stream in &mut mesh.streams {
        remap_attr_stream(&mut stream.data, &remap, unique);
    }
}

/// Reorders triangles for vertex-cache efficiency and vertices for fetch
/// locality, rewriting indices and streams to match.
pub fn optimize_mesh(mesh: &mut Mesh, compressmore: bool) {
    debug_assert!(mesh.ty == PrimitiveType::Triangles);

    if mesh.indices.is_empty() {
        return;
    }

    let vertex_count = mesh.streams[0].data.len();

    let source = mesh.indices.clone();
    if compressmore {
        optimize_vertex_cache_strip(&mut mesh.indices, &source, vertex_count);
    } else {
        optimize_vertex_cache(&mut mesh.indices, &source, vertex_count);
    }

    let mut remap = vec![0u32; vertex_count];
    let unique = optimize_vertex_fetch_remap(&mut remap, &mesh.indices);

    let source = mesh.indices.clone();
    remap_index_buffer(&mut mesh.indices, Some(&source), &remap);

    for stream in &mut mesh.streams {
        remap_attr_stream(&mut stream.data, &remap, unique);
    }
}

/// Drops degenerate triangles (those with a repeated corner index).
pub fn filter_triangles(mesh: &mut Mesh) {
    debug_assert!(mesh.ty == PrimitiveType::Triangles);

    let mut write = 0;
    for i in (0..mesh.indices.len()).step_by(3) {
        let (a, b, c) = (mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]);
        if a != b && a != c && b != c {
            mesh.indices[write] = a;
            mesh.indices[write + 1] = b;
            mesh.indices[write + 2] = c;
            write += 3;
        }
    }
    mesh.indices.truncate(write);
}

/// Number of attribute channels fed to the attribute-aware simplifier: normal
/// xyz plus alpha-premultiplied color rgb.
const SIMPLIFY_ATTR_COUNT: usize = 6;

/// Packs per-vertex normal and premultiplied color into the interleaved
/// attribute buffer the simplifier weighs, returning it with its channel
/// weights (zero for absent attributes).
fn simplify_attributes(mesh: &Mesh) -> (Vec<f32>, [f32; SIMPLIFY_ATTR_COUNT]) {
    let stride = SIMPLIFY_ATTR_COUNT;
    let vertex_count = mesh.streams[0].data.len();
    let mut attrs = vec![0.0f32; vertex_count * stride];
    let mut weights = [0.0f32; SIMPLIFY_ATTR_COUNT];

    if let Some(si) = get_stream(mesh, AttributeType::Normal, 0) {
        for (i, a) in mesh.streams[si].data.iter().enumerate() {
            attrs[i * stride] = a.f[0];
            attrs[i * stride + 1] = a.f[1];
            attrs[i * stride + 2] = a.f[2];
        }
        weights[0] = 0.5;
        weights[1] = 0.5;
        weights[2] = 0.5;
    }

    if let Some(si) = get_stream(mesh, AttributeType::Color, 0) {
        for (i, a) in mesh.streams[si].data.iter().enumerate() {
            attrs[i * stride + 3] = a.f[0] * a.f[3];
            attrs[i * stride + 4] = a.f[1] * a.f[3];
            attrs[i * stride + 5] = a.f[2] * a.f[3];
        }
        weights[3] = 1.0;
        weights[4] = 1.0;
        weights[5] = 1.0;
    }

    (attrs, weights)
}

/// Splits vertices that straddle a UV winding seam so the simplifier does not
/// collapse mirrored charts together, returning a remap that folds the split
/// copies back afterward.
fn simplify_uv_split(mesh: &mut Mesh) -> Vec<u32> {
    let uv_idx = match get_stream(mesh, AttributeType::Texcoord, 0) {
        Some(i) => i,
        None => return Vec::new(),
    };
    let vertex_count = mesh.streams[uv_idx].data.len();

    let mut uvsign = vec![0u8; mesh.indices.len() / 3];
    let mut flipseam = vec![0u8; vertex_count];

    for (t, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let uv = &mesh.streams[uv_idx].data;
        let (va, vb, vc) = (uv[a], uv[b], uv[c]);
        let uvarea =
            (vb.f[0] - va.f[0]) * (vc.f[1] - va.f[1]) - (vc.f[0] - va.f[0]) * (vb.f[1] - va.f[1]);
        let flag = if uvarea > 0.0 {
            1u8
        } else if uvarea < 0.0 {
            2
        } else {
            0
        };
        uvsign[t] = flag;
        flipseam[a] |= flag;
        flipseam[b] |= flag;
        flipseam[c] |= flag;
    }

    let mut split = vec![0u32; vertex_count];
    let mut remap: Vec<u32> = (0..vertex_count as u32).collect();

    for i in 0..vertex_count {
        if flipseam[i] == 3 {
            split[i] = remap.len() as u32;
            remap.push(i as u32);
            for stream in &mut mesh.streams {
                let v = stream.data[i];
                stream.data.push(v);
            }
        }
    }

    for (t, i) in (0..mesh.indices.len()).step_by(3).enumerate() {
        if uvsign[t] != 2 {
            continue;
        }
        for j in 0..3 {
            let v = mesh.indices[i + j] as usize;
            if flipseam[v] == 3 {
                mesh.indices[i + j] = split[v];
            }
        }
    }

    remap
}

/// Builds per-vertex lock flags that protect UV discontinuities and the
/// artificially split seam vertices from being collapsed.
fn simplify_protect(mesh: &Mesh, presplit_vertices: usize) -> Vec<u8> {
    let pos_idx = get_stream(mesh, AttributeType::Position, 0).expect("position stream");
    let vertex_count = mesh.streams[pos_idx].data.len();

    let mut locks = vec![0u8; vertex_count];
    let positions = position_floats(mesh, pos_idx);
    let mut remap = vec![0u32; vertex_count];
    generate_position_remap(&mut remap, &positions, vertex_count, 16);

    if let Some(uv_idx) = get_stream(mesh, AttributeType::Texcoord, 0) {
        let a = &mesh.streams[uv_idx].data;
        for i in 0..vertex_count {
            let r = remap[i] as usize;
            if r != i && (a[i].f[0] != a[r].f[0] || a[i].f[1] != a[r].f[1]) {
                locks[i] |= SIMPLIFY_VERTEX_PROTECT;
            }
        }
    }

    for lock in locks.iter_mut().skip(presplit_vertices) {
        *lock |= SIMPLIFY_VERTEX_PROTECT;
    }

    locks
}

/// Simplifies a triangle mesh to `threshold` of its triangle count within the
/// given error, optionally weighing attributes and falling back to the sloppy
/// simplifier when aggressive mode cannot reach the target precisely.
pub fn simplify_mesh(
    mesh: &mut Mesh,
    threshold: f32,
    error: f32,
    attributes: bool,
    aggressive: bool,
    lock_borders: bool,
    permissive: bool,
) {
    debug_assert!(mesh.ty == PrimitiveType::Triangles);

    if mesh.indices.is_empty() {
        return;
    }
    let pos_idx = match get_stream(mesh, AttributeType::Position, 0) {
        Some(i) => i,
        None => return,
    };

    let presplit_vertices = mesh.streams[pos_idx].data.len();

    let uvremap = if attributes {
        simplify_uv_split(mesh)
    } else {
        Vec::new()
    };

    let vertex_count = mesh.streams[pos_idx].data.len();
    let target_index_count = ((mesh.indices.len() / 3) as f64 * threshold as f64) as usize * 3;
    let target_error_aggressive = 1e-1f32;

    let mut options = 0u32;
    options |= if lock_borders {
        SIMPLIFY_LOCK_BORDER
    } else {
        SIMPLIFY_PRUNE
    };
    if permissive {
        options |= SIMPLIFY_PERMISSIVE;
    }
    if mesh.targets != 0 || get_stream(mesh, AttributeType::Weights, 0).is_some() {
        options |= SIMPLIFY_REGULARIZE;
    }

    let positions = position_floats(mesh, pos_idx);
    let vertices = VertexData {
        positions: &positions,
        count: vertex_count,
        stride: 16,
    };
    let target = SimplifyTarget {
        target_index_count,
        target_error: error,
        options,
    };

    let mut dest = vec![0u32; mesh.indices.len()];
    let new_count = if attributes {
        let (attrs, weights) = simplify_attributes(mesh);
        let attr = Attributes {
            data: &attrs,
            stride: SIMPLIFY_ATTR_COUNT * 4,
            weights: &weights,
            count: SIMPLIFY_ATTR_COUNT,
        };
        let locks = if permissive {
            Some(simplify_protect(mesh, presplit_vertices))
        } else {
            None
        };
        simplify_with_attributes(
            &mut dest,
            &mesh.indices,
            &vertices,
            &attr,
            locks.as_deref(),
            &target,
        )
        .0
    } else {
        simplify(&mut dest, &mesh.indices, &vertices, &target).0
    };
    dest.truncate(new_count);
    mesh.indices = dest;

    if aggressive && mesh.indices.len() > target_index_count {
        let mut dest = vec![0u32; mesh.indices.len()];
        let n = simplify_sloppy(
            &mut dest,
            &mesh.indices,
            &vertices,
            None,
            target_index_count,
            target_error_aggressive,
        )
        .0;
        dest.truncate(n);
        mesh.indices = dest;
    }

    if !uvremap.is_empty() && !mesh.indices.is_empty() {
        let source = mesh.indices.clone();
        remap_index_buffer(&mut mesh.indices, Some(&source), &uvremap);
    }
}

/// Collapses every vertex's bone influences across all joint/weight sets down
/// to the strongest four, sorted by weight, dropping the redundant extra sets.
pub fn filter_bones(mesh: &mut Mesh) {
    const MAX_GROUPS: i32 = 8;

    let mut groups: Vec<(usize, usize)> = Vec::new();
    for i in 0..MAX_GROUPS {
        match (
            get_stream(mesh, AttributeType::Joints, i),
            get_stream(mesh, AttributeType::Weights, i),
        ) {
            (Some(j), Some(w)) => groups.push((j, w)),
            _ => break,
        }
    }

    if groups.is_empty() {
        return;
    }

    // Weights below this can't survive 8-bit quantization, so they are dropped.
    let weight_cutoff = 0.5 / 255.0;
    let vertex_count = mesh.streams[0].data.len();

    for vi in 0..vertex_count {
        let mut influences: Vec<(f32, f32)> = Vec::new();
        for &(j, w) in &groups {
            let ja = mesh.streams[j].data[vi];
            let wa = mesh.streams[w].data[vi];
            for k in 0..4 {
                if wa.f[k] > weight_cutoff {
                    influences.push((ja.f[k], wa.f[k]));
                }
            }
        }

        // Strongest influences first; renderers using a shader-LOD subset rely
        // on this ordering.
        influences.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let (j0, w0) = groups[0];
        for k in 0..4 {
            let (joint, weight) = influences.get(k).copied().unwrap_or((0.0, 0.0));
            mesh.streams[j0].data[vi].f[k] = joint;
            mesh.streams[w0].data[vi].f[k] = weight;
        }
    }

    mesh.streams.retain(|s| {
        !((s.ty == AttributeType::Joints || s.ty == AttributeType::Weights) && s.index > 0)
    });
}

/// Decimates a point cloud to `threshold` of its size, keeping the points that
/// best preserve the spatial (and optionally color) distribution.
pub fn simplify_point_mesh(mesh: &mut Mesh, threshold: f32) {
    debug_assert!(mesh.ty == PrimitiveType::Points);

    if threshold >= 1.0 {
        return;
    }
    let pos_idx = match get_stream(mesh, AttributeType::Position, 0) {
        Some(i) => i,
        None => return,
    };

    let vertex_count = mesh.streams[0].data.len();
    let target_vertex_count = (vertex_count as f64 * threshold as f64) as usize;

    let positions = position_floats(mesh, pos_idx);
    let colors_buf = get_stream(mesh, AttributeType::Color, 0).map(|ci| position_floats(mesh, ci));

    let mut indices = vec![0u32; target_vertex_count];
    if target_vertex_count != 0 {
        let vertices = VertexData {
            positions: &positions,
            count: vertex_count,
            stride: 16,
        };
        let colors = colors_buf.as_ref().map(|c| (c.as_slice(), 16));
        let n = simplify_points(&mut indices, &vertices, colors, 1.0, target_vertex_count);
        indices.truncate(n);
    }

    for stream in &mut mesh.streams {
        stream.data = indices.iter().map(|&j| stream.data[j as usize]).collect();
    }
}

/// Reorders point-cloud vertices along a space-filling curve for better
/// compression, unless custom attributes make the original order significant.
pub fn sort_point_mesh(mesh: &mut Mesh) {
    debug_assert!(mesh.ty == PrimitiveType::Points);

    let pos_idx = match get_stream(mesh, AttributeType::Position, 0) {
        Some(i) => i,
        None => return,
    };
    if get_stream(mesh, AttributeType::Custom, 0).is_some() {
        return;
    }

    let vertex_count = mesh.streams[0].data.len();
    let positions = position_floats(mesh, pos_idx);
    let mut remap = vec![0u32; vertex_count];
    spatial_sort_remap(&mut remap, &positions, vertex_count, 16);

    for stream in &mut mesh.streams {
        remap_attr_stream(&mut stream.data, &remap, vertex_count);
    }
}

/// Appends one mesh's geometry onto another, shifting the appended indices to
/// reference the relocated vertices.
pub fn merge_meshes(target: &mut Mesh, mesh: &Mesh) {
    let vertex_offset = target.streams[0].data.len() as u32;
    let index_offset = target.indices.len();

    for (ts, ms) in target.streams.iter_mut().zip(mesh.streams.iter()) {
        ts.data.extend_from_slice(&ms.data);
    }

    target.indices.resize(index_offset + mesh.indices.len(), 0);
    for (i, &idx) in mesh.indices.iter().enumerate() {
        target.indices[index_offset + i] = vertex_offset.wrapping_add(idx);
    }
}

/// Whether two meshes share identical morph target counts, weights, and names.
pub fn compare_mesh_targets(lhs: &Mesh, rhs: &Mesh) -> bool {
    lhs.targets == rhs.targets
        && lhs.target_weights == rhs.target_weights
        && lhs.target_names == rhs.target_names
}

/// Whether two meshes expose identical material variant mappings.
pub fn compare_mesh_variants(lhs: &Mesh, rhs: &Mesh) -> bool {
    lhs.variants.len() == rhs.variants.len()
        && lhs
            .variants
            .iter()
            .zip(&rhs.variants)
            .all(|(a, b)| a.variant == b.variant && a.material == b.material)
}

/// Whether two meshes are attached to the same set of nodes.
pub fn compare_mesh_nodes(lhs: &Mesh, rhs: &Mesh) -> bool {
    lhs.nodes == rhs.nodes
}

/// The largest absolute axis scale of a transform.
fn get_scale(transform: &[f32; 16]) -> f32 {
    let (_, _, scale) = decompose_transform(transform);
    scale[0].abs().max(scale[1].abs()).max(scale[2].abs())
}

/// Assigns each mesh a relative quality in `(0, 1]` from its world-space size,
/// so that simplification error budgets can be scaled per mesh.
pub fn compute_mesh_quality(doc: &Document, meshes: &mut [Mesh]) {
    let mut scales = vec![1.0f32; meshes.len()];
    let mut maxscale = 0.0f32;

    for (i, mesh) in meshes.iter().enumerate() {
        let pos_idx = match get_stream(mesh, AttributeType::Position, 0) {
            Some(p) => p,
            None => continue,
        };

        let positions = position_floats(mesh, pos_idx);
        let geometry_scale = simplify_scale(&positions, mesh.streams[pos_idx].data.len(), 16);

        let mut node_maxscale = 0.0f32;
        for &node in &mesh.nodes {
            let mut transform = [0.0f32; 16];
            node_transform_world(&doc.nodes, node, &mut transform);
            node_maxscale = node_maxscale.max(get_scale(&transform));
        }
        for instance in &mesh.instances {
            node_maxscale = node_maxscale.max(get_scale(&instance.transform));
        }

        scales[i] = if node_maxscale == 0.0 {
            geometry_scale
        } else {
            node_maxscale * geometry_scale
        };
        maxscale = maxscale.max(scales[i]);
    }

    for (i, mesh) in meshes.iter_mut().enumerate() {
        mesh.quality = if scales[i] == 0.0 || maxscale == 0.0 {
            1.0
        } else {
            scales[i] / maxscale
        };
    }
}

/// Bakes a mesh's per-node placements into its geometry, producing one
/// transformed copy per node concatenated together, so the mesh no longer
/// depends on its scene nodes.
pub fn merge_mesh_instances(doc: &Document, mesh: &mut Mesh) {
    if mesh.nodes.is_empty() {
        return;
    }

    // Single placement transforms in place without copying.
    if mesh.nodes.len() == 1 {
        let mut transform = [0.0f32; 16];
        node_transform_world(&doc.nodes, mesh.nodes[0], &mut transform);
        transform_mesh(mesh, &transform);
        mesh.nodes.clear();
        return;
    }

    let base = mesh.clone();

    for stream in &mut mesh.streams {
        stream.data.clear();
    }
    mesh.indices.clear();

    // A single reused buffer, so tangent handedness accumulates across the
    // per-node transforms (see transform_mesh_into).
    let mut transformed = base.clone();
    for &node in &base.nodes {
        let mut transform = [0.0f32; 16];
        node_transform_world(&doc.nodes, node, &mut transform);
        transform_mesh_into(&mut transformed, &base, &transform);
        merge_meshes(mesh, &transformed);
    }

    mesh.nodes.clear();
}

/// Whether a mesh can be baked into world space. Volume materials specify
/// thickness in mesh coordinate space, so transforming them would corrupt the
/// material and is disallowed.
fn can_transform_mesh(doc: &Document, mesh: &Mesh) -> bool {
    if let Some(mat) = mesh.material {
        let m = &doc.materials[mat];
        if m.has_volume && m.volume.thickness_factor > 0.0 {
            return false;
        }
    }
    true
}

/// Converts a node-attached mesh into a world-space mesh, either by recording
/// per-node instances (when instancing is enabled) or by baking the single/merged
/// transform into the geometry. Leaves the mesh attached when detaching would be
/// unsafe or unprofitable (skinned/morphed/animated/multi-scene/duplicated).
pub fn detach_mesh(doc: &Document, mesh: &mut Mesh, nodes: &[NodeInfo], settings: &Settings) {
    if !mesh.instances.is_empty() {
        return;
    }
    if mesh.nodes.is_empty() {
        return;
    }
    // With -kn we keep mesh-node attachment so named nodes stay transformable.
    if settings.keep_nodes {
        return;
    }
    // Skinned or morph-target meshes are left as-is.
    if mesh.skin.is_some() || mesh.targets != 0 {
        return;
    }

    let any_animated = mesh.nodes.iter().any(|&n| nodes[n].animated);
    if any_animated {
        return;
    }

    let scene = nodes[mesh.nodes[0]].scene;
    let any_other_scene = mesh.nodes.iter().any(|&n| scene != nodes[n].scene);
    if scene < 0 || any_other_scene {
        return;
    }

    // Only merge multiple instances when requested.
    if mesh.nodes.len() > 1 && !settings.mesh_merge && !settings.mesh_instancing {
        return;
    }
    // Detaching duplicated geometry would grow the file (unique world transforms).
    if mesh.nodes.len() == 1 && mesh.geometry_duplicate && !settings.mesh_merge {
        return;
    }

    if mesh.nodes.len() > 1 && settings.mesh_instancing {
        mesh.instances.resize(mesh.nodes.len(), Instance::default());
        for j in 0..mesh.nodes.len() {
            let mut transform = [0.0f32; 16];
            node_transform_world(&doc.nodes, mesh.nodes[j], &mut transform);
            mesh.instances[j].transform = transform;
            mesh.instances[j].color = [1.0, 1.0, 1.0, 1.0];
        }
        mesh.nodes.clear();
        mesh.scene = scene;
    } else if can_transform_mesh(doc, mesh) {
        merge_mesh_instances(doc, mesh);
        mesh.scene = scene;
    }
}

/// Whether two extras blocks hold identical JSON (or are both absent).
pub(crate) fn are_extras_equal(lhs: &crate::cgltf::Extras, rhs: &crate::cgltf::Extras) -> bool {
    match (&lhs.data, &rhs.data) {
        (Some(a), Some(b)) => a == b,
        (None, None) => true,
        _ => false,
    }
}

/// Whether two instances have byte-identical transforms and colors.
fn compare_instances(lhs: &crate::data::Instance, rhs: &crate::data::Instance) -> bool {
    lhs.transform
        .iter()
        .zip(&rhs.transform)
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && lhs
            .color
            .iter()
            .zip(&rhs.color)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Whether two mesh nodes can be coalesced: same parent, neither carrying its
/// own transform, and (when names are kept) neither named.
fn can_merge_mesh_nodes(doc: &Document, lhs: usize, rhs: usize, settings: &Settings) -> bool {
    if lhs == rhs {
        return true;
    }
    let l = &doc.nodes[lhs];
    let r = &doc.nodes[rhs];

    if l.parent != r.parent {
        return false;
    }

    let l_transform =
        l.has_translation || l.has_rotation || l.has_scale || l.has_matrix || !l.weights.is_empty();
    let r_transform =
        r.has_translation || r.has_rotation || r.has_scale || r.has_matrix || !r.weights.is_empty();
    if l_transform || r_transform {
        return false;
    }

    if settings.keep_nodes {
        if l.name.as_deref().is_some_and(|n| !n.is_empty()) {
            return false;
        }
        if r.name.as_deref().is_some_and(|n| !n.is_empty()) {
            return false;
        }
    }

    true
}

/// Whether two meshes can be concatenated into one: same scene, mergeable
/// nodes, identical instances, material, skin, topology, morph and variant
/// setup, index presence, and stream layout.
fn can_merge_meshes(doc: &Document, lhs: &Mesh, rhs: &Mesh, settings: &Settings) -> bool {
    if lhs.scene != rhs.scene {
        return false;
    }
    if lhs.nodes.len() != rhs.nodes.len() {
        return false;
    }
    for (a, b) in lhs.nodes.iter().zip(&rhs.nodes) {
        if !can_merge_mesh_nodes(doc, *a, *b, settings) {
            return false;
        }
    }
    if lhs.instances.len() != rhs.instances.len() {
        return false;
    }
    for (a, b) in lhs.instances.iter().zip(&rhs.instances) {
        if !compare_instances(a, b) {
            return false;
        }
    }
    if lhs.material != rhs.material || lhs.skin != rhs.skin || lhs.ty != rhs.ty {
        return false;
    }
    if !compare_mesh_targets(lhs, rhs) || !compare_mesh_variants(lhs, rhs) {
        return false;
    }
    if lhs.indices.is_empty() != rhs.indices.is_empty() {
        return false;
    }
    if lhs.streams.len() != rhs.streams.len() {
        return false;
    }
    if settings.keep_extras && !are_extras_equal(&lhs.extras, &rhs.extras) {
        return false;
    }
    for (a, b) in lhs.streams.iter().zip(&rhs.streams) {
        if a.ty != b.ty || a.index != b.index || a.target != b.target {
            return false;
        }
    }
    true
}

/// Concatenates each run of compatible meshes into the first of the run,
/// emptying the absorbed meshes (left for `filter_empty_meshes` to drop).
pub fn merge_meshes_list(doc: &Document, meshes: &mut [Mesh], settings: &Settings) {
    for i in 0..meshes.len() {
        if meshes[i].streams.is_empty() {
            continue;
        }

        let mut last_merged = i;
        for j in (i + 1)..meshes.len() {
            if !meshes[j].streams.is_empty()
                && can_merge_meshes(doc, &meshes[i], &meshes[j], settings)
            {
                last_merged = j;
            }
        }

        for j in (i + 1)..=last_merged {
            if meshes[j].streams.is_empty()
                || !can_merge_meshes(doc, &meshes[i], &meshes[j], settings)
            {
                continue;
            }

            let streams = std::mem::take(&mut meshes[j].streams);
            let indices = std::mem::take(&mut meshes[j].indices);
            meshes[j].nodes.clear();
            meshes[j].instances.clear();

            let absorbed = Mesh {
                streams,
                indices,
                ..Default::default()
            };
            merge_meshes(&mut meshes[i], &absorbed);
        }
    }
}

/// Whether a mesh is eligible for geometry deduplication: it has geometry, is
/// instanced (not world-space baked), keeps no extras, and has no morph or
/// variant setup that would complicate sharing.
fn can_dedup_mesh(mesh: &Mesh, settings: &Settings) -> bool {
    if mesh.streams.is_empty() {
        return false;
    }
    if mesh.nodes.is_empty() && mesh.instances.is_empty() {
        return false;
    }
    if settings.keep_extras && mesh.extras.data.is_some() {
        return false;
    }
    if !mesh.target_weights.is_empty() || !mesh.target_names.is_empty() || !mesh.variants.is_empty()
    {
        return false;
    }
    true
}

/// Merges meshes with identical geometry that share a scene, material, and skin
/// by pooling their node and instance references; meshes that match only in
/// geometry are flagged as duplicates for later instancing.
pub fn dedup_meshes(meshes: &mut [Mesh], settings: &Settings) {
    use std::collections::HashMap;

    let mut hashes: HashMap<u64, i32> = HashMap::new();
    for mesh in meshes.iter_mut() {
        hash_mesh(mesh);
        *hashes
            .entry(mesh.geometry_hash[0] ^ mesh.geometry_hash[1])
            .or_insert(0) += 1;
    }

    for i in 0..meshes.len() {
        if !can_dedup_mesh(&meshes[i], settings) {
            continue;
        }
        let target_hash = meshes[i].geometry_hash;
        if hashes[&(target_hash[0] ^ target_hash[1])] <= 1 {
            continue;
        }
        let (t_scene, t_material, t_skin) = (meshes[i].scene, meshes[i].material, meshes[i].skin);

        for j in (i + 1)..meshes.len() {
            if meshes[j].geometry_hash != target_hash || !can_dedup_mesh(&meshes[j], settings) {
                continue;
            }

            if meshes[j].scene != t_scene
                || meshes[j].material != t_material
                || meshes[j].skin != t_skin
            {
                meshes[i].geometry_duplicate = true;
                meshes[j].geometry_duplicate = true;
                continue;
            }

            let nodes = std::mem::take(&mut meshes[j].nodes);
            let instances = std::mem::take(&mut meshes[j].instances);
            meshes[j].streams.clear();
            meshes[j].indices.clear();
            meshes[i].nodes.extend(nodes);
            meshes[i].instances.extend(instances);
        }
    }

    for mesh in meshes.iter_mut() {
        if mesh.nodes.len() <= 1 {
            continue;
        }
        mesh.nodes.sort_unstable();
        mesh.nodes.dedup();
    }
}

/// Whether every attribute lies within `tolerance` of `value` on all four
/// components. A component is "within tolerance" unless its difference is
/// strictly greater, so NaN differences deliberately count as constant.
fn is_constant(data: &[Attr], value: &Attr, tolerance: f32) -> bool {
    for a in data {
        for k in 0..4 {
            if (a.f[k] - value.f[k]).abs() > tolerance {
                return false;
            }
        }
    }
    true
}

/// Drops vertex streams a material does not use: unused texcoord sets, normals
/// of unlit materials, tangents when not needed, skin data without a skin,
/// constant vertex colors, non-varying morph normals/tangents, and constant
/// point normals.
pub fn filter_streams(mesh: &mut Mesh, mi: &MaterialInfo) {
    const TOLERANCE: f32 = 0.01;
    let zero = Attr { f: [0.0; 4] };

    let mut morph_normal = false;
    let mut morph_tangent = false;
    let mut keep_texture_set: i32 = -1;

    for stream in &mesh.streams {
        if stream.target != 0 {
            morph_normal = morph_normal
                || (stream.ty == AttributeType::Normal
                    && !is_constant(&stream.data, &zero, TOLERANCE));
            morph_tangent = morph_tangent
                || (stream.ty == AttributeType::Tangent
                    && !is_constant(&stream.data, &zero, TOLERANCE));
        }

        if stream.ty == AttributeType::Texcoord
            && stream.index < 32
            && (mi.texture_set_mask & 1u32.wrapping_shl(stream.index as u32)) != 0
        {
            keep_texture_set = keep_texture_set.max(stream.index);
        }
    }

    let one = Attr { f: [1.0; 4] };
    let no_skin = mesh.skin.is_none();
    let is_points = mesh.ty == PrimitiveType::Points;

    mesh.streams.retain(|stream| {
        if stream.ty == AttributeType::Texcoord && stream.index > keep_texture_set {
            return false;
        }
        if stream.ty == AttributeType::Normal && mi.unlit {
            return false;
        }
        if stream.ty == AttributeType::Tangent && !mi.needs_tangents {
            return false;
        }
        if (stream.ty == AttributeType::Joints || stream.ty == AttributeType::Weights) && no_skin {
            return false;
        }
        if stream.ty == AttributeType::Color && is_constant(&stream.data, &one, TOLERANCE) {
            return false;
        }
        if stream.target != 0 && stream.ty == AttributeType::Normal && !morph_normal {
            return false;
        }
        if stream.target != 0 && stream.ty == AttributeType::Tangent && !morph_tangent {
            return false;
        }
        if is_points
            && stream.ty == AttributeType::Normal
            && !stream.data.is_empty()
            && is_constant(&stream.data, &stream.data[0], TOLERANCE)
        {
            return false;
        }
        true
    });
}

/// Drops meshes that carry no drawable geometry: no streams, no vertices, or
/// (for non-point primitives) no indices.
pub fn filter_empty_meshes(meshes: &mut Vec<Mesh>) {
    meshes.retain(|mesh| {
        !mesh.streams.is_empty()
            && !mesh.streams[0].data.is_empty()
            && (mesh.ty == PrimitiveType::Points || !mesh.indices.is_empty())
    });
}

/// Whether any vertex color carries a non-opaque alpha.
pub fn has_vertex_alpha(mesh: &Mesh) -> bool {
    match get_stream(mesh, AttributeType::Color, 0) {
        Some(ci) => mesh.streams[ci].data.iter().any(|a| a.f[3] < 1.0),
        None => false,
    }
}

/// Whether any instance color carries a non-opaque alpha.
pub fn has_instance_alpha(instances: &[crate::data::Instance]) -> bool {
    instances.iter().any(|i| i.color[3] < 1.0)
}

/// The inverse-transpose of a transform's linear part (for normals), returned
/// alongside its determinant (whose sign indicates handedness/winding flips).
fn inverse_transpose(transform: &[f32; 16]) -> ([f32; 16], f32) {
    let m = |i: usize, j: usize| transform[i * 4 + j];

    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(2, 1) * m(1, 2))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));

    let invdet = if det == 0.0 { 0.0 } else { 1.0 / det };

    let mut r = [0.0f32; 16];
    r[0] = (m(1, 1) * m(2, 2) - m(2, 1) * m(1, 2)) * invdet;
    r[4] = (m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2)) * invdet;
    r[8] = (m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1)) * invdet;
    r[1] = (m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2)) * invdet;
    r[5] = (m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0)) * invdet;
    r[9] = (m(1, 0) * m(0, 2) - m(0, 0) * m(1, 2)) * invdet;
    r[2] = (m(1, 0) * m(2, 1) - m(2, 0) * m(1, 1)) * invdet;
    r[6] = (m(2, 0) * m(0, 1) - m(0, 0) * m(2, 1)) * invdet;
    r[10] = (m(0, 0) * m(1, 1) - m(1, 0) * m(0, 1)) * invdet;
    r[15] = 1.0;

    (r, det)
}

/// Transforms a position by an affine matrix.
fn transform_position(p: &[f32; 4], t: &[f32; 16]) -> [f32; 3] {
    [
        p[0] * t[0] + p[1] * t[4] + p[2] * t[8] + t[12],
        p[0] * t[1] + p[1] * t[5] + p[2] * t[9] + t[13],
        p[0] * t[2] + p[1] * t[6] + p[2] * t[10] + t[14],
    ]
}

/// Transforms and renormalizes a direction by a matrix's linear part.
fn transform_normal(p: &[f32; 4], t: &[f32; 16]) -> [f32; 3] {
    let x = p[0] * t[0] + p[1] * t[4] + p[2] * t[8];
    let y = p[0] * t[1] + p[1] * t[5] + p[2] * t[9];
    let z = p[0] * t[2] + p[1] * t[6] + p[2] * t[10];
    let l = (x * x + y * y + z * z).sqrt();
    let s = if l == 0.0 { 0.0 } else { 1.0 / l };
    [x * s, y * s, z * s]
}

/// Writes `source`'s geometry transformed by `transform` into `target`,
/// flipping tangent handedness and triangle winding for mirroring transforms.
///
/// Only the xyz of normals and tangents are written from `source`; the tangent
/// w (handedness) is left as `target` already holds it before the flip. When
/// `target` is reused across several transforms this makes the handedness
/// accumulate, which callers rely on.
fn transform_mesh_into(target: &mut Mesh, source: &Mesh, transform: &[f32; 16]) {
    let (invt, det) = inverse_transpose(transform);

    for (ts, ss) in target.streams.iter_mut().zip(source.streams.iter()) {
        match ts.ty {
            AttributeType::Position => {
                for (t, s) in ts.data.iter_mut().zip(ss.data.iter()) {
                    let r = transform_position(&s.f, transform);
                    t.f[..3].copy_from_slice(&r);
                }
            }
            AttributeType::Normal => {
                for (t, s) in ts.data.iter_mut().zip(ss.data.iter()) {
                    let r = transform_normal(&s.f, &invt);
                    t.f[..3].copy_from_slice(&r);
                }
            }
            AttributeType::Tangent => {
                for (t, s) in ts.data.iter_mut().zip(ss.data.iter()) {
                    let r = transform_normal(&s.f, transform);
                    t.f[..3].copy_from_slice(&r);
                }
                if det < 0.0 {
                    for t in ts.data.iter_mut() {
                        t.f[3] = -t.f[3];
                    }
                }
            }
            _ => {}
        }
    }

    target.indices.clone_from(&source.indices);
    if det < 0.0 && target.ty == PrimitiveType::Triangles {
        for i in (0..target.indices.len()).step_by(3) {
            target.indices.swap(i, i + 1);
        }
    }
}

/// Bakes a world transform into a mesh's geometry in place, flipping tangent
/// handedness and triangle winding when the transform mirrors space.
pub fn transform_mesh(mesh: &mut Mesh, transform: &[f32; 16]) {
    let (invt, det) = inverse_transpose(transform);

    for stream in &mut mesh.streams {
        match stream.ty {
            AttributeType::Position => {
                for a in &mut stream.data {
                    let r = transform_position(&a.f, transform);
                    a.f[..3].copy_from_slice(&r);
                }
            }
            AttributeType::Normal => {
                for a in &mut stream.data {
                    let r = transform_normal(&a.f, &invt);
                    a.f[..3].copy_from_slice(&r);
                }
            }
            AttributeType::Tangent => {
                for a in &mut stream.data {
                    let r = transform_normal(&a.f, transform);
                    a.f[..3].copy_from_slice(&r);
                }
                if det < 0.0 {
                    for a in &mut stream.data {
                        a.f[3] = -a.f[3];
                    }
                }
            }
            _ => {}
        }
    }

    if det < 0.0 && mesh.ty == PrimitiveType::Triangles {
        for i in (0..mesh.indices.len()).step_by(3) {
            mesh.indices.swap(i, i + 1);
        }
    }
}

/// The texture coordinate set the material's normal-style maps sample, which
/// determines the UV set tangents are generated against.
fn get_tangent_texcoord(doc: &Document, material: usize) -> i32 {
    let m = &doc.materials[material];
    if m.normal_texture.texture.is_some() {
        return m.normal_texture.texcoord;
    }
    if m.has_clearcoat && m.clearcoat.clearcoat_normal_texture.texture.is_some() {
        return m.clearcoat.clearcoat_normal_texture.texcoord;
    }
    if m.has_anisotropy && m.anisotropy.anisotropy_texture.texture.is_some() {
        return m.anisotropy.anisotropy_texture.texcoord;
    }
    0
}

/// Generates per-corner tangents and folds them into a per-vertex tangent
/// stream, splitting vertices whose corners disagree on the tangent frame.
pub fn generate_tangents(doc: &Document, mesh: &mut Mesh) {
    if mesh.ty != PrimitiveType::Triangles || mesh.indices.is_empty() || mesh.material.is_none() {
        return;
    }

    let texcoord = get_tangent_texcoord(doc, mesh.material.unwrap());
    let (pos_idx, nrm_idx, uv_idx) = match (
        get_stream(mesh, AttributeType::Position, 0),
        get_stream(mesh, AttributeType::Normal, 0),
        get_stream(mesh, AttributeType::Texcoord, texcoord),
    ) {
        (Some(p), Some(n), Some(u)) => (p, n, u),
        _ => return,
    };

    let vertex_count = mesh.streams[pos_idx].data.len();
    let positions = position_floats(mesh, pos_idx);
    let normals = position_floats(mesh, nrm_idx);
    let uvs = position_floats(mesh, uv_idx);

    let mut tangent_floats = vec![0.0f32; mesh.indices.len() * 4];
    meshopt_generate_tangents(
        &mut tangent_floats,
        Some(&mesh.indices),
        VertexStream {
            data: &positions,
            stride: 16,
        },
        VertexStream {
            data: &normals,
            stride: 16,
        },
        VertexStream {
            data: &uvs,
            stride: 16,
        },
        vertex_count,
        0,
    );
    let tangents: Vec<Attr> = tangent_floats
        .chunks_exact(4)
        .map(|c| Attr {
            f: [c[0], c[1], c[2], c[3]],
        })
        .collect();

    // Replace any existing tangent (and morph-tangent) streams with a fresh one.
    mesh.streams.retain(|s| s.ty != AttributeType::Tangent);
    mesh.streams.push(Stream {
        ty: AttributeType::Tangent,
        index: 0,
        target: 0,
        custom_name: None,
        data: vec![Attr::default(); vertex_count],
    });
    let tangent_idx = mesh.streams.len() - 1;

    // Seed each vertex with one of its corner tangents.
    for (i, &v) in mesh.indices.iter().enumerate() {
        mesh.streams[tangent_idx].data[v as usize] = tangents[i];
    }

    let mut splits = vec![u32::MAX; vertex_count];

    for (i, &t) in tangents.iter().enumerate() {
        let v = mesh.indices[i];

        // Walk the chain of split copies for a vertex whose tangent matches.
        let mut sv = v;
        while sv != u32::MAX && mesh.streams[tangent_idx].data[sv as usize] != t {
            sv = splits[sv as usize];
        }

        // No match: append a new split copy carrying this tangent.
        if sv == u32::MAX {
            sv = mesh.streams[tangent_idx].data.len() as u32;
            for stream in &mut mesh.streams {
                let copy = stream.data[v as usize];
                stream.data.push(copy);
            }
            mesh.streams[tangent_idx].data[sv as usize] = t;
            splits.push(splits[v as usize]);
            splits[v as usize] = sv;
        }

        mesh.indices[i] = sv;
    }
}

/// Folds `data` into a running 128-bit MurmurHash3 state.
fn hash_update(hash: &mut [u64; 2], data: &[u8]) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;

    let (mut h1, mut h2) = (hash[0], hash[1]);
    let mut offset = 0;

    while offset + 16 <= data.len() {
        let mut k1 = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(data[offset + 8..offset + 16].try_into().unwrap());

        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 = (h1 ^ k1).rotate_left(27).wrapping_add(h2);
        h1 = h1.wrapping_mul(5).wrapping_add(0x52dce729);
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 = (h2 ^ k2).rotate_left(31).wrapping_add(h1);
        h2 = h2.wrapping_mul(5).wrapping_add(0x38495ab5);

        offset += 16;
    }

    if offset < data.len() {
        let mut tail = [0u8; 16];
        tail[..data.len() - offset].copy_from_slice(&data[offset..]);
        let mut k1 = u64::from_le_bytes(tail[0..8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(tail[8..16].try_into().unwrap());

        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
    }

    hash[0] = h1 ^ data.len() as u64;
    hash[1] = h2 ^ data.len() as u64;
}

/// Little-endian bytes of a slice of 32-bit integers.
fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Computes the mesh's 128-bit geometry hash over its streams and indices, used
/// to find structurally identical meshes for deduplication.
pub fn hash_mesh(mesh: &mut Mesh) {
    mesh.geometry_hash = [41, 41];

    for stream in &mesh.streams {
        let meta = [stream.ty as i32, stream.index, stream.target];
        hash_update(&mut mesh.geometry_hash, &i32_bytes(&meta));

        if let Some(name) = &stream.custom_name {
            hash_update(&mut mesh.geometry_hash, name.as_bytes());
        }

        let data: Vec<u8> = stream
            .data
            .iter()
            .flat_map(|a| a.f.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        hash_update(&mut mesh.geometry_hash, &data);
    }

    if !mesh.indices.is_empty() {
        let indices: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        hash_update(&mut mesh.geometry_hash, &indices);
    }

    let meta = [
        mesh.streams.len() as i32,
        if mesh.streams.is_empty() {
            0
        } else {
            mesh.streams[0].data.len() as i32
        },
        mesh.indices.len() as i32,
        mesh.ty as i32,
    ];
    hash_update(&mut mesh.geometry_hash, &i32_bytes(&meta));
}

/// Runs the full per-primitive processing pipeline appropriate to the mesh's
/// topology.
pub fn process_mesh(mesh: &mut Mesh, settings: &Settings) {
    match mesh.ty {
        PrimitiveType::Points => {
            simplify_point_mesh(mesh, settings.simplify_ratio);
            sort_point_mesh(mesh);
        }
        PrimitiveType::Lines => {}
        PrimitiveType::Triangles => {
            filter_bones(mesh);
            reindex_mesh(mesh, settings.quantize && !settings.nrm_float);
            filter_triangles(mesh);

            if settings.simplify_ratio < 1.0 {
                let error = if settings.simplify_scaled {
                    settings.simplify_error / mesh.quality
                } else {
                    settings.simplify_error
                };
                simplify_mesh(
                    mesh,
                    settings.simplify_ratio,
                    error,
                    settings.simplify_attributes,
                    settings.simplify_aggressive,
                    settings.simplify_lock_borders,
                    settings.simplify_permissive,
                );
            }

            optimize_mesh(mesh, settings.compressmore);
        }
        _ => {}
    }
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn gp_reindex_mesh(
            num_streams: i32,
            types: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            quantize_tbn: i32,
            out_indices: *mut u32,
            out_data: *mut f32,
            out_vertices: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_optimize_mesh(
            num_streams: i32,
            types: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            compressmore: i32,
            out_indices: *mut u32,
            out_data: *mut f32,
            out_vertices: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_simplify_mesh(
            num_streams: i32,
            types: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            threshold: f32,
            error: f32,
            attributes: i32,
            aggressive: i32,
            lock_borders: i32,
            permissive: i32,
            out_indices: *mut u32,
            out_data: *mut f32,
            out_vertices: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_process_mesh(
            num_streams: i32,
            types: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            prim_type: i32,
            simplify_ratio: f32,
            simplify_error: f32,
            flags: *const i32,
            quality: f32,
            targets_count: i32,
            out_indices: *mut u32,
            out_data: *mut f32,
            out_vertices: *mut i32,
            out_streams: *mut i32,
        ) -> i32;
        fn gp_filter_bones(
            num_streams: i32,
            types: *const i32,
            set_indices: *const i32,
            data: *const f32,
            vertices: i32,
            out_types: *mut i32,
            out_set_indices: *mut i32,
            out_data: *mut f32,
            out_streams: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_hash_mesh(
            num_streams: i32,
            types: *const i32,
            set_indices: *const i32,
            targets: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            out_hash: *mut u64,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_merge_meshes(
            num_streams: i32,
            types: *const i32,
            tgt_data: *const f32,
            tgt_vertices: i32,
            tgt_indices: *const u32,
            tgt_index_count: i32,
            src_data: *const f32,
            src_vertices: i32,
            src_indices: *const u32,
            src_index_count: i32,
            out_indices: *mut u32,
            out_data: *mut f32,
            out_vertices: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_generate_tangents(
            num_streams: i32,
            types: *const i32,
            set_indices: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            texcoord: i32,
            out_types: *mut i32,
            out_set_indices: *mut i32,
            out_data: *mut f32,
            out_indices: *mut u32,
            out_vertices: *mut i32,
            out_streams: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_transform_mesh(
            num_streams: i32,
            types: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            transform: *const f32,
            prim_type: i32,
            out_data: *mut f32,
            out_indices: *mut u32,
        ) -> i32;
        fn gp_compute_mesh_quality(
            num_meshes: i32,
            vertex_counts: *const i32,
            pos_data: *const f32,
            instance_counts: *const i32,
            instance_data: *const f32,
            out_quality: *mut f32,
        );
        fn gp_filter_empty_meshes(
            num: i32,
            has_streams: *const i32,
            vertex_counts: *const i32,
            index_counts: *const i32,
            prim_types: *const i32,
            out_kept: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_filter_streams(
            num_streams: i32,
            types: *const i32,
            indices: *const i32,
            targets: *const i32,
            vertices: i32,
            data: *const f32,
            has_skin: i32,
            prim_type: i32,
            mask: u32,
            unlit: i32,
            needs_tangents: i32,
            out_kept: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_dedup_meshes(
            num: i32,
            geom_ids: *const i32,
            scenes: *const i32,
            materials: *const i32,
            skins: *const i32,
            node_counts: *const i32,
            node_data: *const i32,
            instance_counts: *const i32,
            out_streams_empty: *mut i32,
            out_geom_dup: *mut i32,
            out_node_counts: *mut i32,
            out_nodes: *mut i32,
            out_instance_counts: *mut i32,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_merge_mesh_instances(
            num_streams: i32,
            types: *const i32,
            data: *const f32,
            vertices: i32,
            indices: *const u32,
            index_count: i32,
            num_nodes: i32,
            node_matrices: *const f32,
            prim_type: i32,
            out_data: *mut f32,
            out_indices: *mut u32,
            out_vertices: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_detach_mesh(
            num_nodes: i32,
            node_matrices: *const f32,
            node_parent: *const i32,
            node_animated: *const i32,
            node_scene: *const i32,
            mesh_num_nodes: i32,
            mesh_nodes: *const i32,
            mesh_skin: i32,
            mesh_targets: i32,
            mesh_geometry_duplicate: i32,
            mesh_material: i32,
            has_volume: i32,
            thickness: f32,
            vertex_count: i32,
            pos_data: *const f32,
            keep_nodes: i32,
            mesh_merge: i32,
            mesh_instancing: i32,
            out_num_instances: *mut i32,
            out_instance_transforms: *mut f32,
            out_instance_colors: *mut f32,
            out_num_nodes_remaining: *mut i32,
            out_scene: *mut i32,
            out_vertex_count: *mut i32,
            out_pos_data: *mut f32,
        );
        #[allow(clippy::too_many_arguments)]
        fn gp_merge_meshes_list(
            num: i32,
            scenes: *const i32,
            materials: *const i32,
            skins: *const i32,
            node_counts: *const i32,
            vertex_counts: *const i32,
            keep_nodes: i32,
            out_streams_empty: *mut i32,
            out_vertex_counts: *mut i32,
            out_pos: *mut f32,
        );
    }

    /// Builds a mesh of position/normal/texcoord streams whose vertices draw
    /// from a small unique pool, so that welding has duplicates to collapse.
    fn random_mesh(rng: &mut ChaCha8Rng) -> Mesh {
        let vertices = rng.gen_range(4..24);
        let unique = rng.gen_range(2..=vertices);
        let pool: Vec<[f32; 8]> = (0..unique)
            .map(|_| std::array::from_fn(|_| rng.gen_range(-2.0..2.0)))
            .collect();
        let ids: Vec<usize> = (0..vertices).map(|_| rng.gen_range(0..unique)).collect();

        let make = |range: std::ops::Range<usize>| -> Vec<Attr> {
            ids.iter()
                .map(|&id| {
                    let mut f = [0.0f32; 4];
                    for (slot, src) in f.iter_mut().zip(pool[id][range.clone()].iter()) {
                        *slot = *src;
                    }
                    Attr { f }
                })
                .collect()
        };

        let streams = vec![
            Stream {
                ty: AttributeType::Position,
                index: 0,
                target: 0,
                custom_name: None,
                data: make(0..3),
            },
            Stream {
                ty: AttributeType::Normal,
                index: 0,
                target: 0,
                custom_name: None,
                data: make(3..6),
            },
            Stream {
                ty: AttributeType::Texcoord,
                index: 0,
                target: 0,
                custom_name: None,
                data: make(6..8),
            },
        ];

        let triangles = rng.gen_range(1..12);
        let indices: Vec<u32> = (0..triangles * 3)
            .map(|_| rng.gen_range(0..vertices) as u32)
            .collect();

        Mesh {
            ty: PrimitiveType::Triangles,
            streams,
            indices,
            ..Default::default()
        }
    }

    /// Concatenates every stream's attribute components into one flat `[f32]`,
    /// the input layout the oracle FFI functions read.
    fn flatten_streams(mesh: &Mesh) -> Vec<f32> {
        let mut data = Vec::new();
        for s in &mesh.streams {
            for a in &s.data {
                data.extend_from_slice(&a.f);
            }
        }
        data
    }

    /// Confirms the Rust mesh matches the oracle's output mesh bit for bit.
    fn assert_same(rust: &Mesh, out_indices: &[u32], out_data: &[f32], out_vertices: usize) {
        assert_eq!(rust.indices, out_indices, "indices");
        assert_eq!(rust.streams[0].data.len(), out_vertices, "vertex count");
        let flat = flatten_streams(rust);
        let oracle: Vec<f32> = out_data[..rust.streams.len() * out_vertices * 4].to_vec();
        assert_eq!(flat.len(), oracle.len(), "stream length");
        for (a, b) in flat.iter().zip(oracle.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "stream value");
        }
    }

    /// Welding vertices identical across all base streams and rewriting the
    /// index buffer, with the packed 8-bit TBN key path toggled on and off,
    /// reproduces the oracle.
    #[test]
    fn reindex_mesh_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(400);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];
        let targets = [0i32; 3];

        for _ in 0..4000 {
            let mut mesh = random_mesh(&mut rng);
            let quantize_tbn = rng.gen_bool(0.5);
            let data = flatten_streams(&mesh);
            let vertices = mesh.streams[0].data.len();
            let index_count = mesh.indices.len();

            let mut out_indices = vec![0u32; index_count];
            let mut out_data = vec![0.0f32; 3 * vertices * 4];
            let mut out_vertices = 0i32;
            let indices = mesh.indices.clone();
            unsafe {
                gp_reindex_mesh(
                    3,
                    types.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    vertices as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    quantize_tbn as i32,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                );
            }

            reindex_mesh(&mut mesh, quantize_tbn);
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// Vertex-cache then vertex-fetch reordering, over both the plain and strip
    /// (`compressmore`) paths, reproduces the oracle's indices and vertex data.
    #[test]
    fn optimize_mesh_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(401);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];
        let targets = [0i32; 3];

        for _ in 0..4000 {
            let mut mesh = random_mesh(&mut rng);
            let compressmore = rng.gen_bool(0.5);
            let data = flatten_streams(&mesh);
            let vertices = mesh.streams[0].data.len();
            let index_count = mesh.indices.len();

            let mut out_indices = vec![0u32; index_count];
            let mut out_data = vec![0.0f32; 3 * vertices * 4];
            let mut out_vertices = 0i32;
            let indices = mesh.indices.clone();
            unsafe {
                gp_optimize_mesh(
                    3,
                    types.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    vertices as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    compressmore as i32,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                );
            }

            optimize_mesh(&mut mesh, compressmore);
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// Simplification over random threshold, error, and the attribute,
    /// aggressive, lock-border, and permissive flags reproduces the oracle;
    /// meshes are welded first so the topology is connected enough to collapse.
    #[test]
    fn simplify_mesh_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(402);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];
        let targets = [0i32; 3];

        for _ in 0..4000 {
            let mut mesh = random_mesh(&mut rng);
            // Weld first so the topology is connected enough to simplify.
            reindex_mesh(&mut mesh, false);
            filter_triangles(&mut mesh);
            if mesh.indices.is_empty() {
                continue;
            }

            let threshold = rng.gen_range(0.1..1.0);
            let error = rng.gen_range(0.01..0.5);
            let attributes = rng.gen_bool(0.5);
            let aggressive = rng.gen_bool(0.5);
            let lock_borders = rng.gen_bool(0.3);
            let permissive = rng.gen_bool(0.5);

            let data = flatten_streams(&mesh);
            let vertices = mesh.streams[0].data.len();
            let index_count = mesh.indices.len();

            let mut out_indices = vec![0u32; index_count];
            let mut out_data = vec![0.0f32; 3 * vertices * 2 * 4];
            let mut out_vertices = 0i32;
            let indices = mesh.indices.clone();
            let n = unsafe {
                gp_simplify_mesh(
                    3,
                    types.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    vertices as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    threshold,
                    error,
                    attributes as i32,
                    aggressive as i32,
                    lock_borders as i32,
                    permissive as i32,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                )
            };
            out_indices.truncate(n as usize);

            simplify_mesh(
                &mut mesh,
                threshold,
                error,
                attributes,
                aggressive,
                lock_borders,
                permissive,
            );
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// The full triangle pipeline (bone filter, reindex, degenerate-triangle
    /// drop, optional simplify, cache and fetch optimize) reproduces the
    /// oracle's indices, vertex data, and surviving stream count under random
    /// settings.
    #[test]
    fn process_mesh_triangles_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(403);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];
        let targets = [0i32; 3];

        for _ in 0..4000 {
            let mut mesh = random_mesh(&mut rng);

            let simplify_ratio = if rng.gen_bool(0.5) {
                1.0
            } else {
                rng.gen_range(0.1..1.0)
            };
            let simplify_error = rng.gen_range(0.01..0.3);
            let flags = [
                rng.gen_bool(0.5) as i32, // quantize
                rng.gen_bool(0.5) as i32, // nrm_float
                0,                        // simplify_scaled (avoid divide by quality=0)
                rng.gen_bool(0.5) as i32, // simplify_attributes
                rng.gen_bool(0.5) as i32, // simplify_aggressive
                rng.gen_bool(0.3) as i32, // simplify_lock_borders
                rng.gen_bool(0.5) as i32, // simplify_permissive
                rng.gen_bool(0.5) as i32, // compressmore
            ];

            let data = flatten_streams(&mesh);
            let vertices = mesh.streams[0].data.len();
            let index_count = mesh.indices.len();

            let mut out_indices = vec![0u32; index_count];
            let mut out_data = vec![0.0f32; 3 * vertices * 2 * 4];
            let mut out_vertices = 0i32;
            let mut out_streams = 0i32;
            let indices = mesh.indices.clone();
            let n = unsafe {
                gp_process_mesh(
                    3,
                    types.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    vertices as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    PrimitiveType::Triangles as i32,
                    simplify_ratio,
                    simplify_error,
                    flags.as_ptr(),
                    1.0,
                    0,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                    &mut out_streams,
                )
            };
            out_indices.truncate(n as usize);

            let settings = Settings {
                simplify_ratio,
                simplify_error,
                quantize: flags[0] != 0,
                nrm_float: flags[1] != 0,
                simplify_scaled: false,
                simplify_attributes: flags[3] != 0,
                simplify_aggressive: flags[4] != 0,
                simplify_lock_borders: flags[5] != 0,
                simplify_permissive: flags[6] != 0,
                compressmore: flags[7] != 0,
                ..Default::default()
            };
            process_mesh(&mut mesh, &settings);
            assert_eq!(mesh.streams.len(), out_streams as usize, "stream count");
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// The point pipeline (decimate then spatial sort) reproduces the oracle,
    /// with positions kept distinct so the sort order is unambiguous.
    #[test]
    fn process_mesh_points_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(404);
        let types = [AttributeType::Position as i32, AttributeType::Color as i32];
        let targets = [0i32; 2];

        for _ in 0..3000 {
            // Distinct positions keep the spatial sort order unambiguous.
            let n = rng.gen_range(2..30);
            let positions: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: [
                        rng.gen_range(-5.0..5.0),
                        rng.gen_range(-5.0..5.0),
                        rng.gen_range(-5.0..5.0),
                        0.0,
                    ],
                })
                .collect();
            let colors: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| rng.gen_range(0.0..1.0)),
                })
                .collect();
            let streams = vec![
                Stream {
                    ty: AttributeType::Position,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: positions,
                },
                Stream {
                    ty: AttributeType::Color,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: colors,
                },
            ];
            let mut mesh = Mesh {
                ty: PrimitiveType::Points,
                streams,
                indices: Vec::new(),
                ..Default::default()
            };

            let simplify_ratio = if rng.gen_bool(0.4) {
                1.0
            } else {
                rng.gen_range(0.1..1.0)
            };
            let flags = [0i32; 8];
            let data = flatten_streams(&mesh);

            let mut out_indices = vec![0u32; 1];
            let mut out_data = vec![0.0f32; 2 * n * 4];
            let mut out_vertices = 0i32;
            let mut out_streams = 0i32;
            unsafe {
                gp_process_mesh(
                    2,
                    types.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    n as i32,
                    [0u32].as_ptr(),
                    0,
                    PrimitiveType::Points as i32,
                    simplify_ratio,
                    0.0,
                    flags.as_ptr(),
                    0.0,
                    0,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                    &mut out_streams,
                );
            }

            let settings = Settings {
                simplify_ratio,
                ..Default::default()
            };
            process_mesh(&mut mesh, &settings);
            assert_same(&mesh, &[], &out_data, out_vertices as usize);
        }
    }

    /// Collapsing two joint and weight sets to the four strongest influences
    /// per vertex, sorted by weight, reproduces the oracle's kept streams and
    /// values; the weights are distinct to avoid sort ties.
    #[test]
    fn filter_bones_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(405);
        // Two influence sets: JOINTS_0/WEIGHTS_0 and JOINTS_1/WEIGHTS_1.
        let types = [
            AttributeType::Position as i32,
            AttributeType::Joints as i32,
            AttributeType::Weights as i32,
            AttributeType::Joints as i32,
            AttributeType::Weights as i32,
        ];
        let set_indices = [0i32, 0, 0, 1, 1];

        for _ in 0..3000 {
            let n = rng.gen_range(1..16);
            let position: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: [
                        rng.gen_range(-5.0..5.0),
                        rng.gen_range(-5.0..5.0),
                        rng.gen_range(-5.0..5.0),
                        0.0,
                    ],
                })
                .collect();
            // Joints are small integer ids; weights are distinct to avoid sort ties.
            let mut next = 0.0f32;
            let joints0: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| rng.gen_range(0..50) as f32),
                })
                .collect();
            let joints1: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| rng.gen_range(0..50) as f32),
                })
                .collect();
            let weights0: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| {
                        next += 1.0;
                        next
                    }),
                })
                .collect();
            let weights1: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: std::array::from_fn(|_| {
                        next += 1.0;
                        next
                    }),
                })
                .collect();

            let streams = vec![
                Stream {
                    ty: AttributeType::Position,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: position,
                },
                Stream {
                    ty: AttributeType::Joints,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: joints0,
                },
                Stream {
                    ty: AttributeType::Weights,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: weights0,
                },
                Stream {
                    ty: AttributeType::Joints,
                    index: 1,
                    target: 0,
                    custom_name: None,
                    data: joints1,
                },
                Stream {
                    ty: AttributeType::Weights,
                    index: 1,
                    target: 0,
                    custom_name: None,
                    data: weights1,
                },
            ];
            let mut mesh = Mesh {
                ty: PrimitiveType::Triangles,
                streams,
                ..Default::default()
            };

            let data = flatten_streams(&mesh);
            let mut out_types = vec![0i32; 5];
            let mut out_set = vec![0i32; 5];
            let mut out_data = vec![0.0f32; 5 * n * 4];
            let mut out_streams = 0i32;
            unsafe {
                gp_filter_bones(
                    5,
                    types.as_ptr(),
                    set_indices.as_ptr(),
                    data.as_ptr(),
                    n as i32,
                    out_types.as_mut_ptr(),
                    out_set.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_streams,
                );
            }

            filter_bones(&mut mesh);
            assert_eq!(
                mesh.streams.len(),
                out_streams as usize,
                "kept stream count"
            );
            let flat = flatten_streams(&mesh);
            let oracle = &out_data[..mesh.streams.len() * n * 4];
            for (a, b) in flat.iter().zip(oracle.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "bone stream value");
            }
        }
    }

    /// The 128-bit geometry hash over stream metadata, names, and data followed
    /// by the indices matches the oracle across varied stream layouts and vertex
    /// counts.
    #[test]
    fn hash_mesh_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(406);
        let pool = [
            (AttributeType::Position, 0, 0),
            (AttributeType::Normal, 0, 0),
            (AttributeType::Texcoord, 0, 0),
            (AttributeType::Texcoord, 1, 0),
            (AttributeType::Color, 0, 0),
            (AttributeType::Position, 0, 1),
            (AttributeType::Joints, 0, 0),
        ];

        for _ in 0..4000 {
            let num_streams = rng.gen_range(1..=pool.len());
            let n: usize = rng.gen_range(0..12);
            let mut types = Vec::new();
            let mut set_indices = Vec::new();
            let mut targets = Vec::new();
            let mut streams = Vec::new();
            for &(ty, index, target) in pool.iter().take(num_streams) {
                types.push(ty as i32);
                set_indices.push(index);
                targets.push(target);
                let data: Vec<Attr> = (0..n)
                    .map(|_| Attr {
                        f: std::array::from_fn(|_| rng.gen_range(-3.0..3.0)),
                    })
                    .collect();
                streams.push(Stream {
                    ty,
                    index,
                    target,
                    custom_name: None,
                    data,
                });
            }
            let index_count: usize = rng.gen_range(0..15);
            let indices: Vec<u32> = (0..index_count)
                .map(|_| rng.gen_range(0..n.max(1) as u32))
                .collect();

            let mut mesh = Mesh {
                ty: PrimitiveType::Triangles,
                streams,
                indices: indices.clone(),
                ..Default::default()
            };
            let data = flatten_streams(&mesh);

            let mut out_hash = [0u64; 2];
            unsafe {
                gp_hash_mesh(
                    num_streams as i32,
                    types.as_ptr(),
                    set_indices.as_ptr(),
                    targets.as_ptr(),
                    data.as_ptr(),
                    n as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    out_hash.as_mut_ptr(),
                );
            }

            hash_mesh(&mut mesh);
            assert_eq!(mesh.geometry_hash, out_hash, "geometry hash");
        }
    }

    /// Appending one mesh onto another and shifting the appended indices by the
    /// target vertex count reproduces the oracle.
    #[test]
    fn merge_meshes_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(407);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];

        for _ in 0..3000 {
            let mut target = random_mesh(&mut rng);
            let source = random_mesh(&mut rng);

            let tgt_v = target.streams[0].data.len();
            let src_v = source.streams[0].data.len();
            let tgt_data = flatten_streams(&target);
            let src_data = flatten_streams(&source);
            let tgt_idx = target.indices.clone();
            let src_idx = source.indices.clone();

            let mut out_indices = vec![0u32; tgt_idx.len() + src_idx.len()];
            let mut out_data = vec![0.0f32; 3 * (tgt_v + src_v) * 4];
            let mut out_vertices = 0i32;
            let n = unsafe {
                gp_merge_meshes(
                    3,
                    types.as_ptr(),
                    tgt_data.as_ptr(),
                    tgt_v as i32,
                    tgt_idx.as_ptr(),
                    tgt_idx.len() as i32,
                    src_data.as_ptr(),
                    src_v as i32,
                    src_idx.as_ptr(),
                    src_idx.len() as i32,
                    out_indices.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    &mut out_vertices,
                )
            };
            out_indices.truncate(n as usize);

            merge_meshes(&mut target, &source);
            assert_same(&target, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// Generating per-vertex tangents and splitting vertices whose corners
    /// disagree on the tangent frame reproduces the oracle's indices, stream
    /// count, and data.
    #[test]
    fn generate_tangents_matches_oracle() {
        use crate::cgltf::{Document, Material};
        let mut rng = ChaCha8Rng::seed_from_u64(408);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Texcoord as i32,
        ];
        let set_indices = [0i32, 0, 0];

        // Material whose normal map samples texcoord 0, so tangents use UV set 0.
        let mut material = Material::default();
        material.normal_texture.texture = Some(0);
        material.normal_texture.texcoord = 0;
        let doc = Document {
            materials: vec![material],
            ..Default::default()
        };

        for _ in 0..4000 {
            let mut mesh = random_mesh(&mut rng);
            reindex_mesh(&mut mesh, false);
            filter_triangles(&mut mesh);
            if mesh.indices.is_empty() {
                continue;
            }
            mesh.material = Some(0);

            let vertices = mesh.streams[0].data.len();
            let index_count = mesh.indices.len();
            let data = flatten_streams(&mesh);
            let indices = mesh.indices.clone();

            // Output may grow: up to one split per corner, plus the tangent stream.
            let cap_v = vertices + index_count;
            let mut out_types = vec![0i32; 4];
            let mut out_set = vec![0i32; 4];
            let mut out_data = vec![0.0f32; 4 * cap_v * 4];
            let mut out_indices = vec![0u32; index_count];
            let mut out_vertices = 0i32;
            let mut out_streams = 0i32;
            let n = unsafe {
                gp_generate_tangents(
                    3,
                    types.as_ptr(),
                    set_indices.as_ptr(),
                    data.as_ptr(),
                    vertices as i32,
                    indices.as_ptr(),
                    index_count as i32,
                    0,
                    out_types.as_mut_ptr(),
                    out_set.as_mut_ptr(),
                    out_data.as_mut_ptr(),
                    out_indices.as_mut_ptr(),
                    &mut out_vertices,
                    &mut out_streams,
                )
            };
            out_indices.truncate(n as usize);

            generate_tangents(&doc, &mut mesh);

            assert_eq!(mesh.indices, out_indices, "tangent indices");
            assert_eq!(
                mesh.streams.len(),
                out_streams as usize,
                "tangent stream count"
            );
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// Baking a random (often mirroring) transform into positions, normals, and
    /// tangents reproduces the oracle bit for bit, including the tangent
    /// handedness and triangle-winding flips a negative determinant triggers.
    #[test]
    fn transform_mesh_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(409);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Tangent as i32,
        ];

        for _ in 0..4000 {
            let n = rng.gen_range(3..18);
            let position: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: [
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        0.0,
                    ],
                })
                .collect();
            let normal: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: [
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        0.0,
                    ],
                })
                .collect();
            let tangent: Vec<Attr> = (0..n)
                .map(|_| Attr {
                    f: [
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        if rng.gen_bool(0.5) { 1.0 } else { -1.0 },
                    ],
                })
                .collect();
            let streams = vec![
                Stream {
                    ty: AttributeType::Position,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: position,
                },
                Stream {
                    ty: AttributeType::Normal,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: normal,
                },
                Stream {
                    ty: AttributeType::Tangent,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: tangent,
                },
            ];
            let triangles = rng.gen_range(1..6);
            let indices: Vec<u32> = (0..triangles * 3)
                .map(|_| rng.gen_range(0..n as u32))
                .collect();
            let mut mesh = Mesh {
                ty: PrimitiveType::Triangles,
                streams,
                indices: indices.clone(),
                ..Default::default()
            };

            // Column-major affine transform with a random (often mirroring) basis.
            let mut transform = [0.0f32; 16];
            for c in 0..3 {
                for r in 0..3 {
                    transform[c * 4 + r] = rng_range(&mut rng);
                }
            }
            transform[12] = rng_range(&mut rng);
            transform[13] = rng_range(&mut rng);
            transform[14] = rng_range(&mut rng);
            transform[15] = 1.0;

            let data = flatten_streams(&mesh);
            let mut out_data = vec![0.0f32; 3 * n * 4];
            let mut out_indices = vec![0u32; indices.len()];
            unsafe {
                gp_transform_mesh(
                    3,
                    types.as_ptr(),
                    data.as_ptr(),
                    n as i32,
                    indices.as_ptr(),
                    indices.len() as i32,
                    transform.as_ptr(),
                    PrimitiveType::Triangles as i32,
                    out_data.as_mut_ptr(),
                    out_indices.as_mut_ptr(),
                );
            }

            transform_mesh(&mut mesh, &transform);
            assert_eq!(mesh.indices, out_indices, "winding");
            assert_same(&mesh, &out_indices, &out_data, n);
        }
    }

    /// Per-mesh relative quality, from geometry scale times the largest node or
    /// instance transform scale and normalized across all meshes, matches the
    /// oracle.
    #[test]
    fn compute_mesh_quality_matches_oracle() {
        use crate::cgltf::Document;
        use crate::data::Instance;
        let mut rng = ChaCha8Rng::seed_from_u64(410);
        let doc = Document::default();

        for _ in 0..3000 {
            let num_meshes = rng.gen_range(1..6);
            let mut meshes = Vec::new();
            let mut vertex_counts = Vec::new();
            let mut pos_data = Vec::new();
            let mut instance_counts = Vec::new();
            let mut instance_data = Vec::new();

            for _ in 0..num_meshes {
                let vc: usize = rng.gen_range(1..12);
                let positions: Vec<Attr> = (0..vc)
                    .map(|_| Attr {
                        f: [
                            rng_range(&mut rng),
                            rng_range(&mut rng),
                            rng_range(&mut rng),
                            0.0,
                        ],
                    })
                    .collect();
                for a in &positions {
                    pos_data.extend_from_slice(&a.f);
                }
                vertex_counts.push(vc as i32);

                let ic: usize = rng.gen_range(0..3);
                let mut instances = Vec::new();
                for _ in 0..ic {
                    let mut t = [0.0f32; 16];
                    for c in 0..3 {
                        for r in 0..3 {
                            t[c * 4 + r] = rng_range(&mut rng);
                        }
                    }
                    t[12] = rng_range(&mut rng);
                    t[13] = rng_range(&mut rng);
                    t[14] = rng_range(&mut rng);
                    t[15] = 1.0;
                    instance_data.extend_from_slice(&t);
                    instances.push(Instance {
                        transform: t,
                        color: [1.0; 4],
                    });
                }
                instance_counts.push(ic as i32);

                meshes.push(Mesh {
                    ty: PrimitiveType::Triangles,
                    streams: vec![Stream {
                        ty: AttributeType::Position,
                        index: 0,
                        target: 0,
                        custom_name: None,
                        data: positions,
                    }],
                    instances,
                    ..Default::default()
                });
            }

            let mut out_quality = vec![0.0f32; num_meshes];
            unsafe {
                gp_compute_mesh_quality(
                    num_meshes as i32,
                    vertex_counts.as_ptr(),
                    pos_data.as_ptr(),
                    instance_counts.as_ptr(),
                    instance_data.as_ptr(),
                    out_quality.as_mut_ptr(),
                );
            }

            compute_mesh_quality(&doc, &mut meshes);
            for (m, mesh) in meshes.iter().enumerate() {
                assert_eq!(
                    mesh.quality.to_bits(),
                    out_quality[m].to_bits(),
                    "mesh quality"
                );
            }
        }
    }

    /// Dropping meshes with no streams, no vertices, or (for non-point
    /// primitives) no indices keeps exactly the meshes the oracle keeps.
    #[test]
    fn filter_empty_meshes_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(411);
        let prims = [
            PrimitiveType::Triangles,
            PrimitiveType::Points,
            PrimitiveType::Lines,
        ];

        for _ in 0..5000 {
            let num: usize = rng.gen_range(0..8);
            let mut has_streams = Vec::new();
            let mut vertex_counts = Vec::new();
            let mut index_counts = Vec::new();
            let mut prim_types = Vec::new();
            let mut meshes = Vec::new();
            for m in 0..num {
                let hs = rng.gen_bool(0.8);
                let vc: usize = if hs { rng.gen_range(0..5) } else { 0 };
                let ic: usize = rng.gen_range(0..5);
                let prim = prims[rng.gen_range(0..prims.len())];
                has_streams.push(hs as i32);
                vertex_counts.push(vc as i32);
                index_counts.push(ic as i32);
                prim_types.push(prim as i32);

                let streams = if hs {
                    vec![Stream {
                        ty: AttributeType::Position,
                        index: 0,
                        target: 0,
                        custom_name: None,
                        data: vec![Attr::default(); vc],
                    }]
                } else {
                    Vec::new()
                };
                meshes.push(Mesh {
                    ty: prim,
                    scene: m as i32,
                    streams,
                    indices: vec![0u32; ic],
                    ..Default::default()
                });
            }

            let mut out_kept = vec![0i32; num.max(1)];
            let kept = unsafe {
                gp_filter_empty_meshes(
                    num as i32,
                    has_streams.as_ptr(),
                    vertex_counts.as_ptr(),
                    index_counts.as_ptr(),
                    prim_types.as_ptr(),
                    out_kept.as_mut_ptr(),
                )
            };
            out_kept.truncate(kept as usize);

            filter_empty_meshes(&mut meshes);
            let rust_kept: Vec<i32> = meshes.iter().map(|m| m.scene).collect();
            assert_eq!(rust_kept, out_kept, "surviving meshes");
        }
    }

    /// A random `f32` in `[-3, 3)`, the shared range for generated coordinates
    /// and transform-matrix entries.
    fn rng_range(rng: &mut ChaCha8Rng) -> f32 {
        rng.gen_range(-3.0..3.0)
    }

    /// Baking a mesh's per-node placements into one concatenated copy per node,
    /// with tangent handedness accumulating across the reused buffer, reproduces
    /// the oracle and clears the node list.
    #[test]
    fn merge_mesh_instances_matches_oracle() {
        use crate::cgltf::{Document, Node};
        let mut rng = ChaCha8Rng::seed_from_u64(413);
        let types = [
            AttributeType::Position as i32,
            AttributeType::Normal as i32,
            AttributeType::Tangent as i32,
        ];

        for _ in 0..3000 {
            let mut mesh = random_mesh(&mut rng);
            // random_mesh has pos/nrm/uv; replace uv with tangent to exercise handedness
            mesh.streams[2] = Stream {
                ty: AttributeType::Tangent,
                index: 0,
                target: 0,
                custom_name: None,
                data: (0..mesh.streams[0].data.len())
                    .map(|_| Attr {
                        f: [
                            rng_range(&mut rng),
                            rng_range(&mut rng),
                            rng_range(&mut rng),
                            if rng.gen_bool(0.5) { 1.0 } else { -1.0 },
                        ],
                    })
                    .collect(),
            };

            let num_nodes: usize = rng.gen_range(1..4);
            let mut node_matrices = Vec::new();
            let mut nodes = Vec::new();
            for i in 0..num_nodes {
                let mut t = [0.0f32; 16];
                for c in 0..3 {
                    for r in 0..3 {
                        t[c * 4 + r] = rng_range(&mut rng);
                    }
                }
                t[12] = rng_range(&mut rng);
                t[13] = rng_range(&mut rng);
                t[14] = rng_range(&mut rng);
                t[15] = 1.0;
                node_matrices.extend_from_slice(&t);
                nodes.push(Node {
                    parent: None,
                    has_matrix: true,
                    matrix: t,
                    ..Default::default()
                });
                let _ = i;
            }
            let doc = Document {
                nodes,
                ..Default::default()
            };
            mesh.nodes = (0..num_nodes).collect();

            let base_v = mesh.streams[0].data.len();
            let base_i = mesh.indices.len();
            let data = flatten_streams(&mesh);
            let indices = mesh.indices.clone();

            let mut out_data = vec![0.0f32; 3 * base_v * num_nodes * 4];
            let mut out_indices = vec![0u32; base_i * num_nodes];
            let mut out_vertices = 0i32;
            let n = unsafe {
                gp_merge_mesh_instances(
                    3,
                    types.as_ptr(),
                    data.as_ptr(),
                    base_v as i32,
                    indices.as_ptr(),
                    base_i as i32,
                    num_nodes as i32,
                    node_matrices.as_ptr(),
                    PrimitiveType::Triangles as i32,
                    out_data.as_mut_ptr(),
                    out_indices.as_mut_ptr(),
                    &mut out_vertices,
                )
            };
            out_indices.truncate(n as usize);

            merge_mesh_instances(&doc, &mut mesh);
            assert!(mesh.nodes.is_empty(), "nodes cleared");
            assert_eq!(mesh.indices, out_indices, "instanced indices");
            assert_same(&mesh, &out_indices, &out_data, out_vertices as usize);
        }
    }

    /// The detach decision (guarded by skin, morph targets, animation,
    /// cross-scene sharing, geometry duplication, volume thickness, and the
    /// keep-nodes, merge, and instancing settings) reproduces the oracle's
    /// instances, remaining node count, scene, and baked positions.
    #[test]
    fn detach_mesh_matches_oracle() {
        use crate::cgltf::{Document, Material, Node, Volume};
        use crate::data::NodeInfo;
        let mut rng = ChaCha8Rng::seed_from_u64(414);

        for _ in 0..40000 {
            let num_nodes: usize = rng.gen_range(1..6);
            let mut node_matrices = Vec::new();
            let mut node_parent = Vec::new();
            let mut node_animated = Vec::new();
            let mut node_scene = Vec::new();
            let mut nodes = Vec::new();
            let mut node_infos = Vec::new();
            for i in 0..num_nodes {
                let mut t = [0.0f32; 16];
                for c in 0..3 {
                    for r in 0..3 {
                        t[c * 4 + r] = rng_range(&mut rng);
                    }
                }
                t[12] = rng_range(&mut rng);
                t[13] = rng_range(&mut rng);
                t[14] = rng_range(&mut rng);
                t[15] = 1.0;
                node_matrices.extend_from_slice(&t);
                let parent: i32 = if i == 0 || rng.gen_bool(0.5) {
                    -1
                } else {
                    rng.gen_range(0..i as i32)
                };
                node_parent.push(parent);
                let animated = rng.gen_bool(0.3);
                let scene: i32 = rng.gen_range(-1..3);
                node_animated.push(animated as i32);
                node_scene.push(scene);
                nodes.push(Node {
                    parent: if parent < 0 {
                        None
                    } else {
                        Some(parent as usize)
                    },
                    has_matrix: true,
                    matrix: t,
                    ..Default::default()
                });
                node_infos.push(NodeInfo {
                    animated,
                    scene,
                    ..Default::default()
                });
            }

            let mesh_material: i32 = if rng.gen_bool(0.5) { 0 } else { -1 };
            let has_volume = rng.gen_bool(0.5);
            let thickness = [0.0f32, 0.5][rng.gen_range(0..2)];
            let materials = if mesh_material >= 0 {
                vec![Material {
                    has_volume,
                    volume: Volume {
                        thickness_factor: thickness,
                        ..Default::default()
                    },
                    ..Default::default()
                }]
            } else {
                Vec::new()
            };

            let doc = Document {
                nodes,
                materials,
                ..Default::default()
            };

            let mesh_num_nodes: usize = rng.gen_range(1..num_nodes.min(4) + 1);
            let mesh_nodes: Vec<usize> = (0..mesh_num_nodes)
                .map(|_| rng.gen_range(0..num_nodes))
                .collect();
            let mesh_skin = rng.gen_bool(0.2);
            let mesh_targets: usize = if rng.gen_bool(0.2) {
                rng.gen_range(1..4)
            } else {
                0
            };
            let geometry_duplicate = rng.gen_bool(0.3);
            let vc: usize = rng.gen_range(1..8);
            let pos: Vec<Attr> = (0..vc)
                .map(|_| Attr {
                    f: [
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        rng_range(&mut rng),
                        0.0,
                    ],
                })
                .collect();
            let mut pos_flat = Vec::new();
            for a in &pos {
                pos_flat.extend_from_slice(&a.f);
            }

            let mut mesh = Mesh {
                ty: PrimitiveType::Triangles,
                scene: 0,
                material: if mesh_material < 0 {
                    None
                } else {
                    Some(mesh_material as usize)
                },
                skin: if mesh_skin { Some(0) } else { None },
                targets: mesh_targets,
                geometry_duplicate,
                nodes: mesh_nodes.clone(),
                streams: vec![Stream {
                    ty: AttributeType::Position,
                    index: 0,
                    target: 0,
                    custom_name: None,
                    data: pos,
                }],
                ..Default::default()
            };

            let keep_nodes = rng.gen_bool(0.2);
            let mesh_merge = rng.gen_bool(0.5);
            let mesh_instancing = rng.gen_bool(0.5);
            let settings = Settings {
                keep_nodes,
                mesh_merge,
                mesh_instancing,
                ..Default::default()
            };

            detach_mesh(&doc, &mut mesh, &node_infos, &settings);

            let mesh_nodes_i: Vec<i32> = mesh_nodes.iter().map(|&x| x as i32).collect();
            let mut out_num_instances = 0i32;
            let mut out_xforms = vec![0.0f32; mesh_num_nodes * 16];
            let mut out_colors = vec![0.0f32; mesh_num_nodes * 4];
            let mut out_remaining = 0i32;
            let mut out_scene = 0i32;
            let mut out_vc = 0i32;
            let mut out_pos = vec![0.0f32; vc * mesh_num_nodes * 4];
            unsafe {
                gp_detach_mesh(
                    num_nodes as i32,
                    node_matrices.as_ptr(),
                    node_parent.as_ptr(),
                    node_animated.as_ptr(),
                    node_scene.as_ptr(),
                    mesh_num_nodes as i32,
                    mesh_nodes_i.as_ptr(),
                    mesh_skin as i32,
                    mesh_targets as i32,
                    geometry_duplicate as i32,
                    mesh_material,
                    has_volume as i32,
                    thickness,
                    vc as i32,
                    pos_flat.as_ptr(),
                    keep_nodes as i32,
                    mesh_merge as i32,
                    mesh_instancing as i32,
                    &mut out_num_instances,
                    out_xforms.as_mut_ptr(),
                    out_colors.as_mut_ptr(),
                    &mut out_remaining,
                    &mut out_scene,
                    &mut out_vc,
                    out_pos.as_mut_ptr(),
                );
            }

            assert_eq!(
                mesh.instances.len() as i32,
                out_num_instances,
                "num instances"
            );
            for (j, inst) in mesh.instances.iter().enumerate() {
                for k in 0..16 {
                    assert_eq!(
                        inst.transform[k].to_bits(),
                        out_xforms[j * 16 + k].to_bits(),
                        "instance {j} transform {k}"
                    );
                }
                for k in 0..4 {
                    assert_eq!(
                        inst.color[k].to_bits(),
                        out_colors[j * 4 + k].to_bits(),
                        "instance {j} color {k}"
                    );
                }
            }
            assert_eq!(mesh.nodes.len() as i32, out_remaining, "remaining nodes");
            assert_eq!(mesh.scene, out_scene, "scene");
            assert_eq!(mesh.streams[0].data.len() as i32, out_vc, "vertex count");
            for i in 0..mesh.streams[0].data.len() {
                for k in 0..4 {
                    assert_eq!(
                        mesh.streams[0].data[i].f[k].to_bits(),
                        out_pos[i * 4 + k].to_bits(),
                        "pos {i} {k}"
                    );
                }
            }
        }
    }

    /// Stream removal (unused texcoord sets, unlit normals, unneeded tangents,
    /// skinless bone data, constant colors, non-varying morph normals and
    /// tangents, and constant point normals) keeps exactly the streams the
    /// oracle keeps.
    #[test]
    fn filter_streams_matches_oracle() {
        use crate::data::MaterialInfo;
        let mut rng = ChaCha8Rng::seed_from_u64(415);

        // (type, set index, morph target)
        let descriptors = [
            (AttributeType::Position, 0, 0),
            (AttributeType::Normal, 0, 0),
            (AttributeType::Tangent, 0, 0),
            (AttributeType::Texcoord, 0, 0),
            (AttributeType::Texcoord, 1, 0),
            (AttributeType::Texcoord, 2, 0),
            (AttributeType::Color, 0, 0),
            (AttributeType::Joints, 0, 0),
            (AttributeType::Weights, 0, 0),
            (AttributeType::Normal, 0, 1),
            (AttributeType::Tangent, 0, 1),
        ];

        for _ in 0..5000 {
            let v: usize = rng.gen_range(1..5);
            let mut types = Vec::new();
            let mut indices = Vec::new();
            let mut targets = Vec::new();
            let mut data = Vec::new();
            let mut streams = Vec::new();

            for &(ty, index, target) in descriptors.iter() {
                if !rng.gen_bool(0.6) {
                    continue;
                }
                let tag = streams.len();
                // Constant streams exercise the color==1 / morph==0 / point-normal paths.
                let base: [f32; 4] = if rng.gen_bool(0.5) {
                    match rng.gen_range(0..3) {
                        0 => [1.0, 1.0, 1.0, 1.0],
                        1 => [0.0, 0.0, 0.0, 0.0],
                        _ => std::array::from_fn(|_| rng.gen_range(-2.0..2.0)),
                    }
                } else {
                    [0.0; 4]
                };
                let constant = rng.gen_bool(0.5);
                let attrs: Vec<Attr> = (0..v)
                    .map(|_| {
                        if constant {
                            Attr { f: base }
                        } else {
                            Attr {
                                f: std::array::from_fn(|k| base[k] + rng.gen_range(-2.0..2.0)),
                            }
                        }
                    })
                    .collect();
                for a in &attrs {
                    data.extend_from_slice(&a.f);
                }
                types.push(ty as i32);
                indices.push(index);
                targets.push(target);
                streams.push(Stream {
                    ty,
                    index,
                    target,
                    custom_name: Some(tag.to_string()),
                    data: attrs,
                });
            }
            if streams.is_empty() {
                continue;
            }

            let mask: u32 = rng.gen_range(0..8);
            let unlit = rng.gen_bool(0.5);
            let needs_tangents = rng.gen_bool(0.5);
            let has_skin = rng.gen_bool(0.5);
            let is_points = rng.gen_bool(0.5);
            let prim = if is_points {
                PrimitiveType::Points
            } else {
                PrimitiveType::Triangles
            };

            let mut out_kept = vec![0i32; streams.len()];
            let kept = unsafe {
                gp_filter_streams(
                    streams.len() as i32,
                    types.as_ptr(),
                    indices.as_ptr(),
                    targets.as_ptr(),
                    v as i32,
                    data.as_ptr(),
                    has_skin as i32,
                    prim as i32,
                    mask,
                    unlit as i32,
                    needs_tangents as i32,
                    out_kept.as_mut_ptr(),
                )
            };
            out_kept.truncate(kept as usize);

            let mut mesh = Mesh {
                ty: prim,
                skin: if has_skin { Some(0) } else { None },
                streams,
                ..Default::default()
            };
            let mi = MaterialInfo {
                texture_set_mask: mask,
                unlit,
                needs_tangents,
                ..Default::default()
            };
            filter_streams(&mut mesh, &mi);

            let rust_kept: Vec<i32> = mesh
                .streams
                .iter()
                .map(|s| s.custom_name.as_ref().unwrap().parse().unwrap())
                .collect();
            assert_eq!(rust_kept, out_kept, "surviving streams");
        }
    }

    /// Concatenating each run of compatible meshes into the first of the run and
    /// emptying the absorbed meshes reproduces the oracle's per-mesh vertex data
    /// and empty-stream flags.
    #[test]
    fn merge_meshes_list_matches_oracle() {
        use crate::cgltf::{Document, Node};
        let mut rng = ChaCha8Rng::seed_from_u64(414);

        for _ in 0..4000 {
            let num: usize = rng.gen_range(1..8);
            let keep_nodes = rng.gen_bool(0.5);
            let settings = Settings {
                keep_nodes,
                ..Default::default()
            };

            let mut scenes = Vec::new();
            let mut materials = Vec::new();
            let mut skins = Vec::new();
            let mut node_counts = Vec::new();
            let mut vertex_counts = Vec::new();
            let mut meshes = Vec::new();
            let mut next_node = 0usize;
            let mut nodes: Vec<Node> = Vec::new();

            for m in 0..num {
                let scene: i32 = rng.gen_range(0..2);
                let material: i32 = rng.gen_range(-1..2);
                let skin: i32 = rng.gen_range(-1..2);
                let nc: usize = rng.gen_range(0..3);
                let vc: usize = rng.gen_range(1..5);
                scenes.push(scene);
                materials.push(material);
                skins.push(skin);
                node_counts.push(nc as i32);
                vertex_counts.push(vc as i32);

                // Transform-free, unparented nodes are always mergeable.
                let mut node_ids = Vec::new();
                for _ in 0..nc {
                    nodes.push(Node::default());
                    node_ids.push(next_node);
                    next_node += 1;
                }

                meshes.push(Mesh {
                    ty: PrimitiveType::Triangles,
                    scene,
                    material: if material < 0 {
                        None
                    } else {
                        Some(material as usize)
                    },
                    skin: if skin < 0 { None } else { Some(skin as usize) },
                    streams: vec![Stream {
                        ty: AttributeType::Position,
                        index: 0,
                        target: 0,
                        custom_name: None,
                        data: vec![
                            Attr {
                                f: [m as f32, 0.0, 0.0, 0.0]
                            };
                            vc
                        ],
                    }],
                    nodes: node_ids,
                    ..Default::default()
                });
            }

            let doc = Document {
                nodes,
                ..Default::default()
            };
            let total_v: usize = vertex_counts.iter().map(|&v| v as usize).sum();

            let mut out_streams_empty = vec![0i32; num];
            let mut out_vertex_counts = vec![0i32; num];
            let mut out_pos = vec![0.0f32; total_v];
            unsafe {
                gp_merge_meshes_list(
                    num as i32,
                    scenes.as_ptr(),
                    materials.as_ptr(),
                    skins.as_ptr(),
                    node_counts.as_ptr(),
                    vertex_counts.as_ptr(),
                    keep_nodes as i32,
                    out_streams_empty.as_mut_ptr(),
                    out_vertex_counts.as_mut_ptr(),
                    out_pos.as_mut_ptr(),
                );
            }

            merge_meshes_list(&doc, &mut meshes, &settings);

            let mut off = 0;
            for (m, mesh) in meshes.iter().enumerate() {
                assert_eq!(
                    mesh.streams.is_empty() as i32,
                    out_streams_empty[m],
                    "streams empty {m}"
                );
                let vc = if mesh.streams.is_empty() {
                    0
                } else {
                    mesh.streams[0].data.len()
                };
                assert_eq!(vc as i32, out_vertex_counts[m], "vertex count {m}");
                for i in 0..vc {
                    assert_eq!(
                        mesh.streams[0].data[i].f[0].to_bits(),
                        out_pos[off + i].to_bits(),
                        "merged pos {m}/{i}"
                    );
                }
                off += vc;
            }
        }
    }

    /// Deduplicating identical geometry, pooling node and instance references
    /// when scene, material, and skin also match and flagging geometry-only
    /// matches as duplicates, reproduces the oracle.
    #[test]
    fn dedup_meshes_matches_oracle() {
        use crate::data::Instance;
        let mut rng = ChaCha8Rng::seed_from_u64(412);
        let settings = Settings::default();

        for _ in 0..4000 {
            let num: usize = rng.gen_range(1..8);
            let mut geom_ids = Vec::new();
            let mut scenes = Vec::new();
            let mut materials = Vec::new();
            let mut skins = Vec::new();
            let mut node_counts = Vec::new();
            let mut node_data = Vec::new();
            let mut instance_counts = Vec::new();
            let mut meshes = Vec::new();

            for _ in 0..num {
                // Small ranges so geometry/scene/material collisions are frequent.
                let gid: i32 = rng.gen_range(0..3);
                let scene: i32 = rng.gen_range(0..2);
                let material: i32 = rng.gen_range(-1..2);
                let skin: i32 = rng.gen_range(-1..2);
                geom_ids.push(gid);
                scenes.push(scene);
                materials.push(material);
                skins.push(skin);

                let nc: usize = rng.gen_range(0..4);
                let nodes: Vec<usize> = (0..nc).map(|_| rng.gen_range(0..6)).collect();
                node_counts.push(nc as i32);
                node_data.extend(nodes.iter().map(|&x| x as i32));

                let ic: usize = rng.gen_range(0..3);
                instance_counts.push(ic as i32);

                let vc = (gid % 4 + 1) as usize;
                let data: Vec<Attr> = (0..vc)
                    .map(|_| Attr {
                        f: [gid as f32, 0.0, 0.0, 0.0],
                    })
                    .collect();
                meshes.push(Mesh {
                    ty: PrimitiveType::Triangles,
                    scene,
                    material: if material < 0 {
                        None
                    } else {
                        Some(material as usize)
                    },
                    skin: if skin < 0 { None } else { Some(skin as usize) },
                    streams: vec![Stream {
                        ty: AttributeType::Position,
                        index: 0,
                        target: 0,
                        custom_name: None,
                        data,
                    }],
                    nodes,
                    instances: vec![Instance::default(); ic],
                    ..Default::default()
                });
            }

            let mut out_streams_empty = vec![0i32; num];
            let mut out_geom_dup = vec![0i32; num];
            let mut out_node_counts = vec![0i32; num];
            let mut out_nodes = vec![0i32; node_data.len() + 1];
            let mut out_instance_counts = vec![0i32; num];
            unsafe {
                gp_dedup_meshes(
                    num as i32,
                    geom_ids.as_ptr(),
                    scenes.as_ptr(),
                    materials.as_ptr(),
                    skins.as_ptr(),
                    node_counts.as_ptr(),
                    node_data.as_ptr(),
                    instance_counts.as_ptr(),
                    out_streams_empty.as_mut_ptr(),
                    out_geom_dup.as_mut_ptr(),
                    out_node_counts.as_mut_ptr(),
                    out_nodes.as_mut_ptr(),
                    out_instance_counts.as_mut_ptr(),
                );
            }

            dedup_meshes(&mut meshes, &settings);

            let mut off = 0;
            for (m, mesh) in meshes.iter().enumerate() {
                assert_eq!(
                    mesh.streams.is_empty() as i32,
                    out_streams_empty[m],
                    "streams empty {m}"
                );
                assert_eq!(
                    mesh.geometry_duplicate as i32, out_geom_dup[m],
                    "geom dup {m}"
                );
                assert_eq!(
                    mesh.nodes.len() as i32,
                    out_node_counts[m],
                    "node count {m}"
                );
                let oracle_nodes: Vec<usize> = out_nodes[off..off + mesh.nodes.len()]
                    .iter()
                    .map(|&x| x as usize)
                    .collect();
                assert_eq!(mesh.nodes, oracle_nodes, "node list {m}");
                off += mesh.nodes.len();
                assert_eq!(
                    mesh.instances.len() as i32,
                    out_instance_counts[m],
                    "instance count {m}"
                );
            }
        }
    }
}
