//! Simplification sections: each runs one simplifier variant over the mesh
//! and prints the triangle reduction, deviation, and timing.

use crate::mesh::{pack_mesh_bytes, Mesh, Packable, PackedVertexOct, Vertex, VERTEX_SIZE};
use crate::timestamp;
use optimesh::clusterizer::{
    build_meshlets, build_meshlets_bound, Meshlet, MeshletBuffers, Positions,
};
use optimesh::indexanalyzer::{analyze_vertex_cache, analyze_vertex_fetch};
use optimesh::indexcodec::{encode_index_buffer, encode_index_buffer_bound};
use optimesh::indexgenerator::generate_position_remap;
use optimesh::overdrawoptimizer::optimize_overdraw;
use optimesh::partition::partition_clusters;
use optimesh::simplifier::{
    simplify as simplify_mesh, simplify_points as simplify_points_lib, simplify_scale,
    simplify_sloppy, simplify_with_attributes, simplify_with_update, Attributes, AttributesMut,
    SimplifyTarget, VertexData, VertexDataMut, SIMPLIFY_ERROR_ABSOLUTE, SIMPLIFY_LOCK_BORDER,
    SIMPLIFY_SPARSE,
};
use optimesh::vcacheoptimizer::optimize_vertex_cache;
use optimesh::vertexcodec::{encode_vertex_buffer, encode_vertex_buffer_bound};
use optimesh::vfetchoptimizer::optimize_vertex_fetch;

/// Wraps a position array as an immutable vertex view for the simplifier.
fn vertex_data<'a>(positions: &'a [f32], count: usize) -> VertexData<'a> {
    VertexData {
        positions,
        count,
        stride: VERTEX_SIZE,
    }
}

/// Shrinks the vertex buffer to the vertices the LOD indices reference.
fn fetch_lod_vertices(indices: &mut [u32], mesh: &Mesh) -> Vec<Vertex> {
    let bytes = mesh.vertex_bytes();
    let mut out = vec![0u8; indices.len().min(mesh.vertices.len()) * VERTEX_SIZE];
    let unique = optimize_vertex_fetch(&mut out, indices, &bytes, VERTEX_SIZE);
    out.truncate(unique * VERTEX_SIZE);
    crate::mesh::vertices_from_bytes(&out)
}

/// Simplifies the mesh toward `threshold` times the current triangle count and
/// prints the achieved reduction, deviation, and timing.
pub fn simplify(mesh: &Mesh, threshold: f32, options: u32) {
    let start = timestamp();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let positions = mesh.position_floats();

    // The simplifier needs room for index_count entries, not the target.
    let mut lod_indices = vec![0u32; mesh.indices.len()];
    let target = SimplifyTarget {
        target_index_count,
        target_error: 1e-2,
        options,
    };
    let (count, result_error) = simplify_mesh(
        &mut lod_indices,
        &mesh.indices,
        &vertex_data(&positions, mesh.vertices.len()),
        &target,
    );
    lod_indices.truncate(count);

    let lod_vertices = fetch_lod_vertices(&mut lod_indices, mesh);
    // the fetch is part of the timed work; its remapped vertices are not reported.
    let _ = lod_vertices;

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "Simplify",
        mesh.indices.len() / 3,
        lod_indices.len() / 3,
        result_error * 100.0,
        (end - start) * 1000.0
    );
}

/// Simplifies with the vertex normals fed in as a weighted attribute set, so
/// collapses respect shading, then prints the same stats.
pub fn simplify_attr(mesh: &Mesh, threshold: f32, options: u32) {
    let start = timestamp();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let positions = mesh.position_floats();
    let attr_weights = [0.5f32; 3];

    let mut lod_indices = vec![0u32; mesh.indices.len()];
    let target = SimplifyTarget {
        target_index_count,
        target_error: 1e-2,
        options,
    };
    let attributes = Attributes {
        data: &positions[3..],
        stride: VERTEX_SIZE,
        weights: &attr_weights,
        count: 3,
    };
    let (count, result_error) = simplify_with_attributes(
        &mut lod_indices,
        &mesh.indices,
        &vertex_data(&positions, mesh.vertices.len()),
        &attributes,
        None,
        &target,
    );
    lod_indices.truncate(count);

    let lod_vertices = fetch_lod_vertices(&mut lod_indices, mesh);
    // the fetch is part of the timed work; its remapped vertices are not reported.
    let _ = lod_vertices;

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyAttr",
        mesh.indices.len() / 3,
        lod_indices.len() / 3,
        result_error * 100.0,
        (end - start) * 1000.0
    );
}

/// In-place simplification that also solves updated positions and normals; the
/// solved normals are renormalized before the stats are printed.
pub fn simplify_update(mesh: &Mesh, threshold: f32, options: u32) {
    let start = timestamp();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let attr_weights = [0.5f32; 3];

    // Start from a copy of the whole mesh; the solver updates positions and
    // attributes in place. A single interleaved buffer would need two
    // overlapping mutable borrows (positions at offset 0, normals at offset 3),
    // which Rust disallows, so the normals live in a separate `attr` copy and
    // are folded back below.
    let mut lod_indices = mesh.indices.clone();
    let mut positions = mesh.position_floats();
    let mut attr = positions.clone();

    let (count, result_error) = {
        let mut vertices = VertexDataMut {
            positions: &mut positions,
            count: mesh.vertices.len(),
            stride: VERTEX_SIZE,
        };
        let mut attributes = AttributesMut {
            data: &mut attr[3..],
            stride: VERTEX_SIZE,
            weights: &attr_weights,
            count: 3,
        };
        let target = SimplifyTarget {
            target_index_count,
            target_error: 1e-2,
            options,
        };
        simplify_with_update(
            &mut lod_indices,
            &mut vertices,
            &mut attributes,
            None,
            &target,
        )
    };
    lod_indices.truncate(count);

    // Fold the solved normals back beside the solved positions.
    for v in 0..mesh.vertices.len() {
        positions[v * 8 + 3] = attr[3 + v * 8];
        positions[v * 8 + 4] = attr[4 + v * 8];
        positions[v * 8 + 5] = attr[5 + v * 8];
    }

    let mut lod_vertices: Vec<Vertex> = positions
        .chunks_exact(8)
        .map(|c| Vertex {
            px: c[0],
            py: c[1],
            pz: c[2],
            nx: c[3],
            ny: c[4],
            nz: c[5],
            tx: c[6],
            ty: c[7],
        })
        .collect();

    let lod_bytes = crate::mesh::vertex_bytes(&lod_vertices);
    let mut out = vec![0u8; lod_bytes.len()];
    let unique = optimize_vertex_fetch(&mut out, &mut lod_indices, &lod_bytes, VERTEX_SIZE);
    out.truncate(unique * VERTEX_SIZE);
    lod_vertices = crate::mesh::vertices_from_bytes(&out);

    // Renormalize the updated normals.
    for v in &mut lod_vertices {
        let nl = (v.nx * v.nx + v.ny * v.ny + v.nz * v.nz).sqrt();
        if nl > 0.0 {
            v.nx /= nl;
            v.ny /= nl;
            v.nz /= nl;
        }
    }

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyUpdt",
        mesh.indices.len() / 3,
        lod_indices.len() / 3,
        result_error * 100.0,
        (end - start) * 1000.0
    );
}

/// Sloppy simplification: collapses vertices onto a uniform grid to reach the
/// target triangle count quickly, trading accuracy for speed.
pub fn simplify_sloppy_section(mesh: &Mesh, threshold: f32) {
    let start = timestamp();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let positions = mesh.position_floats();

    let mut lod_indices = vec![0u32; mesh.indices.len()];
    let (count, result_error) = simplify_sloppy(
        &mut lod_indices,
        &mesh.indices,
        &vertex_data(&positions, mesh.vertices.len()),
        None,
        target_index_count,
        1e-1,
    );
    lod_indices.truncate(count);

    let lod_vertices = fetch_lod_vertices(&mut lod_indices, mesh);
    // the fetch is part of the timed work; its remapped vertices are not reported.
    let _ = lod_vertices;

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyS",
        mesh.indices.len() / 3,
        lod_indices.len() / 3,
        result_error * 100.0,
        (end - start) * 1000.0
    );
}

/// Reduces the mesh to a representative point cloud of `threshold` times the
/// vertex count.
pub fn simplify_points(mesh: &Mesh, threshold: f32) {
    let start = timestamp();

    let target_vertex_count = (mesh.vertices.len() as f32 * threshold) as usize;
    if target_vertex_count == 0 {
        return;
    }

    let positions = mesh.position_floats();
    let mut indices = vec![0u32; target_vertex_count];
    let count = simplify_points_lib(
        &mut indices,
        &vertex_data(&positions, mesh.vertices.len()),
        None,
        0.0,
        target_vertex_count,
    );
    indices.truncate(count);

    let end = timestamp();

    println!(
        "{:<9}: {} points => {} points in {:.2} msec",
        "SimplifyP",
        mesh.vertices.len(),
        indices.len(),
        (end - start) * 1000.0
    );
}

/// Builds a chain of LOD levels, reorders and encodes them, and reports the LOD
/// build timing along with the resulting cache, fetch, and codec statistics.
pub fn simplify_complete(mesh: &Mesh) {
    const LOD_COUNT: usize = 5;

    let start = timestamp();
    let positions = mesh.position_floats();

    // Four extra LOD levels whose triangle targets shrink by 0.7 each step
    // (0.7^i of the base count), all sharing the base vertex buffer.
    let mut lods: [Vec<u32>; LOD_COUNT] = Default::default();
    lods[0] = mesh.indices.clone();

    for i in 1..LOD_COUNT {
        let threshold = 0.7f32.powf(i as f32);
        let mut target_index_count = (mesh.indices.len() as f32 * threshold) as usize / 3 * 3;

        // Simplifying from the previous level is faster than from the base.
        let source = lods[i - 1].clone();
        if source.len() < target_index_count {
            target_index_count = source.len();
        }

        let mut lod = vec![0u32; source.len()];
        let target = SimplifyTarget {
            target_index_count,
            target_error: 1e-2,
            options: 0,
        };
        let (count, _) = simplify_mesh(
            &mut lod,
            &source,
            &vertex_data(&positions, mesh.vertices.len()),
            &target,
        );
        lod.truncate(count);
        lods[i] = lod;
    }

    let middle = timestamp();

    for lod in &mut lods {
        let source = lod.clone();
        optimize_vertex_cache(lod, &source, mesh.vertices.len());
        let source = lod.clone();
        optimize_overdraw(
            lod,
            &source,
            &positions,
            mesh.vertices.len(),
            VERTEX_SIZE,
            1.0,
        );
    }

    // Concatenate coarse LODs first: they then reference the smallest vertex
    // range after fetch optimization, which benefits GPUs that process the
    // whole referenced range.
    let mut lod_index_offsets = [0usize; LOD_COUNT];
    let mut lod_index_counts = [0usize; LOD_COUNT];
    let mut total_index_count = 0usize;

    for i in (0..LOD_COUNT).rev() {
        lod_index_offsets[i] = total_index_count;
        lod_index_counts[i] = lods[i].len();
        total_index_count += lods[i].len();
    }

    let mut indices = vec![0u32; total_index_count];
    for i in 0..LOD_COUNT {
        indices[lod_index_offsets[i]..lod_index_offsets[i] + lods[i].len()]
            .copy_from_slice(&lods[i]);
    }

    // Vertex fetch goes last as it depends on the final index order.
    let bytes = mesh.vertex_bytes();
    let mut vertices = vec![0u8; bytes.len()];
    optimize_vertex_fetch(&mut vertices, &mut indices, &bytes, VERTEX_SIZE);

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} LOD levels down to {} triangles in {:.2} msec, optimized in {:.2} msec",
        "SimplifyC",
        lod_index_counts[0] / 3,
        LOD_COUNT,
        lod_index_counts[LOD_COUNT - 1] / 3,
        (middle - start) * 1000.0,
        (end - middle) * 1000.0
    );

    {
        let vertex_count = mesh.vertices.len();
        let vcs0 = analyze_vertex_cache(
            &indices[lod_index_offsets[0]..lod_index_offsets[0] + lod_index_counts[0]],
            vertex_count,
            16,
            0,
            0,
        );
        let vfs0 = analyze_vertex_fetch(
            &indices[lod_index_offsets[0]..lod_index_offsets[0] + lod_index_counts[0]],
            vertex_count,
            VERTEX_SIZE,
        );
        let last = LOD_COUNT - 1;
        let vcs_n = analyze_vertex_cache(
            &indices[lod_index_offsets[last]..lod_index_offsets[last] + lod_index_counts[last]],
            vertex_count,
            16,
            0,
            0,
        );
        let vfs_n = analyze_vertex_fetch(
            &indices[lod_index_offsets[last]..lod_index_offsets[last] + lod_index_counts[last]],
            vertex_count,
            VERTEX_SIZE,
        );

        let pv = pack_mesh_bytes::<PackedVertexOct>(&crate::mesh::vertices_from_bytes(&vertices));

        let mut vbuf = vec![0u8; encode_vertex_buffer_bound(vertex_count, PackedVertexOct::SIZE)];
        let n = encode_vertex_buffer(&mut vbuf, &pv, vertex_count, PackedVertexOct::SIZE);
        vbuf.truncate(n);

        let mut ibuf = vec![0u8; encode_index_buffer_bound(indices.len(), vertex_count)];
        let n = encode_index_buffer(&mut ibuf, &indices);
        ibuf.truncate(n);

        println!(
            "{:<9}  ACMR {:.6}...{:.6} Overfetch {:.6}..{:.6} Codec VB {:.1} bits/vertex IB {:.1} bits/triangle",
            "",
            vcs0.acmr,
            vcs_n.acmr,
            vfs0.overfetch,
            vfs_n.overfetch,
            vbuf.len() as f64 / vertex_count as f64 * 8.0,
            ibuf.len() as f64 / (indices.len() / 3) as f64 * 8.0
        );
    }
}

/// Cluster-based simplification: groups meshlets into partitions and simplifies
/// each group with locked borders, reporting per-stage timing.
pub fn simplify_clusters(mesh: &Mesh, threshold: f32) {
    const MAX_VERTICES: usize = 64;
    const MAX_TRIANGLES: usize = 64;
    const TARGET_GROUP_SIZE: usize = 8;

    let start = timestamp();
    let positions = mesh.position_floats();

    // Build clusters (meshlets) out of the mesh.
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), MAX_VERTICES, MAX_TRIANGLES);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let count = build_meshlets(
        &mut MeshletBuffers {
            meshlets: &mut meshlets,
            vertices: &mut meshlet_vertices,
            triangles: &mut meshlet_triangles,
        },
        &mesh.indices,
        &Positions {
            data: &positions,
            count: mesh.vertices.len(),
            stride: VERTEX_SIZE,
        },
        MAX_VERTICES,
        MAX_TRIANGLES,
        0.0,
    );
    meshlets.truncate(count);

    let middle = timestamp();

    // Position-only remap so cluster adjacency ignores attribute seams.
    let mut remap = vec![0u32; mesh.vertices.len()];
    generate_position_remap(&mut remap, &positions, mesh.vertices.len(), VERTEX_SIZE);

    let mut cluster_indices = Vec::with_capacity(mesh.indices.len());
    let mut cluster_sizes = vec![0u32; meshlets.len()];

    for (i, m) in meshlets.iter().enumerate() {
        for j in 0..(m.triangle_count * 3) as usize {
            let v = meshlet_vertices[m.vertex_offset as usize
                + meshlet_triangles[m.triangle_offset as usize + j] as usize];
            cluster_indices.push(remap[v as usize]);
        }
        cluster_sizes[i] = m.triangle_count * 3;
    }

    let mut partition = vec![0u32; meshlets.len()];
    let partition_count = partition_clusters(
        &mut partition,
        &cluster_indices,
        &cluster_sizes,
        Some(&positions),
        mesh.vertices.len(),
        VERTEX_SIZE,
        TARGET_GROUP_SIZE,
    );

    // Linked lists per partition for easy iteration.
    let mut partnext = vec![-1i32; meshlets.len()];
    let mut partlast = vec![-1i32; partition_count];

    for i in 0..meshlets.len() {
        let part = partition[i] as usize;
        if partlast[part] >= 0 {
            partnext[partlast[part] as usize] = i as i32;
        }
        partlast[part] = i as i32;
        partnext[i] = -1;
    }

    let parttime = timestamp();

    let scale = simplify_scale(&positions, mesh.vertices.len(), VERTEX_SIZE);

    let mut lod: Vec<u32> = Vec::with_capacity(mesh.indices.len());
    let mut error = 0f32;

    for i in 0..meshlets.len() {
        if partlast[partition[i] as usize] < 0 {
            // Part of a group that was already processed.
            continue;
        }
        partlast[partition[i] as usize] = -1;

        let group_offset = lod.len();

        let mut j = i as i32;
        while j >= 0 {
            let m = &meshlets[j as usize];
            for k in 0..(m.triangle_count * 3) as usize {
                lod.push(
                    meshlet_vertices[m.vertex_offset as usize
                        + meshlet_triangles[m.triangle_offset as usize + k] as usize],
                );
            }
            j = partnext[j as usize];
        }

        let group_triangles = (lod.len() - group_offset) / 3;

        // Simplify the group, preserving border vertices; this also locks the
        // exterior border (a full mesh analysis would do better).
        let options = SIMPLIFY_LOCK_BORDER | SIMPLIFY_SPARSE | SIMPLIFY_ERROR_ABSOLUTE;
        let group_target = (group_triangles as f32 * threshold) as usize * 3;
        let target = SimplifyTarget {
            target_index_count: group_target,
            target_error: 1e-2 * scale,
            options,
        };

        let source = lod[group_offset..].to_vec();
        let (group_size, group_error) = simplify_mesh(
            &mut lod[group_offset..],
            &source,
            &vertex_data(&positions, mesh.vertices.len()),
            &target,
        );

        error = error.max(group_error);
        lod.truncate(group_offset + group_size);
    }

    let end = timestamp();

    println!(
        "{:<9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec, clusterized in {:.2} msec, partitioned in {:.2} msec ({} clusters in {} groups, {:.1} avg)",
        "SimplifyG",
        mesh.indices.len() / 3,
        lod.len() / 3,
        error / scale * 100.0,
        (end - parttime) * 1000.0,
        (middle - start) * 1000.0,
        (parttime - middle) * 1000.0,
        meshlets.len(),
        partition_count,
        meshlets.len() as f64 / partition_count as f64
    );
}
