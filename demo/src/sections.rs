//! Analysis and transformation sections: cache/overdraw optimization,
//! stripification, shadow indices, meshlet statistics and culling, spatial
//! sorting, index filtering, patch generation, fuzzy reindexing, coverage,
//! and tangent splitting.

use crate::codecs::compress;
use crate::mesh::{
    pack_mesh_bytes, vertices_from_bytes, Mesh, Packable, PackedVertex, PackedVertexOct, Vertex,
    VERTEX_SIZE,
};
use crate::timestamp;
use optimesh::clusterizer::{
    build_meshlets, build_meshlets_bound, build_meshlets_flex, build_meshlets_scan,
    build_meshlets_spatial, Meshlet, MeshletBuffers, MeshletOptions, Positions,
};
use optimesh::indexanalyzer::{analyze_vertex_cache, analyze_vertex_fetch};
use optimesh::indexcodec::{encode_index_buffer, encode_index_buffer_bound};
use optimesh::indexgenerator::{
    filter_index_buffer, generate_adjacency_index_buffer, generate_provoking_index_buffer,
    generate_shadow_index_buffer, generate_shadow_index_buffer_multi,
    generate_tessellation_index_buffer, generate_vertex_remap, generate_vertex_remap_custom,
    generate_vertex_remap_multi, remap_index_buffer, remap_vertex_buffer, Stream,
};
use optimesh::meshletutils::{compute_meshlet_bounds, optimize_meshlet};
use optimesh::overdrawoptimizer::optimize_overdraw;
use optimesh::rasterizer::{analyze_coverage, analyze_overdraw};
use optimesh::spatialorder::{spatial_cluster_points, spatial_sort_remap, spatial_sort_triangles};
use optimesh::stripifier::{
    stripify as stripify_lib, stripify_bound, unstripify, unstripify_bound,
};
use optimesh::tangentspace::{generate_tangents, VertexStream};
use optimesh::vcacheoptimizer::{optimize_vertex_cache, optimize_vertex_cache_fifo};
use optimesh::vertexcodec::{encode_vertex_buffer, encode_vertex_buffer_bound};
use optimesh::vfetchoptimizer::{optimize_vertex_fetch, optimize_vertex_fetch_remap};

/// Cache-optimizes indices in place and fetch-optimizes the vertex buffer,
/// the baseline most sections assume.
pub fn optimize_in_place(mesh: &mut Mesh, strip: bool) {
    let source = mesh.indices.clone();
    if strip {
        optimesh::vcacheoptimizer::optimize_vertex_cache_strip(
            &mut mesh.indices,
            &source,
            mesh.vertices.len(),
        );
    } else {
        optimize_vertex_cache(&mut mesh.indices, &source, mesh.vertices.len());
    }

    let bytes = mesh.vertex_bytes();
    let mut out = vec![0u8; bytes.len()];
    optimize_vertex_fetch(&mut out, &mut mesh.indices, &bytes, VERTEX_SIZE);
    mesh.vertices = vertices_from_bytes(&out);
}

/// Runs the full cache, overdraw, and fetch optimization pipeline on a copy and
/// reports ACMR/ATVR (for several cache models), overfetch, and overdraw. With
/// `fifo`, the faster but weaker FIFO cache optimizer is used.
pub fn optimize(mesh: &Mesh, fifo: bool) {
    let mut copy = mesh.clone();

    let start = timestamp();

    // Vertex cache first: it decides the starting order for overdraw. FIFO is
    // faster to run but produces worse results.
    let source = copy.indices.clone();
    if fifo {
        optimize_vertex_cache_fifo(&mut copy.indices, &source, copy.vertices.len(), 16);
    } else {
        optimize_vertex_cache(&mut copy.indices, &source, copy.vertices.len());
    }

    // Allow up to 1% worse ACMR for more overdraw reordering freedom.
    let positions = copy.position_floats();
    let source = copy.indices.clone();
    optimize_overdraw(
        &mut copy.indices,
        &source,
        &positions,
        copy.vertices.len(),
        VERTEX_SIZE,
        1.01,
    );

    // Vertex fetch last: it depends on the final index order.
    let bytes = copy.vertex_bytes();
    let mut out = vec![0u8; bytes.len()];
    optimize_vertex_fetch(&mut out, &mut copy.indices, &bytes, VERTEX_SIZE);
    copy.vertices = vertices_from_bytes(&out);

    let end = timestamp();

    let positions = copy.position_floats();
    let vcs = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 16, 0, 0);
    let vfs = analyze_vertex_fetch(&copy.indices, copy.vertices.len(), VERTEX_SIZE);
    let os = analyze_overdraw(&copy.indices, &positions, copy.vertices.len(), VERTEX_SIZE);

    let vcs_nv = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 32, 32, 32);
    let vcs_amd = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 14, 64, 128);
    let vcs_intel = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 128, 0, 0);

    println!(
        "Optimize{}: ACMR {:.6} ATVR {:.6} (NV {:.6} AMD {:.6} Intel {:.6}) overfetch {:.6} overdraw {:.6} in {:.2} msec",
        if fifo { "F" } else { " " },
        vcs.acmr,
        vcs.atvr,
        vcs_nv.atvr,
        vcs_amd.atvr,
        vcs_intel.atvr,
        vfs.overfetch,
        os.overdraw,
        (end - start) * 1000.0
    );
}

/// Converts the index buffer to a triangle strip (optionally using restart
/// indices), un-strips it back, and reports cache metrics, average run length,
/// and strip size. `desc` tags the output line.
pub fn stripify(mesh: &Mesh, use_restart: bool, desc: char) {
    let restart_index = if use_restart { u32::MAX } else { 0 };

    let start = timestamp();
    let mut strip = vec![0u32; stripify_bound(mesh.indices.len())];
    let n = stripify_lib(
        &mut strip,
        &mesh.indices,
        mesh.vertices.len(),
        restart_index,
    );
    strip.truncate(n);
    let end = timestamp();

    let restarts = if use_restart {
        strip.iter().filter(|&&i| i == restart_index).count()
    } else {
        0
    };

    let mut unstripped = vec![0u32; unstripify_bound(strip.len())];
    let n = unstripify(&mut unstripped, &strip, restart_index);
    assert!(n <= unstripped.len());
    unstripped.truncate(n);

    let vcs = analyze_vertex_cache(
        &unstripped[..mesh.indices.len()],
        mesh.vertices.len(),
        16,
        0,
        0,
    );
    let vcs_nv = analyze_vertex_cache(
        &unstripped[..mesh.indices.len()],
        mesh.vertices.len(),
        32,
        32,
        32,
    );
    let vcs_amd = analyze_vertex_cache(
        &unstripped[..mesh.indices.len()],
        mesh.vertices.len(),
        14,
        64,
        128,
    );
    let vcs_intel = analyze_vertex_cache(
        &unstripped[..mesh.indices.len()],
        mesh.vertices.len(),
        128,
        0,
        0,
    );

    println!(
        "Stripify{desc}: ACMR {:.6} ATVR {:.6} (NV {:.6} AMD {:.6} Intel {:.6}); {:.1} run avg, {} strip indices ({:.1}%) in {:.2} msec",
        vcs.acmr,
        vcs.atvr,
        vcs_nv.atvr,
        vcs_amd.atvr,
        vcs_intel.atvr,
        if use_restart { (strip.len() - restarts) as f64 / (restarts + 1) as f64 } else { 0.0 },
        strip.len(),
        strip.len() as f64 / mesh.indices.len() as f64 * 100.0,
        (end - start) * 1000.0
    );
}

/// Builds a position-only shadow index buffer, cache-optimizes it, and reports
/// the improvement in transformed vertices and unique shadow vertices.
pub fn shadow(mesh: &Mesh) {
    let bytes = mesh.vertex_bytes();

    let start = timestamp();
    // Position-only rendering can reuse the original vertex data through this
    // index buffer.
    let mut shadow_indices = vec![0u32; mesh.indices.len()];
    generate_shadow_index_buffer(
        &mut shadow_indices,
        &mesh.indices,
        &bytes,
        mesh.vertices.len(),
        12,
        VERTEX_SIZE,
    );
    let end = timestamp();

    // The shadow index buffer benefits from its own cache optimization even
    // when the original was optimized.
    let source = shadow_indices.clone();
    optimize_vertex_cache(&mut shadow_indices, &source, mesh.vertices.len());

    let vcs = analyze_vertex_cache(&mesh.indices, mesh.vertices.len(), 16, 0, 0);
    let vcss = analyze_vertex_cache(&shadow_indices, mesh.vertices.len(), 16, 0, 0);

    let mut shadow_flags = vec![false; mesh.vertices.len()];
    let mut shadow_vertices = 0usize;
    for &index in &shadow_indices {
        shadow_vertices += usize::from(!shadow_flags[index as usize]);
        shadow_flags[index as usize] = true;
    }

    println!(
        "ShadowIB : ACMR {:.6} ({:.2}x improvement); {} shadow vertices ({:.2}x improvement) in {:.2} msec",
        vcss.acmr,
        vcs.vertices_transformed as f64 / vcss.vertices_transformed as f64,
        shadow_vertices,
        mesh.vertices.len() as f64 / shadow_vertices as f64,
        (end - start) * 1000.0
    );
}

/// Union-find find with path halving.
fn follow(parents: &mut [i32], index: i32) -> i32 {
    let mut index = index;
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }
    index
}

/// Builds meshlets with the selected strategy (`scan`, `flex`, `spatial`, or
/// the default clusterizer; `uniform` selects the 64/64 size limits) and reports
/// per-meshlet averages together with culling-bounds statistics.
///
/// `dump` (a debugging affordance, never set by the testbed itself) writes each
/// meshlet as an OBJ object to stderr and skips meshlet optimization.
pub fn meshlets(mesh: &Mesh, scan: bool, uniform: bool, flex: bool, spatial: bool, dump: bool) {
    // NVidia recommends 64/126; the uniform 64/64 variant suits earlier AMD.
    let max_vertices = 64usize;
    let max_triangles = if uniform { 64 } else { 126 };
    let min_triangles = if spatial {
        16
    } else if uniform {
        24
    } else {
        32
    };

    // Should be zero unless cone culling is used at runtime.
    let cone_weight = 0.25f32;
    let split_factor = if flex { 2.0f32 } else { 0.0 };

    let positions = mesh.position_floats();

    let start = timestamp();
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), max_vertices, min_triangles);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let pos = Positions {
        data: &positions,
        count: mesh.vertices.len(),
        stride: VERTEX_SIZE,
    };
    let mut buffers = MeshletBuffers {
        meshlets: &mut meshlets,
        vertices: &mut meshlet_vertices,
        triangles: &mut meshlet_triangles,
    };
    let count = if scan {
        build_meshlets_scan(
            &mut buffers,
            &mesh.indices,
            mesh.vertices.len(),
            max_vertices,
            max_triangles,
        )
    } else if flex {
        build_meshlets_flex(
            &mut buffers,
            &mesh.indices,
            &pos,
            &MeshletOptions {
                max_vertices,
                min_triangles,
                max_triangles,
                cone_weight,
                split_factor,
            },
        )
    } else if spatial {
        build_meshlets_spatial(
            &mut buffers,
            &mesh.indices,
            &pos,
            max_vertices,
            min_triangles,
            max_triangles,
            0.0,
        )
    } else {
        build_meshlets(
            &mut buffers,
            &mesh.indices,
            &pos,
            max_vertices,
            max_triangles,
            cone_weight,
        )
    };
    meshlets.truncate(count);

    if !dump {
        for m in &meshlets {
            optimize_meshlet(
                &mut meshlet_vertices
                    [m.vertex_offset as usize..(m.vertex_offset + m.vertex_count) as usize],
                &mut meshlet_triangles[m.triangle_offset as usize
                    ..(m.triangle_offset + m.triangle_count * 3) as usize],
                m.triangle_count as usize,
                m.vertex_count as usize,
            );
        }
    }

    if let Some(last) = meshlets.last() {
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    let end = timestamp();

    if dump {
        crate::dump::dump_obj(&mesh.vertices, &[], false);

        for (i, m) in meshlets.iter().enumerate() {
            let cluster: Vec<u32> = meshlet_triangles
                [m.triangle_offset as usize..(m.triangle_offset + m.triangle_count * 3) as usize]
                .iter()
                .map(|&local| meshlet_vertices[m.vertex_offset as usize + local as usize])
                .collect();

            crate::dump::dump_obj_section(&format!("ml_{i}"), &cluster);
        }
    }

    let mut avg_vertices = 0f64;
    let mut avg_triangles = 0f64;
    let mut avg_boundary = 0f64;
    let mut avg_connected = 0f64;
    let mut not_full = 0usize;

    let mut boundary = vec![0i32; mesh.vertices.len()];
    for m in &meshlets {
        for j in 0..m.vertex_count as usize {
            boundary[meshlet_vertices[m.vertex_offset as usize + j] as usize] += 1;
        }
    }

    for m in &meshlets {
        avg_vertices += m.vertex_count as f64;
        avg_triangles += m.triangle_count as f64;
        not_full += usize::from(if uniform {
            (m.triangle_count as usize) < max_triangles
        } else {
            (m.vertex_count as usize) < max_vertices
        });

        for j in 0..m.vertex_count as usize {
            if boundary[meshlet_vertices[m.vertex_offset as usize + j] as usize] > 1 {
                avg_boundary += 1.0;
            }
        }

        // Union-find over the meshlet's local vertices to count connected
        // components.
        let mut parents = [0i32; 256];
        for (j, parent) in parents.iter_mut().enumerate().take(m.vertex_count as usize) {
            *parent = j as i32;
        }

        for j in 0..(m.triangle_count * 3) as usize {
            let v0 = meshlet_triangles[m.triangle_offset as usize + j] as i32;
            let next = if j % 3 == 2 { j - 2 } else { j + 1 };
            let v1 = meshlet_triangles[m.triangle_offset as usize + next] as i32;

            let r0 = follow(&mut parents, v0);
            let r1 = follow(&mut parents, v1);
            parents[r0 as usize] = r1;
        }

        let mut roots = 0;
        for j in 0..m.vertex_count as usize {
            roots += i32::from(follow(&mut parents, j as i32) == j as i32);
        }

        assert!(roots != 0, "meshlet has at least one component");
        avg_connected += roots as f64;
    }

    avg_vertices /= meshlets.len() as f64;
    avg_triangles /= meshlets.len() as f64;
    avg_boundary /= meshlets.len() as f64;
    avg_connected /= meshlets.len() as f64;

    println!(
        "Meshlets{}: {} meshlets (avg vertices {:.1}, avg triangles {:.1}, avg boundary {:.1}, avg connected {:.2}, not full {}) in {:.2} msec",
        if scan { 'S' } else if flex { 'F' } else if spatial { 'X' } else if uniform { 'U' } else { ' ' },
        meshlets.len(),
        avg_vertices,
        avg_triangles,
        avg_boundary,
        avg_connected,
        not_full,
        (end - start) * 1000.0
    );

    let camera = [100f32, 100.0, 100.0];

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    let mut radius_mean = 0f64;
    let mut cone_mean = 0f64;

    let mut radii = vec![0f32; meshlets.len()];
    let mut cones = vec![0f32; meshlets.len()];

    let startc = timestamp();
    for (i, m) in meshlets.iter().enumerate() {
        let vo = m.vertex_offset as usize;
        let to = m.triangle_offset as usize;
        let bounds = compute_meshlet_bounds(
            &meshlet_vertices[vo..vo + m.vertex_count as usize],
            &meshlet_triangles[to..to + (m.triangle_count * 3) as usize],
            m.triangle_count as usize,
            &positions,
            mesh.vertices.len(),
            VERTEX_SIZE,
        );

        radii[i] = bounds.radius;
        // A truncated pi literal, not std::f32::consts::PI: the exact f32
        // value here is deliberate, so the approx_constant lint is allowed.
        #[allow(clippy::approx_constant)]
        {
            cones[i] = 90.0 - bounds.cone_cutoff.acos() * (180.0 / 3.1415926);
        }

        radius_mean += radii[i] as f64;
        cone_mean += cones[i] as f64;

        // Trivial accept: this meshlet can never be backface culled.
        accepted += usize::from(bounds.cone_cutoff >= 1.0);

        // Perspective rejection via the bounding sphere:
        // dot(normalize(center - camera), axis) > cutoff + radius / distance.
        let cview = [
            bounds.center[0] - camera[0],
            bounds.center[1] - camera[1],
            bounds.center[2] - camera[2],
        ];
        let cviewlength = (cview[0] * cview[0] + cview[1] * cview[1] + cview[2] * cview[2]).sqrt();

        rejected += usize::from(
            cview[0] * bounds.cone_axis[0]
                + cview[1] * bounds.cone_axis[1]
                + cview[2] * bounds.cone_axis[2]
                >= bounds.cone_cutoff * cviewlength + bounds.radius,
        );
    }
    let endc = timestamp();

    radius_mean /= meshlets.len() as f64;
    cone_mean /= meshlets.len() as f64;

    let mut radius_variance = 0f64;
    for &r in &radii {
        radius_variance += (r as f64 - radius_mean) * (r as f64 - radius_mean);
    }
    radius_variance /= (meshlets.len() - 1) as f64;
    let radius_stddev = radius_variance.sqrt();

    let meshlets_std = radii
        .iter()
        .filter(|&&r| (r as f64) < radius_mean + radius_stddev)
        .count();

    println!(
        "Bounds   : radius mean {:.6} stddev {:.6}; {:.1}% meshlets under 1\u{3c3}; cone angle {:.1}\u{b0}; cone reject {:.1}% trivial accept {:.1}% in {:.2} msec",
        radius_mean,
        radius_stddev,
        meshlets_std as f64 / meshlets.len() as f64 * 100.0,
        cone_mean,
        rejected as f64 / meshlets.len() as f64 * 100.0,
        accepted as f64 / meshlets.len() as f64 * 100.0,
        (endc - startc) * 1000.0
    );
}

/// Spatially sorts the vertices, then encodes them to report vertex codec size
/// (bits per vertex, raw and post-deflate) and sort time.
pub fn spatial_sort(mesh: &Mesh) {
    let mut pv = pack_mesh_bytes::<PackedVertexOct>(&mesh.vertices);
    let positions = mesh.position_floats();

    let start = timestamp();
    let mut remap = vec![0u32; mesh.vertices.len()];
    spatial_sort_remap(&mut remap, &positions, mesh.vertices.len(), VERTEX_SIZE);
    let end = timestamp();

    let source = pv.clone();
    remap_vertex_buffer(&mut pv, &source, PackedVertexOct::SIZE, &remap);

    let mut vbuf =
        vec![0u8; encode_vertex_buffer_bound(mesh.vertices.len(), PackedVertexOct::SIZE)];
    let n = encode_vertex_buffer(&mut vbuf, &pv, mesh.vertices.len(), PackedVertexOct::SIZE);
    vbuf.truncate(n);

    let csize = compress(&vbuf);

    println!(
        "Spatial  : {:.1} bits/vertex (post-deflate {:.1} bits/vertex); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
        (end - start) * 1000.0
    );
}

/// Spatially sorts triangles, re-optimizes cache and fetch, and reports both
/// vertex and index codec sizes (raw and post-deflate) with sort time.
pub fn spatial_sort_triangles_section(mesh: &Mesh) {
    let mut copy = mesh.clone();
    let positions = copy.position_floats();

    let start = timestamp();
    let source = copy.indices.clone();
    spatial_sort_triangles(
        &mut copy.indices,
        &source,
        &positions,
        copy.vertices.len(),
        VERTEX_SIZE,
    );
    let end = timestamp();

    let source = copy.indices.clone();
    optimize_vertex_cache(&mut copy.indices, &source, copy.vertices.len());
    let bytes = copy.vertex_bytes();
    let mut out = vec![0u8; bytes.len()];
    optimize_vertex_fetch(&mut out, &mut copy.indices, &bytes, VERTEX_SIZE);
    copy.vertices = vertices_from_bytes(&out);

    let pv = pack_mesh_bytes::<PackedVertexOct>(&copy.vertices);

    let mut vbuf =
        vec![0u8; encode_vertex_buffer_bound(mesh.vertices.len(), PackedVertexOct::SIZE)];
    let n = encode_vertex_buffer(&mut vbuf, &pv, mesh.vertices.len(), PackedVertexOct::SIZE);
    vbuf.truncate(n);

    let mut ibuf = vec![0u8; encode_index_buffer_bound(mesh.indices.len(), mesh.vertices.len())];
    let n = encode_index_buffer(&mut ibuf, &copy.indices);
    ibuf.truncate(n);

    let csizev = compress(&vbuf);
    let csizei = compress(&ibuf);

    println!(
        "SpatialT : {:.1} bits/vertex (post-deflate {:.1} bits/vertex); {:.1} bits/triangle (post-deflate {:.1} bits/triangle); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csizev * 8) as f64 / mesh.vertices.len() as f64,
        (ibuf.len() * 8) as f64 / (mesh.indices.len() / 3) as f64,
        (csizei * 8) as f64 / (mesh.indices.len() / 3) as f64,
        (end - start) * 1000.0
    );
}

/// Clusters points into groups of `cluster_size`, reorders the packed vertices
/// by the cluster order, and reports vertex codec size and cluster time.
pub fn spatial_cluster_points_section(mesh: &Mesh, cluster_size: usize) {
    let positions = mesh.position_floats();

    let start = timestamp();
    let mut index = vec![0u32; mesh.vertices.len()];
    spatial_cluster_points(
        &mut index,
        &positions,
        mesh.vertices.len(),
        VERTEX_SIZE,
        cluster_size,
    );
    let end = timestamp();

    let pv: Vec<PackedVertexOct> = mesh.vertices.iter().map(PackedVertexOct::pack).collect();
    let mut pvo = Vec::with_capacity(mesh.vertices.len() * PackedVertexOct::SIZE);
    for &i in &index {
        pv[i as usize].write(&mut pvo);
    }

    let mut vbuf =
        vec![0u8; encode_vertex_buffer_bound(mesh.vertices.len(), PackedVertexOct::SIZE)];
    let n = encode_vertex_buffer(&mut vbuf, &pvo, mesh.vertices.len(), PackedVertexOct::SIZE);
    vbuf.truncate(n);

    let csize = compress(&vbuf);

    println!(
        "SpatialCP: {:.1} bits/vertex (post-deflate {:.1} bits/vertex); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
        (end - start) * 1000.0
    );
}

/// Removes degenerate and duplicate triangles (compared by position) and
/// reports the share dropped as redundant.
pub fn filter_triangles(mesh: &Mesh) {
    let bytes = mesh.vertex_bytes();

    let start = timestamp();
    let mut newindices = vec![0u32; mesh.indices.len()];
    let n = filter_index_buffer(
        &mut newindices,
        &mesh.indices,
        &bytes,
        mesh.vertices.len(),
        12,
        VERTEX_SIZE,
    );
    newindices.truncate(n);
    let end = timestamp();

    println!(
        "FilterIB : {} triangles -> {} ({:.2}% redundant) in {:.2} msec",
        mesh.indices.len() / 3,
        newindices.len() / 3,
        ((mesh.indices.len() - newindices.len()) / 3) as f64 / (mesh.indices.len() / 3) as f64
            * 100.0,
        (end - start) * 1000.0
    );
}

/// Generates the tessellation (12 indices per triangle) and adjacency (6 per
/// triangle) index buffers and reports patch counts and timing.
pub fn tessellation_adjacency(mesh: &Mesh) {
    let positions = mesh.position_floats();

    let start = timestamp();
    // Twelve indices per input triangle.
    let mut tessib = vec![0u32; mesh.indices.len() * 4];
    generate_tessellation_index_buffer(
        &mut tessib,
        &mesh.indices,
        &positions,
        mesh.vertices.len(),
        VERTEX_SIZE,
    );
    let middle = timestamp();

    // Six indices per input triangle.
    let mut adjib = vec![0u32; mesh.indices.len() * 2];
    generate_adjacency_index_buffer(
        &mut adjib,
        &mesh.indices,
        &positions,
        mesh.vertices.len(),
        VERTEX_SIZE,
    );
    let end = timestamp();

    println!(
        "Tesselltn: {} patches in {:.2} msec",
        mesh.indices.len() / 3,
        (middle - start) * 1000.0
    );
    println!(
        "Adjacency: {} patches in {:.2} msec",
        mesh.indices.len() / 3,
        (end - middle) * 1000.0
    );
}

/// Rewrites the mesh so each triangle's provoking (first) vertex is unique,
/// checks the reorder table reconstructs triangles up to rotation, and reports
/// the extra vertices introduced.
pub fn provoking(mesh: &Mesh) {
    let start = timestamp();

    // Worst-case reorder size: vertex count plus triangle count.
    let mut pib = vec![0u32; mesh.indices.len()];
    let mut reorder = vec![0u32; mesh.vertices.len() + mesh.indices.len() / 3];
    let pcount =
        generate_provoking_index_buffer(&mut pib, &mut reorder, &mesh.indices, mesh.vertices.len());
    reorder.truncate(pcount);

    let end = timestamp();

    // Provoking vertices carry their triangle number.
    for i in (0..mesh.indices.len()).step_by(3) {
        assert_eq!(pib[i] as usize, i / 3);
    }

    // The reorder table recovers the original triangle up to rotation (not
    // promised by the interface, but currently holds).
    for i in (0..mesh.indices.len()).step_by(3) {
        let (a, b, c) = (mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]);
        let (ra, rb, rc) = (
            reorder[pib[i] as usize],
            reorder[pib[i + 1] as usize],
            reorder[pib[i + 2] as usize],
        );
        assert!(
            (a == ra && b == rb && c == rc)
                || (a == rb && b == rc && c == ra)
                || (a == rc && b == ra && c == rb)
        );
    }

    // A lower bound on the provoking vertex count, not always achievable.
    let bestv = mesh.vertices.len().max(mesh.indices.len() / 3);

    println!(
        "Provoking: {} triangles / {} vertices (+{:.1}% extra) in {:.2} msec",
        mesh.indices.len() / 3,
        pcount,
        pcount as f64 / bestv as f64 * 100.0 - 100.0,
        (end - start) * 1000.0
    );
}

/// Reindexes with the exact quantized remap, then again with a custom UV and
/// normal-tolerant comparator, reporting both unique vertex counts.
pub fn reindex_fuzzy(mesh: &Mesh) {
    let pv = pack_mesh_bytes::<PackedVertex>(&mesh.vertices);
    let mut remap = vec![0u32; mesh.vertices.len()];

    let start = timestamp();

    let up = generate_vertex_remap(&mut remap, Some(&mesh.indices), &pv, PackedVertex::SIZE);

    let middle = timestamp();

    // 1/1024px UV tolerance, 3 degree normal tolerance.
    let vertices = &mesh.vertices;
    let compare = |lhs: u32, rhs: u32| -> bool {
        let lv = &vertices[lhs as usize];
        let rv = &vertices[rhs as usize];

        let ln = lv.nx * lv.nx + lv.ny * lv.ny + lv.nz * lv.nz;
        let rn = rv.nx * rv.nx + rv.ny * rv.ny + rv.nz * rv.nz;

        (lv.tx - rv.tx).abs() < 1e-3
            && (lv.ty - rv.ty).abs() < 1e-3
            && (lv.nx * rv.nx + lv.ny * rv.ny + lv.nz * rv.nz >= 0.9986 * (ln * rn).sqrt())
    };

    let positions = mesh.position_floats();
    let uf = generate_vertex_remap_custom(
        &mut remap,
        Some(&mesh.indices),
        &positions,
        VERTEX_SIZE,
        Some(&compare),
    );

    let end = timestamp();

    println!(
        "ReindexQ : {} vertices => {} unique vertices in {:.2} msec",
        mesh.vertices.len(),
        up,
        (middle - start) * 1000.0
    );
    println!(
        "ReindexF : {} vertices => {} unique vertices in {:.2} msec",
        mesh.vertices.len(),
        uf,
        (end - middle) * 1000.0
    );
}

/// Reports the mesh's per-axis screen coverage, rasterized down each axis.
pub fn coverage(mesh: &Mesh) {
    let positions = mesh.position_floats();

    let start = timestamp();
    let cs = analyze_coverage(&mesh.indices, &positions, mesh.vertices.len(), VERTEX_SIZE);
    let end = timestamp();

    println!(
        "Coverage : X {:.1}% Y {:.1}% Z {:.1}% in {:.2} msec",
        cs.coverage[0] * 100.0,
        cs.coverage[1] * 100.0,
        cs.coverage[2] * 100.0,
        (end - start) * 1000.0
    );
}

/// Generates per-corner tangents and splits vertices whose corner tangents
/// disagree, reporting the corner and split counts.
pub fn tangents(mesh: &Mesh) {
    let start = timestamp();

    // Tangent generation is per corner, even for indexed input; vertices with
    // divergent tangents are split on the fly below.
    let interleaved = mesh.position_floats();
    let mut corner_tangents = vec![0f32; mesh.indices.len() * 4];

    generate_tangents(
        &mut corner_tangents,
        Some(&mesh.indices),
        VertexStream {
            data: &interleaved,
            stride: VERTEX_SIZE,
        },
        VertexStream {
            data: &interleaved[3..],
            stride: VERTEX_SIZE,
        },
        VertexStream {
            data: &interleaved[6..],
            stride: VERTEX_SIZE,
        },
        mesh.vertices.len(),
        0,
    );

    // Seed each vertex with one corner tangent; mismatches split below.
    let mut vertex_tangents: Vec<[f32; 4]> = vec![[0.0; 4]; mesh.vertices.len()];
    let mut newindices = mesh.indices.clone();

    for (i, &v) in mesh.indices.iter().enumerate() {
        vertex_tangents[v as usize] = [
            corner_tangents[i * 4],
            corner_tangents[i * 4 + 1],
            corner_tangents[i * 4 + 2],
            corner_tangents[i * 4 + 3],
        ];
    }

    let mut splits = vec![u32::MAX; mesh.vertices.len()];

    for (i, &vi) in mesh.indices.iter().enumerate() {
        let t = [
            corner_tangents[i * 4],
            corner_tangents[i * 4 + 1],
            corner_tangents[i * 4 + 2],
            corner_tangents[i * 4 + 3],
        ];

        // Walk the chain of split copies looking for a matching tangent.
        let mut v = vi;
        while v != u32::MAX && vertex_tangents[v as usize] != t {
            v = splits[v as usize];
        }

        // No match in the chain: append a split copy carrying this tangent.
        if v == u32::MAX {
            v = vertex_tangents.len() as u32;
            vertex_tangents.push(t);
            splits.push(splits[vi as usize]);
            splits[vi as usize] = v;
        }

        newindices[i] = v;
    }

    let end = timestamp();

    println!(
        "Tangents : {} corners, {} splits in {:.2} msec",
        mesh.indices.len(),
        vertex_tangents.len() - mesh.vertices.len(),
        (end - start) * 1000.0
    );
}

/// Runs a reduced pipeline over deinterleaved position, normal, and UV streams:
/// reindex, cache and fetch optimization, and shadow index generation,
/// reporting the unique vertex count and per-stage timings.
pub fn process_deinterleaved(path: &str) {
    // Most algorithms accept deinterleaved geometry directly; this runs a
    // reduced pipeline over three separate streams.
    let Ok(input) = std::fs::read(path) else {
        println!("Error loading {path}: file not found");
        return;
    };
    let obj = gltfpack::fast_obj::read_obj(&input, Some(path));

    let mut total_indices = 0usize;
    for &fv in &obj.face_vertices {
        total_indices += 3 * (fv as usize).saturating_sub(2);
    }

    let mut unindexed_pos = vec![0f32; total_indices * 3];
    let mut unindexed_nrm = vec![0f32; total_indices * 3];
    let mut unindexed_uv = vec![0f32; total_indices * 2];

    let mut vertex_offset = 0usize;
    let mut index_offset = 0usize;

    for &fv in &obj.face_vertices {
        if fv <= 2 {
            index_offset += fv as usize;
            continue;
        }
        for j in 0..fv as usize {
            let gi = obj.indices[index_offset + j];

            // Fan triangulation: each triangle past the first reuses the
            // polygon's first corner (three slots back) and the previous corner.
            if j >= 3 {
                for (from, to) in [
                    (vertex_offset - 3, vertex_offset),
                    (vertex_offset - 1, vertex_offset + 1),
                ] {
                    unindexed_pos.copy_within(from * 3..from * 3 + 3, to * 3);
                    unindexed_nrm.copy_within(from * 3..from * 3 + 3, to * 3);
                    unindexed_uv.copy_within(from * 2..from * 2 + 2, to * 2);
                }
                vertex_offset += 2;
            }

            let (p, n, t) = (gi.p as usize, gi.n as usize, gi.t as usize);
            unindexed_pos[vertex_offset * 3..vertex_offset * 3 + 3]
                .copy_from_slice(&obj.positions[p * 3..p * 3 + 3]);
            unindexed_nrm[vertex_offset * 3..vertex_offset * 3 + 3]
                .copy_from_slice(&obj.normals[n * 3..n * 3 + 3]);
            unindexed_uv[vertex_offset * 2..vertex_offset * 2 + 2]
                .copy_from_slice(&obj.texcoords[t * 2..t * 2 + 2]);
            vertex_offset += 1;
        }
        index_offset += fv as usize;
    }

    let start = timestamp();

    let pos_bytes: Vec<u8> = unindexed_pos.iter().flat_map(|f| f.to_le_bytes()).collect();
    let nrm_bytes: Vec<u8> = unindexed_nrm.iter().flat_map(|f| f.to_le_bytes()).collect();
    let uv_bytes: Vec<u8> = unindexed_uv.iter().flat_map(|f| f.to_le_bytes()).collect();

    let streams = [
        Stream {
            data: &pos_bytes,
            size: 12,
            stride: 12,
        },
        Stream {
            data: &nrm_bytes,
            size: 12,
            stride: 12,
        },
        Stream {
            data: &uv_bytes,
            size: 8,
            stride: 8,
        },
    ];

    let mut remap = vec![0u32; total_indices];
    let total_vertices = generate_vertex_remap_multi(&mut remap, None, &streams);

    let mut indices = vec![0u32; total_indices];
    remap_index_buffer(&mut indices, None, &remap);

    let mut pos = vec![0u8; total_vertices * 12];
    remap_vertex_buffer(&mut pos, &pos_bytes, 12, &remap);
    let mut nrm = vec![0u8; total_vertices * 12];
    remap_vertex_buffer(&mut nrm, &nrm_bytes, 12, &remap);
    let mut uv = vec![0u8; total_vertices * 8];
    remap_vertex_buffer(&mut uv, &uv_bytes, 8, &remap);

    let reindex = timestamp();

    let source = indices.clone();
    optimize_vertex_cache(&mut indices, &source, total_vertices);

    optimize_vertex_fetch_remap(&mut remap[..total_vertices], &indices);
    for buffer in [&mut pos, &mut nrm] {
        let source = buffer.clone();
        remap_vertex_buffer(buffer, &source, 12, &remap[..total_vertices]);
    }
    let source = uv.clone();
    remap_vertex_buffer(&mut uv, &source, 8, &remap[..total_vertices]);
    // `indices` is intentionally left unremapped here; the shadow step below
    // consumes it as-is.

    let optimize = timestamp();

    // The shadow stream points at the indexed positions, not the raw corners.
    let shadow_stream = [Stream {
        data: &pos,
        size: 12,
        stride: 12,
    }];

    let mut shadow_indices = vec![0u32; total_indices];
    generate_shadow_index_buffer_multi(
        &mut shadow_indices,
        &indices,
        total_vertices,
        &shadow_stream,
    );

    let source = shadow_indices.clone();
    optimize_vertex_cache(&mut shadow_indices, &source, total_vertices);

    let shadow = timestamp();

    println!(
        "Deintrlvd: {} vertices, reindexed in {:.2} msec, optimized in {:.2} msec, generated & optimized shadow indices in {:.2} msec",
        total_vertices,
        (reindex - start) * 1000.0,
        (optimize - reindex) * 1000.0,
        (shadow - optimize) * 1000.0
    );
}

/// Keeps the `Vertex` import referenced: several sections work only with vertex
/// counts and never name the type otherwise.
pub fn _vertex_witness(_: &Vertex) {}
