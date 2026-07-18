//! Codec sections: index/vertex/meshlet encoding sizes (raw and post-deflate)
//! with encode/decode throughput, plus the DXR-compatible cluster encoding.

use crate::mesh::{pack_mesh_bytes, Mesh, Packable, VERTEX_SIZE};
use crate::timestamp;
use meshopt_tools::sdefl;
use optimesh::clusterizer::{
    build_meshlets, build_meshlets_bound, build_meshlets_spatial, Meshlet, MeshletBuffers,
    Positions,
};
use optimesh::indexcodec::{
    decode_index_buffer, decode_index_sequence, encode_index_buffer, encode_index_buffer_bound,
    encode_index_sequence, encode_index_sequence_bound,
};
use optimesh::indexgenerator::generate_shadow_index_buffer;
use optimesh::meshletcodec::{
    decode_meshlet, decode_meshlet_raw, encode_meshlet, encode_meshlet_bound,
};
use optimesh::meshletutils::optimize_meshlet_level;
use optimesh::quantization::compute_position_exponent;
use optimesh::vertexcodec::{
    decode_vertex_buffer, encode_vertex_buffer_bound, encode_vertex_buffer_level,
};
use optimesh::vfetchoptimizer::optimize_vertex_fetch;

/// Deflated size at sdefl's default level, for the post-deflate statistics.
pub fn compress(data: &[u8]) -> usize {
    sdefl::deflate(data, sdefl::LEVEL_DEFAULT).len()
}

/// Round-trips the index buffer through the index codec, checks each triangle
/// decodes back up to rotation, and reports raw and post-deflate size (bits per
/// triangle) with encode/decode throughput. `desc` tags the output line.
pub fn encode_index(indices: &[u32], vertex_count: usize, desc: char) {
    let mut result = vec![0u32; indices.len()];

    let start = timestamp();

    let mut buffer = vec![0u8; encode_index_buffer_bound(indices.len(), vertex_count)];
    let n = encode_index_buffer(&mut buffer, indices);
    buffer.truncate(n);

    let middle = timestamp();

    decode_index_buffer(&mut result, &buffer).expect("own stream decodes");

    let end = timestamp();

    let csize = compress(&buffer);

    for i in (0..indices.len()).step_by(3) {
        let (a, b, c) = (indices[i], indices[i + 1], indices[i + 2]);
        let (ra, rb, rc) = (result[i], result[i + 1], result[i + 2]);
        assert!(
            (ra == a && rb == b && rc == c)
                || (rb == a && rc == b && ra == c)
                || (rc == a && ra == b && rb == c),
            "triangle {i} decodes up to rotation"
        );
    }

    println!(
        "IdxCodec{desc}: {:.1} bits/triangle (post-deflate {:.1} bits/triangle); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        (buffer.len() * 8) as f64 / (indices.len() / 3) as f64,
        (csize * 8) as f64 / (indices.len() / 3) as f64,
        (middle - start) * 1000.0,
        (result.len() * 4) as f64 / 1e9 / (middle - start),
        (end - middle) * 1000.0,
        (result.len() * 4) as f64 / 1e9 / (end - middle)
    );
}

/// Round-trips `data` through the index-sequence codec (which must decode
/// exactly) and reports raw and post-deflate size (bits per index) with
/// encode/decode throughput.
pub fn encode_index_sequence_section(data: &[u32], vertex_count: usize, desc: char) {
    let mut result = vec![0u32; data.len()];

    let start = timestamp();

    let mut buffer = vec![0u8; encode_index_sequence_bound(data.len(), vertex_count)];
    let n = encode_index_sequence(&mut buffer, data);
    buffer.truncate(n);

    let middle = timestamp();

    decode_index_sequence(&mut result, &buffer).expect("own stream decodes");

    let end = timestamp();

    let csize = compress(&buffer);

    assert_eq!(data, result, "sequence roundtrips exactly");

    println!(
        "IdxCodec{desc}: {:.1} bits/index (post-deflate {:.1} bits/index); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        (buffer.len() * 8) as f64 / data.len() as f64,
        (csize * 8) as f64 / data.len() as f64,
        (middle - start) * 1000.0,
        (result.len() * 4) as f64 / 1e9 / (middle - start),
        (end - middle) * 1000.0,
        (result.len() * 4) as f64 / 1e9 / (end - middle)
    );
}

/// Packs the vertex buffer into `PV`'s layout and reports its size in bits per
/// vertex, before and after deflate.
pub fn pack_vertex<PV: Packable>(mesh: &Mesh, pvn: &str) {
    let pv = pack_mesh_bytes::<PV>(&mesh.vertices);
    let csize = compress(&pv);

    println!(
        "VtxPack{pvn}  : {:.1} bits/vertex (post-deflate {:.1} bits/vertex)",
        (pv.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64
    );
}

/// Packs the vertex buffer, encodes it with the vertex codec at `level`, checks
/// the decode is exact, and reports size (bits per vertex, raw and post-deflate)
/// with encode/decode throughput.
pub fn encode_vertex<PV: Packable>(mesh: &Mesh, pvn: &str, level: i32) {
    let pv = pack_mesh_bytes::<PV>(&mesh.vertices);
    let mut result = vec![0u8; pv.len()];

    let start = timestamp();

    let mut vbuf = vec![0u8; encode_vertex_buffer_bound(mesh.vertices.len(), PV::SIZE)];
    let n = encode_vertex_buffer_level(&mut vbuf, &pv, mesh.vertices.len(), PV::SIZE, level, -1);
    vbuf.truncate(n);

    let middle = timestamp();

    decode_vertex_buffer(&mut result, mesh.vertices.len(), PV::SIZE, &vbuf)
        .expect("own stream decodes");

    let end = timestamp();

    assert_eq!(pv, result, "vertex data roundtrips exactly");

    let csize = compress(&vbuf);

    println!(
        "VtxCodec{pvn:<1}: {:.1} bits/vertex (post-deflate {:.1} bits/vertex); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
        (middle - start) * 1000.0,
        result.len() as f64 / 1e9 / (middle - start),
        (end - middle) * 1000.0,
        result.len() as f64 / 1e9 / (end - middle)
    );
}

/// Decodes the meshlet with every vertex/triangle width combination and checks
/// the values (vertices exact, triangles up to rotation).
fn validate_decode_meshlet(
    data: &[u8],
    vertices: &[u32],
    vertex_count: usize,
    triangles: &[u8],
    triangle_count: usize,
) {
    /// Checks each decoded triangle against the source up to rotation; `tri_of`
    /// yields a decoded triangle packed as `a | (b << 8) | (c << 16)`.
    fn check_triangles(triangles: &[u8], triangle_count: usize, tri_of: impl Fn(usize) -> u32) {
        for j in 0..triangle_count {
            let (a, b, c) = (
                triangles[j * 3] as u32,
                triangles[j * 3 + 1] as u32,
                triangles[j * 3 + 2] as u32,
            );
            let tri = tri_of(j);
            let abc = a | (b << 8) | (c << 16);
            let bca = b | (c << 8) | (a << 16);
            let cba = c | (a << 8) | (b << 16);
            assert!(
                tri == abc || tri == bca || tri == cba,
                "triangle {j} is a rotation"
            );
        }
    }

    let mut rv32 = [0u32; 256];
    let mut rt32 = [0u32; 256];
    decode_meshlet(
        &mut rv32[..vertex_count],
        &mut rt32[..triangle_count],
        vertex_count,
        triangle_count,
        data,
    )
    .expect("stream decodes");
    assert_eq!(&rv32[..vertex_count], vertices);
    check_triangles(triangles, triangle_count, |j| rt32[j]);

    let mut rt8 = [0u8; 256 * 3];
    decode_meshlet(
        &mut rv32[..vertex_count],
        &mut rt8[..triangle_count * 3],
        vertex_count,
        triangle_count,
        data,
    )
    .expect("stream decodes");
    check_triangles(triangles, triangle_count, |j| {
        rt8[j * 3] as u32 | ((rt8[j * 3 + 1] as u32) << 8) | ((rt8[j * 3 + 2] as u32) << 16)
    });

    let mut rv16 = [0u16; 256];
    decode_meshlet(
        &mut rv16[..vertex_count],
        &mut rt32[..triangle_count],
        vertex_count,
        triangle_count,
        data,
    )
    .expect("stream decodes");
    for (j, &v) in vertices.iter().enumerate() {
        assert_eq!(rv16[j], v as u16);
    }
    decode_meshlet(
        &mut rv16[..vertex_count],
        &mut rt8[..triangle_count * 3],
        vertex_count,
        triangle_count,
        data,
    )
    .expect("stream decodes");
}

/// Builds meshlets, reorders each for locality (and optionally reorders the
/// global vertex buffer), encodes them with a 24-bit header per meshlet,
/// validates every decode, and reports size and decode throughput.
pub fn encode_meshlets(
    mesh: &Mesh,
    max_vertices: usize,
    max_triangles: usize,
    reorder: bool,
    level: i32,
) {
    let positions = mesh.position_floats();

    let max_meshlets = build_meshlets_bound(mesh.indices.len(), max_vertices, max_triangles);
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
        max_vertices,
        max_triangles,
        0.0,
    );
    meshlets.truncate(count);

    if let Some(last) = meshlets.last() {
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    let mut cbuf = vec![0u8; encode_meshlet_bound(max_vertices, max_triangles)];

    // Locality within each meshlet is critical for good compression.
    for m in &meshlets {
        optimize_meshlet_level(
            &mut meshlet_vertices
                [m.vertex_offset as usize..(m.vertex_offset + m.vertex_count) as usize],
            m.vertex_count as usize,
            &mut meshlet_triangles
                [m.triangle_offset as usize..(m.triangle_offset + m.triangle_count * 3) as usize],
            m.triangle_count as usize,
            level,
        );
    }

    // Global vertex reference order matters for compression too; this
    // reorders the vertex buffer, so a traditional index buffer would need
    // reconstruction afterwards.
    if reorder {
        let bytes = mesh.vertex_bytes();
        let mut out = vec![0u8; bytes.len()];
        optimize_vertex_fetch(&mut out, &mut meshlet_vertices, &bytes, VERTEX_SIZE);
    }

    let mut mbst = 0usize;
    let mut packed: Vec<u8> = Vec::new();

    for m in &meshlets {
        let vo = m.vertex_offset as usize;
        let to = m.triangle_offset as usize;
        let vc = m.vertex_count as usize;
        let tc = m.triangle_count as usize;

        let mbs = encode_meshlet(
            &mut cbuf,
            &meshlet_vertices[vo..vo + vc],
            vc,
            &meshlet_triangles[to..to + tc * 3],
            tc,
        );
        assert!(mbs > 0, "meshlet encodes");

        // 24-bit header: 7-bit (vertex_count-1), 7-bit (triangle_count-1),
        // 10-bit size; fits a 128v/128t meshlet in under 1024 bytes.
        assert!(vc - 1 < 128 && tc - 1 < 128 && mbs < 1024);
        let header = ((vc - 1) as u32 & 0x7f)
            | (((tc - 1) as u32 & 0x7f) << 7)
            | ((mbs as u32 & 0x3ff) << 14);
        packed.push((header & 0xff) as u8);
        packed.push(((header >> 8) & 0xff) as u8);
        packed.push(((header >> 16) & 0xff) as u8);
        packed.extend_from_slice(&cbuf[..mbs]);

        validate_decode_meshlet(
            &cbuf[..mbs],
            &meshlet_vertices[vo..vo + vc],
            vc,
            &meshlet_triangles[to..to + tc * 3],
            tc,
        );

        mbst += mbs;
    }

    let mbc = compress(&packed);

    println!(
        "MeshletCodec ({max_vertices}/{max_triangles}): {} meshlets, {} bytes/meshlet; {} bytes, {:.1} bits/triangle",
        meshlets.len(),
        mbst / meshlets.len(),
        mbst,
        (mbst * 8) as f64 / (mesh.indices.len() / 3) as f64
    );
    println!(
        "MeshletCodec ({max_vertices}/{max_triangles}, packed): {} bytes/meshlet, {:.1} bits/triangle; post-deflate: {} bytes/meshlet, {:.1} bits/triangle)",
        packed.len() / meshlets.len(),
        (packed.len() * 8) as f64 / (mesh.indices.len() / 3) as f64,
        mbc / meshlets.len(),
        (mbc * 8) as f64 / (mesh.indices.len() / 3) as f64
    );

    let mut mbtime = 0f64;

    for _ in 0..10 {
        let mut rv = [0u32; 256];
        let mut rt = [0u32; 256];
        let t0 = timestamp();
        let mut p = 0usize;
        for _ in 0..meshlets.len() {
            let header =
                packed[p] as u32 | ((packed[p + 1] as u32) << 8) | ((packed[p + 2] as u32) << 16);
            let vertex_count = (header & 0x7f) as usize + 1;
            let triangle_count = ((header >> 7) & 0x7f) as usize + 1;
            let size = ((header >> 14) & 0x3ff) as usize;
            decode_meshlet_raw(
                &mut rv,
                &mut rt,
                vertex_count,
                triangle_count,
                &packed[p + 3..p + 3 + size],
            )
            .expect("stream decodes");
            p += 3 + size;
        }
        let t1 = timestamp();

        mbtime = if mbtime == 0.0 || t1 - t0 < mbtime {
            t1 - t0
        } else {
            mbtime
        };
    }

    println!(
        "MeshletCodec ({max_vertices}/{max_triangles}, packed): decode time {:.3} msec, {:.3}B tri/sec, {:.1} ns/meshlet",
        mbtime * 1000.0,
        (mesh.indices.len() / 3) as f64 / 1e9 / mbtime,
        mbtime * 1e9 / meshlets.len() as f64
    );
}

/// Appends the low `bits` of `value` to `data` through a bit accumulator: `acc`
/// holds the pending bits and `acc_bits` how many, flushing whole bytes as they
/// fill.
fn write_bits(data: &mut Vec<u8>, acc: &mut u32, acc_bits: &mut i32, value: u32, bits: i32) {
    assert!(value < (1u32 << bits));
    assert!(*acc_bits + bits <= 32);

    *acc |= value << *acc_bits;
    *acc_bits += bits;

    while *acc_bits >= 8 {
        data.push((*acc & 0xff) as u8);
        *acc >>= 8;
        *acc_bits -= 8;
    }
}

/// Encodes clusters in a DXR-compatible form: topology through the meshlet
/// codec, positions as a shared-exponent 24-bit anchor with per-axis bit-packed
/// offsets. Reports per-triangle byte cost split into headers, positions, and
/// topology, plus decode throughput.
pub fn encode_meshlets_dxr(mesh: &Mesh, max_triangles: usize, min_exp: i32, level: i32) {
    // Clusters optimized for ray tracing.
    let min_triangles = max_triangles / 4;
    let max_vertices = 256usize;
    let fill_weight = 0.25f32;
    let positions = mesh.position_floats();
    let bytes = mesh.vertex_bytes();

    let max_meshlets = build_meshlets_bound(mesh.indices.len(), max_vertices, min_triangles);

    // Cluster on position-only topology: a ray tracing BVH sees only positions,
    // so weld vertices that attribute seams split apart before clustering.
    let mut shadow_indices = vec![0u32; mesh.indices.len()];
    generate_shadow_index_buffer(
        &mut shadow_indices,
        &mesh.indices,
        &bytes,
        mesh.vertices.len(),
        12,
        VERTEX_SIZE,
    );

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];
    let count = build_meshlets_spatial(
        &mut MeshletBuffers {
            meshlets: &mut meshlets,
            vertices: &mut meshlet_vertices,
            triangles: &mut meshlet_triangles,
        },
        &shadow_indices,
        &Positions {
            data: &positions,
            count: mesh.vertices.len(),
            stride: VERTEX_SIZE,
        },
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
    meshlets.truncate(count);

    if let Some(last) = meshlets.last() {
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    for m in &meshlets {
        optimize_meshlet_level(
            &mut meshlet_vertices
                [m.vertex_offset as usize..(m.vertex_offset + m.vertex_count) as usize],
            m.vertex_count as usize,
            &mut meshlet_triangles
                [m.triangle_offset as usize..(m.triangle_offset + m.triangle_count * 3) as usize],
            m.triangle_count as usize,
            level,
        );
    }

    // A shared exponent for the whole mesh: at least min_exp (the precision
    // requirement) and large enough for every cluster's Compressed1 encoding.
    let mut exponent = min_exp;

    for m in &meshlets {
        let mut minv = [f32::MAX; 3];
        let mut maxv = [f32::MIN; 3];

        for j in 0..m.vertex_count as usize {
            let v = meshlet_vertices[m.vertex_offset as usize + j] as usize;
            let p = [positions[v * 8], positions[v * 8 + 1], positions[v * 8 + 2]];
            for k in 0..3 {
                minv[k] = minv[k].min(p[k]);
                maxv[k] = maxv[k].max(p[k]);
            }
        }

        let cexp = compute_position_exponent(minv, maxv, min_exp, 16);
        exponent = exponent.max(cexp);
    }

    let mut packed: Vec<u8> = Vec::new();
    let mut stats_headers = 0usize;
    let mut stats_positions = 0usize;
    let mut stats_topology = 0usize;

    for m in &meshlets {
        let vc = m.vertex_count as usize;
        let tc = m.triangle_count as usize;
        let to = m.triangle_offset as usize;

        // Topology via the meshlet codec (decoded with decode_meshlet later).
        let mut topology = [0u8; 1024];
        assert!(encode_meshlet_bound(0, max_triangles) <= topology.len());
        let tops = encode_meshlet(
            &mut topology,
            &[],
            0,
            &meshlet_triangles[to..to + tc * 3],
            tc,
        );
        assert!(tops > 0, "topology encodes");

        // Positions: a 24-bit anchor plus up-to-16-bit offsets per axis.
        let scale = 2.0f32.powi(exponent);

        let mut quantized = [[0i32; 3]; 256];
        let mut anchor = [i32::MAX; 3];

        for j in 0..vc {
            let v = meshlet_vertices[m.vertex_offset as usize + j] as usize;
            let p = [positions[v * 8], positions[v * 8 + 1], positions[v * 8 + 2]];
            for k in 0..3 {
                quantized[j][k] = (p[k] / scale).round() as i32;
                anchor[k] = anchor[k].min(quantized[j][k]);
            }
        }

        // Optimal per-cluster per-axis bit counts.
        let mut bits = [1i32; 3];
        for q in quantized.iter().take(vc) {
            for k in 0..3 {
                let v = q[k] - anchor[k];
                assert!((0..1 << 16).contains(&v));
                while v >= (1 << bits[k]) {
                    bits[k] += 1;
                }
            }
        }

        // One size word plus the three DXR Compressed1 position header words.
        let header: [u32; 4] = [
            (vc as u32 - 1) | ((tc as u32 - 1) << 8) | ((tops as u32) << 16),
            ((anchor[0] as u32) << 8) | (exponent + 127) as u32,
            ((anchor[1] as u32) << 8) | (((bits[1] - 1) as u32) << 4) | (bits[0] - 1) as u32,
            ((anchor[2] as u32) << 8) | (bits[2] - 1) as u32,
        ];

        for word in header {
            packed.extend_from_slice(&word.to_le_bytes());
        }

        let mut acc = 0u32;
        let mut acc_bits = 0i32;
        for q in quantized.iter().take(vc) {
            for k in 0..3 {
                write_bits(
                    &mut packed,
                    &mut acc,
                    &mut acc_bits,
                    (q[k] - anchor[k]) as u32,
                    bits[k],
                );
            }
        }
        if acc_bits != 0 {
            packed.push((acc & 0xff) as u8);
        }

        packed.extend_from_slice(&topology[..tops]);

        stats_headers += 16;
        stats_positions += (vc * (bits[0] + bits[1] + bits[2]) as usize).div_ceil(8);
        stats_topology += tops;
    }

    let mbc = compress(&packed);
    let tris = mesh.indices.len() / 3;

    println!(
        "MeshletCodecDXR ({max_triangles}@{exponent}): {} meshlets, {} bytes; {:.1} bytes/triangle ({:.1} headers, {:.1} positions, {:.1} topology); post-deflate: {:.1} bytes/triangle",
        meshlets.len(),
        packed.len(),
        packed.len() as f64 / tris as f64,
        stats_headers as f64 / tris as f64,
        stats_positions as f64 / tris as f64,
        stats_topology as f64 / tris as f64,
        mbc as f64 / tris as f64
    );

    let mut mbtime = 0f64;
    let mut mbsize = 0usize;

    for i in 0..10 {
        let mut clp = [0u8; 12 + 256 * 6];
        let mut clt = [0u8; 256 * 3 + 4];

        let t0 = timestamp();
        let mut p = 0usize;
        for _ in 0..meshlets.len() {
            let vertex_count = packed[p] as usize + 1;
            let triangle_count = packed[p + 1] as usize + 1;
            let topology_size = packed[p + 2] as usize | ((packed[p + 3] as usize) << 8);

            let position_bitsx = (packed[p + 8] & 15) as usize + 1;
            let position_bitsy = ((packed[p + 8] >> 4) & 15) as usize + 1;
            let position_bitsz = (packed[p + 12] & 15) as usize + 1;
            let position_size =
                (vertex_count * (position_bitsx + position_bitsy + position_bitsz)).div_ceil(8);

            // The DXR Compressed1 portion copies out as-is.
            clp[..12 + position_size].copy_from_slice(&packed[p + 4..p + 16 + position_size]);

            decode_meshlet(
                &mut [] as &mut [u32],
                &mut clt[..triangle_count * 3],
                0,
                triangle_count,
                &packed[p + 16 + position_size..p + 16 + position_size + topology_size],
            )
            .expect("topology decodes");

            p += 16 + position_size + topology_size;
            if i == 0 {
                mbsize += position_size + triangle_count * 3;
            }
        }
        let t1 = timestamp();

        mbtime = if mbtime == 0.0 || t1 - t0 < mbtime {
            t1 - t0
        } else {
            mbtime
        };
    }

    println!(
        "MeshletCodecDXR ({max_triangles}): decode time {:.3} msec, {:.3}B tri/sec, {:.3} GB/sec",
        mbtime * 1000.0,
        tris as f64 / 1e9 / mbtime,
        mbsize as f64 / mbtime * 1e-9
    );
}
