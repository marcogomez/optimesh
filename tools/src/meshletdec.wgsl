// A portable GPU decoder for meshlet data produced by encode_meshlet, meant as
// a starting point for applications that decode meshlets on the GPU.
//
// decodeMeshlets decodes a set of meshlets, one thread per meshlet, each
// independently. Output vertex and triangle data is written as one u32 per
// element (triangles packed as 0x00ccbbaa), matching decode_meshlet with u32
// vertex and triangle outputs. If other formats are needed, adjust the writes;
// for triangle data it can help to stage into workgroup memory and coalesce
// 32-bit writes to global memory.
//
// The byte stream layout is exactly the one encode_meshlet emits; the meshlet
// descriptor and output layout below are this decoder's own GPU contract.

struct MeshletDesc {
    stream_offset: u32,
    output_offset: u32,
    encoded_size: u32,
    vertex_count: u32,
    triangle_count: u32,
}

struct Config {
    meshlet_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> gStream: array<u32>;
@group(0) @binding(1) var<storage, read> gMeshlets: array<MeshletDesc>;
@group(0) @binding(2) var<storage, read_write> gOutput: array<u32>;
@group(0) @binding(3) var<uniform> gConfig: Config;

// The stream is stored as u32 words; read one byte at an absolute byte offset.
fn loadByte(p: u32) -> u32 {
    let word = gStream[p >> 2u];
    return (word >> ((p & 3u) * 8u)) & 0xffu;
}

fn decodeVertices(out_vertices: u32, ctrl: u32, data_start: u32, bound: u32, vertex_count: u32) -> u32 {
    var last = 0xffffffffu;
    var data = data_start;

    var i = 0u;
    loop {
        if i >= vertex_count { break; }

        if data > bound {
            return 0xffffffffu;
        }

        let code4 = loadByte(ctrl + i / 4u);

        for (var k = 0u; k < 4u; k = k + 1u) {
            let code = ((code4 >> k) & 1u) | ((code4 >> (k + 3u)) & 2u);
            let length = select(code, 4u, code4 == 0xffu);

            // branchlessly read up to 4 bytes, masking off the unused high bytes
            let mask = select((1u << ((8u * length) & 31u)) - 1u, 0xffffffffu, length == 4u);
            let v = (loadByte(data + 0u) | (loadByte(data + 1u) << 8u) | (loadByte(data + 2u) << 16u) | (loadByte(data + 3u) << 24u)) & mask;

            // unzigzag + 1, wrapping (last starts at ~0 so the first index is d)
            let d = (v >> 1u) ^ (0u - (v & 1u));
            let r = last + d + 1u;

            if i + k < vertex_count {
                gOutput[out_vertices + i + k] = r;
            }

            data = data + length;
            last = r;
        }

        i = i + 4u;
    }

    return data;
}

fn decodeTriangle(
    code: u32,
    extra0: u32,
    extra1: u32,
    extra2: u32,
    fifo0: ptr<function, u32>,
    fifo1: ptr<function, u32>,
    fifo2: ptr<function, u32>,
    next: ptr<function, u32>,
    extra: ptr<function, u32>,
) -> u32 {
    // reuse: 0-1 extra vertices
    let fifo = select(select(*fifo2, *fifo1, code < 8u), *fifo0, code < 4u);
    let edge = fifo >> ((code << 3u) & 16u); // shift by 16 for the odd edge of each triangle
    let c_reuse = select(*next, extra0, (code & 1u) == 1u);

    // restart: 0-3 extra vertices
    let extran = code & 3u;
    var a = select(*next, extra0, extran > 0u);
    var b = select(*next + (1u - extran), extra1, extran > 1u);
    var c = select(*next + (2u - extran), extra2, extran > 2u);

    // select between reuse and restart and repack into edge format (0xcbac)
    a = select((edge >> 8u) & 0xffu, a, code >= 12u);
    b = select(edge & 0xffu, b, code >= 12u);
    c = select(c_reuse, c, code >= 12u);

    let tri = c | (a << 8u) | (b << 16u) | (c << 24u);

    // advance next/extra; reuse codes use 1 lsb for extra count, restart 2 lsbs
    let extrab = select(3u, 1u, code < 12u);
    *next = *next + (extrab - (code & extrab));
    *extra = *extra + (code & extrab);

    // rotate fifo
    *fifo2 = *fifo1;
    *fifo1 = *fifo0;
    *fifo0 = tri;

    // output triangle drops the extra edge vertex (0xcbac => 0xcba)
    return tri >> 8u;
}

fn decodeTriangles(out_triangles: u32, codes: u32, extra_start: u32, bound: u32, triangle_count: u32) -> u32 {
    var next = 0u;
    var fifo0 = 0u;
    var fifo1 = 0u;
    var fifo2 = 0u; // two edge fifo entries packed per uint: 0xcbac
    var extra = extra_start;

    var i = 0u;
    loop {
        if i >= triangle_count { break; }

        if extra > bound {
            return 0xffffffffu;
        }

        let codeg = loadByte(codes + i / 2u);

        // first triangle
        var extra0 = loadByte(extra + 0u);
        var extra1 = loadByte(extra + 1u);
        var extra2 = loadByte(extra + 2u);
        var tri = decodeTriangle(codeg & 15u, extra0, extra1, extra2, &fifo0, &fifo1, &fifo2, &next, &extra);
        gOutput[out_triangles + i] = tri;

        // second triangle, if any
        extra0 = loadByte(extra + 0u);
        extra1 = loadByte(extra + 1u);
        extra2 = loadByte(extra + 2u);
        tri = decodeTriangle(codeg >> 4u, extra0, extra1, extra2, &fifo0, &fifo1, &fifo2, &next, &extra);

        if i + 1u < triangle_count {
            gOutput[out_triangles + i + 1u] = tri;
        }

        i = i + 2u;
    }

    return extra;
}

fn decodeMeshlet(out_vertices: u32, vertex_count: u32, out_triangles: u32, triangle_count: u32, buffer: u32, buffer_size: u32) -> i32 {
    let codes_size = (triangle_count + 1u) / 2u;
    let ctrl_size = (vertex_count + 3u) / 4u;
    let gap_size = select(0u, 16u - (codes_size + ctrl_size), codes_size + ctrl_size < 16u);

    if buffer_size < codes_size + ctrl_size + gap_size {
        return -2;
    }

    let end = buffer + buffer_size;
    let codes = end - codes_size;
    let ctrl = codes - ctrl_size;
    var data = buffer;

    // the gap guarantees at least 16 bytes past bound so the decoder can over-read safely
    let bound = ctrl - gap_size;

    data = decodeVertices(out_vertices, ctrl, data, bound, vertex_count);
    if data == 0xffffffffu {
        return -2;
    }

    data = decodeTriangles(out_triangles, codes, data, bound, triangle_count);
    if data == 0xffffffffu {
        return -2;
    }

    return select(-3, 0, data == bound);
}

@compute @workgroup_size(32)
fn decodeMeshlets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if tid >= gConfig.meshlet_count {
        return;
    }

    let desc = gMeshlets[tid];
    let out_vertices = desc.output_offset;
    let out_triangles = desc.output_offset + desc.vertex_count;

    let rc = decodeMeshlet(out_vertices, desc.vertex_count, out_triangles, desc.triangle_count, desc.stream_offset, desc.encoded_size);

    // on failure, write 0xffffffff to the first output word; decoding fails only
    // on corrupt input, so applications may not need this at all
    if rc < 0 {
        gOutput[desc.output_offset] = 0xffffffffu;
    }
}
