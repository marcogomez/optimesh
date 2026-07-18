//! Mesh loading and packing for the demo: OBJ input triangulated and welded
//! into an indexed interleaved vertex buffer, plus the quantized vertex
//! layouts the codec sections measure.

use gltfpack::fast_obj::read_obj;
use optimesh::indexgenerator::{generate_vertex_remap, remap_index_buffer, remap_vertex_buffer};
use optimesh::quantization::{quantize_half, quantize_snorm};

/// One interleaved vertex: position, normal, texture coordinates (32 bytes).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Vertex {
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub tx: f32,
    pub ty: f32,
}

/// Byte size of one interleaved [`Vertex`] (eight f32 fields).
pub const VERTEX_SIZE: usize = 32;

/// An indexed mesh: an interleaved vertex buffer plus a triangle index list.
#[derive(Clone, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    /// The vertices as raw bytes in their 32-byte interleaved layout.
    pub fn vertex_bytes(&self) -> Vec<u8> {
        vertex_bytes(&self.vertices)
    }

    /// The vertex data flattened to floats: consumed as strided positions (byte
    /// stride [`VERTEX_SIZE`]), with the normal and UV floats interleaved.
    pub fn position_floats(&self) -> Vec<f32> {
        self.vertices
            .iter()
            .flat_map(|v| [v.px, v.py, v.pz, v.nx, v.ny, v.nz, v.tx, v.ty])
            .collect()
    }
}

/// Serializes vertices into their interleaved little-endian byte layout.
pub fn vertex_bytes(vertices: &[Vertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * VERTEX_SIZE);
    for v in vertices {
        for f in [v.px, v.py, v.pz, v.nx, v.ny, v.nz, v.tx, v.ty] {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    bytes
}

/// Rebuilds vertices from the interleaved little-endian byte layout.
pub fn vertices_from_bytes(bytes: &[u8]) -> Vec<Vertex> {
    bytes
        .chunks_exact(VERTEX_SIZE)
        .map(|c| {
            let f = |i: usize| f32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
            Vertex {
                px: f(0),
                py: f(1),
                pz: f(2),
                nx: f(3),
                ny: f(4),
                nz: f(5),
                tx: f(6),
                ty: f(7),
            }
        })
        .collect()
}

/// Loads an OBJ: fan-triangulates, then welds identical corners into an
/// indexed mesh. Returns the mesh and the time after the raw parse (the
/// caller reports parse and reindex times separately).
pub fn parse_obj(path: &str, reindex: &mut f64) -> Mesh {
    let Ok(input) = std::fs::read(path) else {
        println!("Error loading {path}: file not found");
        return Mesh::default();
    };
    let obj = read_obj(&input, Some(path));

    let mut total_indices = 0usize;
    for &fv in &obj.face_vertices {
        if fv > 2 {
            total_indices += 3 * (fv as usize - 2);
        }
    }

    let mut corners = vec![Vertex::default(); total_indices];
    let mut vertex_offset = 0usize;
    let mut index_offset = 0usize;

    for &fv in &obj.face_vertices {
        if fv <= 2 {
            index_offset += fv as usize;
            continue;
        }
        for j in 0..fv as usize {
            let gi = obj.indices[index_offset + j];
            let (p, n, t) = (gi.p as usize, gi.n as usize, gi.t as usize);
            let v = Vertex {
                px: obj.positions[p * 3],
                py: obj.positions[p * 3 + 1],
                pz: obj.positions[p * 3 + 2],
                nx: obj.normals[n * 3],
                ny: obj.normals[n * 3 + 1],
                nz: obj.normals[n * 3 + 2],
                tx: obj.texcoords[t * 2],
                ty: obj.texcoords[t * 2 + 1],
            };

            // Fan triangulation: each triangle past the first reuses the
            // polygon's first corner (three slots back) and the previous corner.
            if j >= 3 {
                corners[vertex_offset] = corners[vertex_offset - 3];
                corners[vertex_offset + 1] = corners[vertex_offset - 1];
                vertex_offset += 2;
            }
            corners[vertex_offset] = v;
            vertex_offset += 1;
        }
        index_offset += fv as usize;
    }

    *reindex = crate::timestamp();

    if total_indices == 0 {
        return Mesh::default();
    }

    let corner_bytes = vertex_bytes(&corners);
    let mut remap = vec![0u32; total_indices];
    let total_vertices = generate_vertex_remap(&mut remap, None, &corner_bytes, VERTEX_SIZE);

    let mut result = Mesh {
        vertices: Vec::new(),
        indices: vec![0u32; total_indices],
    };
    remap_index_buffer(&mut result.indices, None, &remap);

    let mut vertex_data = vec![0u8; total_vertices * VERTEX_SIZE];
    remap_vertex_buffer(&mut vertex_data, &corner_bytes, VERTEX_SIZE, &remap);
    result.vertices = vertices_from_bytes(&vertex_data);

    result
}

/// Loads a mesh and prints its shape and load timings; None when empty.
pub fn load_mesh(path: &str) -> Option<Mesh> {
    let start = crate::timestamp();
    let mut middle = 0.0;
    let mesh = parse_obj(path, &mut middle);
    let end = crate::timestamp();

    if mesh.vertices.is_empty() {
        println!("Mesh {path} is empty, skipping");
        return None;
    }

    println!(
        "# {path}: {} vertices, {} triangles; read in {:.2} msec; indexed in {:.2} msec",
        mesh.vertices.len(),
        mesh.indices.len() / 3,
        (middle - start) * 1000.0,
        (end - middle) * 1000.0
    );
    Some(mesh)
}

/// Quantized vertex: half positions, 8-bit snorm normal, half UVs (16 bytes).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct PackedVertex {
    pub px: u16,
    pub py: u16,
    pub pz: u16,
    // Padding to a 4-byte boundary.
    pub pw: u16,
    pub nx: i8,
    pub ny: i8,
    pub nz: i8,
    pub nw: i8,
    pub tx: u16,
    pub ty: u16,
}

/// Quantized vertex with an octahedron-encoded normal aliasing the position
/// padding (12 bytes).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct PackedVertexOct {
    pub px: u16,
    pub py: u16,
    pub pz: u16,
    pub nu: i8,
    pub nv: i8,
    pub tx: u16,
    pub ty: u16,
}

/// A quantized vertex layout the codec sections can encode: its wire size and
/// serialization.
pub trait Packable: Default + Clone + PartialEq {
    /// Serialized size of one packed vertex, in bytes.
    const SIZE: usize;
    /// Quantizes a full-precision vertex into this packed layout.
    fn pack(v: &Vertex) -> Self;
    /// Appends the packed bytes to `out`.
    fn write(&self, out: &mut Vec<u8>);
}

impl Packable for PackedVertex {
    const SIZE: usize = 16;

    fn pack(v: &Vertex) -> Self {
        PackedVertex {
            px: quantize_half(v.px),
            py: quantize_half(v.py),
            pz: quantize_half(v.pz),
            pw: 0,
            nx: quantize_snorm(v.nx, 8) as i8,
            ny: quantize_snorm(v.ny, 8) as i8,
            nz: quantize_snorm(v.nz, 8) as i8,
            nw: 0,
            tx: quantize_half(v.tx),
            ty: quantize_half(v.ty),
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.px.to_le_bytes());
        out.extend_from_slice(&self.py.to_le_bytes());
        out.extend_from_slice(&self.pz.to_le_bytes());
        out.extend_from_slice(&self.pw.to_le_bytes());
        out.push(self.nx as u8);
        out.push(self.ny as u8);
        out.push(self.nz as u8);
        out.push(self.nw as u8);
        out.extend_from_slice(&self.tx.to_le_bytes());
        out.extend_from_slice(&self.ty.to_le_bytes());
    }
}

impl Packable for PackedVertexOct {
    const SIZE: usize = 12;

    fn pack(v: &Vertex) -> Self {
        // Octahedral normal encoding: divide by the L1 norm to project the
        // normal onto the unit octahedron, then, for the lower hemisphere, fold
        // the (u, v) point across the diagonals so it stays inside the square.
        let nsum = v.nx.abs() + v.ny.abs() + v.nz.abs();
        let nx = v.nx / nsum;
        let ny = v.ny / nsum;
        let nz = v.nz;

        let nu = if nz >= 0.0 {
            nx
        } else {
            (1.0 - ny.abs()) * if nx >= 0.0 { 1.0 } else { -1.0 }
        };
        let nv = if nz >= 0.0 {
            ny
        } else {
            (1.0 - nx.abs()) * if ny >= 0.0 { 1.0 } else { -1.0 }
        };

        PackedVertexOct {
            px: quantize_half(v.px),
            py: quantize_half(v.py),
            pz: quantize_half(v.pz),
            nu: quantize_snorm(nu, 8) as i8,
            nv: quantize_snorm(nv, 8) as i8,
            tx: quantize_half(v.tx),
            ty: quantize_half(v.ty),
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.px.to_le_bytes());
        out.extend_from_slice(&self.py.to_le_bytes());
        out.extend_from_slice(&self.pz.to_le_bytes());
        out.push(self.nu as u8);
        out.push(self.nv as u8);
        out.extend_from_slice(&self.tx.to_le_bytes());
        out.extend_from_slice(&self.ty.to_le_bytes());
    }
}

/// Packs the whole vertex buffer into `PV`'s wire bytes.
pub fn pack_mesh_bytes<PV: Packable>(vertices: &[Vertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len() * PV::SIZE);
    for v in vertices {
        PV::pack(v).write(&mut out);
    }
    out
}
