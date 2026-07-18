//! OBJ dumps to stderr for visual inspection of clusters and LOD cuts (stdout
//! stays reserved for statistics).

use crate::mesh::Vertex;

/// Writes vertices (and faces, when given) as OBJ. With `recompute_normals`,
/// smooth normals are rebuilt from face geometry instead of using the stored
/// ones.
pub fn dump_obj(vertices: &[Vertex], indices: &[u32], recompute_normals: bool) {
    let mut normals = Vec::new();

    if recompute_normals {
        normals = vec![0f32; vertices.len() * 3];

        for tri in indices.chunks_exact(3) {
            let va = &vertices[tri[0] as usize];
            let vb = &vertices[tri[1] as usize];
            let vc = &vertices[tri[2] as usize];

            let nx = (vb.py - va.py) * (vc.pz - va.pz) - (vb.pz - va.pz) * (vc.py - va.py);
            let ny = (vb.pz - va.pz) * (vc.px - va.px) - (vb.px - va.px) * (vc.pz - va.pz);
            let nz = (vb.px - va.px) * (vc.py - va.py) - (vb.py - va.py) * (vc.px - va.px);

            for &index in tri {
                normals[index as usize * 3] += nx;
                normals[index as usize * 3 + 1] += ny;
                normals[index as usize * 3 + 2] += nz;
            }
        }
    }

    for (i, v) in vertices.iter().enumerate() {
        let (mut nx, mut ny, mut nz) = (v.nx, v.ny, v.nz);

        if recompute_normals {
            nx = normals[i * 3];
            ny = normals[i * 3 + 1];
            nz = normals[i * 3 + 2];

            let l = (nx * nx + ny * ny + nz * nz).sqrt();
            let s = if l == 0.0 { 0.0 } else { 1.0 / l };

            nx *= s;
            ny *= s;
            nz *= s;
        }

        eprintln!("v {:.6} {:.6} {:.6}", v.px, v.py, v.pz);
        eprintln!("vn {nx:.6} {ny:.6} {nz:.6}");
    }

    dump_faces(indices);
}

/// Writes one named OBJ object with the given faces (vertices are assumed to
/// have been dumped already).
pub fn dump_obj_section(section: &str, indices: &[u32]) {
    eprintln!("o {section}");
    dump_faces(indices);
}

/// Writes one OBJ `f` line per triangle, using 1-based `position//normal`
/// indices.
fn dump_faces(indices: &[u32]) {
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] + 1, tri[1] + 1, tri[2] + 1);
        eprintln!("f {a}//{a} {b}//{b} {c}//{c}");
    }
}
