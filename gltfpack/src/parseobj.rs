//! Converts a parsed OBJ ([`crate::fast_obj`]) into gltfpack's document and mesh
//! model: one node per OBJ object, one mesh per contiguous run of faces with
//! the same material and primitive kind (welded with a vertex remap), and one
//! PBR material per .mtl material with diffuse color/texture and alpha carried
//! over.

use crate::cgltf::{
    AlphaMode, AttributeType, Document, Image, Material, Node, PrimitiveType, Scene, Texture,
};
use crate::data::{Attr, Mesh, Stream};
use crate::fast_obj::{read_obj, FastObjGroup, FastObjMesh};
use optimesh::indexgenerator::generate_vertex_remap;

/// Builds a mesh from one run of OBJ faces, welding identical face-vertices and
/// triangulating polygons (or splitting polylines into segments).
fn parse_mesh_obj(
    obj: &FastObjMesh,
    face_offset: usize,
    face_vertex_offset: usize,
    face_count: usize,
    face_vertex_count: usize,
    index_count: usize,
    mesh: &mut Mesh,
) {
    // Weld face-vertices by their (p, t, n) triple, hashed as raw bytes.
    let mut vbytes = Vec::with_capacity(face_vertex_count * 12);
    for k in 0..face_vertex_count {
        let ii = &obj.indices[face_vertex_offset + k];
        vbytes.extend_from_slice(&ii.p.to_le_bytes());
        vbytes.extend_from_slice(&ii.t.to_le_bytes());
        vbytes.extend_from_slice(&ii.n.to_le_bytes());
    }
    let mut remap = vec![0u32; face_vertex_count];
    let unique = generate_vertex_remap(&mut remap, None, &vbytes, 12);

    let nrm_stream = if obj.normals.len() / 3 > 1 { 1i32 } else { -1 };
    let tex_stream = if obj.texcoords.len() / 2 > 1 {
        1 + i32::from(nrm_stream >= 0)
    } else {
        -1
    };
    let col_stream = if obj.colors.len() / 3 > 1 {
        1 + i32::from(nrm_stream >= 0) + i32::from(tex_stream >= 0)
    } else {
        -1
    };

    let stream_count =
        1 + (nrm_stream >= 0) as usize + (tex_stream >= 0) as usize + (col_stream >= 0) as usize;
    mesh.streams = (0..stream_count)
        .map(|_| Stream {
            ty: AttributeType::Position,
            index: 0,
            target: 0,
            custom_name: None,
            data: vec![Attr::default(); unique],
        })
        .collect();
    mesh.streams[0].ty = AttributeType::Position;
    if nrm_stream >= 0 {
        mesh.streams[nrm_stream as usize].ty = AttributeType::Normal;
    }
    if tex_stream >= 0 {
        mesh.streams[tex_stream as usize].ty = AttributeType::Texcoord;
    }
    if col_stream >= 0 {
        mesh.streams[col_stream as usize].ty = AttributeType::Color;
    }

    mesh.indices = vec![0u32; index_count];

    for (vi, &target_remap) in remap.iter().enumerate() {
        let target = target_remap as usize;
        let ii = obj.indices[face_vertex_offset + vi];

        let p = ii.p as usize;
        mesh.streams[0].data[target] = Attr {
            f: [
                obj.positions[p * 3],
                obj.positions[p * 3 + 1],
                obj.positions[p * 3 + 2],
                0.0,
            ],
        };
        if nrm_stream >= 0 {
            let n = ii.n as usize;
            mesh.streams[nrm_stream as usize].data[target] = Attr {
                f: [
                    obj.normals[n * 3],
                    obj.normals[n * 3 + 1],
                    obj.normals[n * 3 + 2],
                    0.0,
                ],
            };
        }
        if tex_stream >= 0 {
            let t = ii.t as usize;
            mesh.streams[tex_stream as usize].data[target] = Attr {
                f: [
                    obj.texcoords[t * 2],
                    1.0 - obj.texcoords[t * 2 + 1],
                    0.0,
                    0.0,
                ],
            };
        }
        if col_stream >= 0 {
            mesh.streams[col_stream as usize].data[target] = Attr {
                f: [
                    obj.colors[p * 3],
                    obj.colors[p * 3 + 1],
                    obj.colors[p * 3 + 2],
                    0.0,
                ],
            };
        }
    }

    let mut vertex_offset = 0;
    let mut index_offset = 0;
    for fi in 0..face_count {
        let fv = obj.face_vertices[face_offset + fi] as usize;
        if mesh.ty == PrimitiveType::Lines {
            for vi in 1..fv {
                let to = index_offset + (vi - 1) * 2;
                mesh.indices[to] = remap[vertex_offset + vi - 1];
                mesh.indices[to + 1] = remap[vertex_offset + vi];
            }
            vertex_offset += fv;
            index_offset += (fv - 1) * 2;
        } else {
            for vi in 2..fv {
                let to = index_offset + (vi - 2) * 3;
                mesh.indices[to] = remap[vertex_offset];
                mesh.indices[to + 1] = remap[vertex_offset + vi - 1];
                mesh.indices[to + 2] = remap[vertex_offset + vi];
            }
            vertex_offset += fv;
            index_offset += (fv - 2) * 3;
        }
    }
}

/// Builds the document's images, textures, and materials from the OBJ's .mtl
/// materials: a PBR material per .mtl entry (white base color modulated by the
/// diffuse texture when mapped, else the diffuse color; metallic 0, roughness
/// 1), with the alpha mode from the dissolve and its map. Only diffuse maps
/// become images, so unmapped .mtl textures never enter the document.
fn parse_materials_obj(obj: &FastObjMesh, doc: &mut Document) {
    let mut diffuse_maps: Vec<u32> = Vec::new();
    for material in &obj.materials {
        if material.map_diffuse != 0 && !diffuse_maps.contains(&material.map_diffuse) {
            diffuse_maps.push(material.map_diffuse);
        }
    }

    for &id in &diffuse_maps {
        let uri = obj.textures[id as usize]
            .name
            .clone()
            .map(|name| name.replace('\\', "/"));
        doc.images.push(Image {
            uri,
            ..Default::default()
        });
    }

    for i in 0..diffuse_maps.len() {
        doc.textures.push(Texture {
            image: Some(i),
            ..Default::default()
        });
    }

    for om in &obj.materials {
        let mut gm = Material {
            name: om.name.clone(),
            has_pbr_metallic_roughness: true,
            alpha_cutoff: 0.5,
            ..Default::default()
        };
        gm.pbr_metallic_roughness.base_color_factor = [1.0, 1.0, 1.0, 1.0];
        gm.pbr_metallic_roughness.metallic_factor = 0.0;
        gm.pbr_metallic_roughness.roughness_factor = 1.0;

        if om.map_diffuse != 0 {
            let index = diffuse_maps
                .iter()
                .position(|&id| id == om.map_diffuse)
                .expect("every diffuse map was collected");
            gm.pbr_metallic_roughness.base_color_texture.texture = Some(index);
            gm.pbr_metallic_roughness.base_color_texture.scale = 1.0;

            gm.alpha_mode = if matches!(om.illumination_model, 4 | 6 | 7 | 9) {
                AlphaMode::Mask
            } else {
                AlphaMode::Opaque
            };
        } else {
            gm.pbr_metallic_roughness.base_color_factor[..3].copy_from_slice(&om.diffuse);
        }

        if om.map_dissolve != 0 {
            if om.map_diffuse != 0
                && obj.textures[om.map_diffuse as usize].name
                    != obj.textures[om.map_dissolve as usize].name
            {
                eprintln!(
                    "Warning: material has different diffuse and alpha textures (Kd: {}, d: {}) and might not render correctly",
                    obj.textures[om.map_diffuse as usize].name.as_deref().unwrap_or(""),
                    obj.textures[om.map_dissolve as usize].name.as_deref().unwrap_or("")
                );
            }

            gm.alpha_mode = AlphaMode::Blend;
        } else if om.dissolve < 1.0 {
            gm.pbr_metallic_roughness.base_color_factor[3] = om.dissolve;

            gm.alpha_mode = AlphaMode::Blend;
        }

        doc.materials.push(gm);
    }
}

/// Splits one OBJ object's faces into meshes by material and primitive kind.
fn parse_mesh_group_obj(obj: &FastObjMesh, og: &FastObjGroup, node: usize, meshes: &mut Vec<Mesh>) {
    let mut face_vertex_offset = og.index_offset as usize;
    let mut face_offset = og.face_offset as usize;
    let face_end = (og.face_offset + og.face_count) as usize;

    while face_offset < face_end {
        let mi = obj.face_materials[face_offset];
        let isl = obj.face_lines.get(face_offset).copied().unwrap_or(0);

        let mut face_count = 0;
        let mut face_vertex_count = 0;
        let mut index_count = 0;
        let mut fj = face_offset;
        while fj < face_end
            && obj.face_materials[fj] == mi
            && (obj.face_lines.is_empty() || obj.face_lines[fj] == isl)
        {
            let fv = obj.face_vertices[fj] as usize;
            face_count += 1;
            face_vertex_count += fv;
            index_count += if isl != 0 { (fv - 1) * 2 } else { (fv - 2) * 3 };
            fj += 1;
        }

        let mut mesh = Mesh {
            material: if obj.materials.is_empty() {
                None
            } else {
                Some(mi as usize)
            },
            ty: if isl != 0 {
                PrimitiveType::Lines
            } else {
                PrimitiveType::Triangles
            },
            targets: 0,
            nodes: vec![node],
            ..Default::default()
        };
        parse_mesh_obj(
            obj,
            face_offset,
            face_vertex_offset,
            face_count,
            face_vertex_count,
            index_count,
            &mut mesh,
        );
        meshes.push(mesh);

        face_offset += face_count;
        face_vertex_offset += face_vertex_count;
    }
}

/// Parses an OBJ document into a [`Document`] (materials, nodes, one scene) and
/// its meshes. `path` locates the OBJ on disk so .mtl libraries and textures
/// resolve against its directory.
pub fn parse_obj(input: &[u8], path: Option<&str>) -> (Document, Vec<Mesh>) {
    let obj = read_obj(input, path);

    let fallback_materials = obj.materials.iter().filter(|m| m.fallback).count();
    if fallback_materials > 0 {
        eprintln!(
            "Warning: {fallback_materials}/{} materials could not be loaded from mtllib",
            obj.materials.len()
        );
    }

    let mut doc = Document::default();
    parse_materials_obj(&obj, &mut doc);
    for og in &obj.objects {
        doc.nodes.push(Node {
            name: og.name.clone(),
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            ..Default::default()
        });
    }

    doc.scenes.push(Scene {
        nodes: (0..obj.objects.len()).collect(),
        ..Default::default()
    });
    doc.scene = Some(0);

    let mut meshes = Vec::new();
    for (oi, og) in obj.objects.iter().enumerate() {
        parse_mesh_group_obj(&obj, og, oi, &mut meshes);
    }

    (doc, meshes)
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::data::{Settings, TextureMode, TEXTURE_KIND_COUNT};
    use crate::gltfpack::process;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn gp_process_obj(
            obj_path: *const u8,
            fi: *const i32,
            ff: *const f32,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_bin: *mut u8,
            out_bin_len: *mut i32,
            out_fb: *mut u8,
            out_fb_len: *mut i32,
            out_fb_size: *mut i32,
            out_bufferspec: *mut i32,
        ) -> i32;
    }

    /// Builds Settings from the 36-int / 2-float layout shared with the oracle.
    fn build_settings(fi: &[i32; 36], ff: &[f32; 2]) -> Settings {
        let mut s = Settings {
            pos_bits: fi[0],
            tex_bits: fi[1],
            nrm_bits: fi[2],
            col_bits: fi[3],
            pos_normalized: fi[4] != 0,
            pos_float: fi[5] != 0,
            tex_float: fi[6] != 0,
            nrm_float: fi[7] != 0,
            trn_bits: fi[8],
            rot_bits: fi[9],
            scl_bits: fi[10],
            anim_freq: fi[11],
            anim_const: fi[12] != 0,
            keep_nodes: fi[13] != 0,
            keep_materials: fi[14] != 0,
            keep_extras: fi[15] != 0,
            keep_attributes: fi[16] != 0,
            mesh_dedup: fi[17] != 0,
            mesh_merge: fi[18] != 0,
            mesh_instancing: fi[19] != 0,
            mesh_interleaved: fi[20] != 0,
            mesh_tangents: fi[21] != 0,
            simplify_aggressive: fi[22] != 0,
            simplify_lock_borders: fi[23] != 0,
            simplify_attributes: fi[24] != 0,
            simplify_scaled: fi[25] != 0,
            simplify_permissive: fi[26] != 0,
            texture_ktx2: fi[27] != 0,
            texture_webp: fi[28] != 0,
            texture_embed: fi[29] != 0,
            texture_ref: fi[30] != 0,
            quantize: fi[31] != 0,
            compress: fi[32] != 0,
            compressmore: fi[33] != 0,
            compresskhr: fi[34] != 0,
            fallback: fi[35] != 0,
            simplify_ratio: ff[0],
            simplify_error: ff[1],
            ..Default::default()
        };
        for k in 0..TEXTURE_KIND_COUNT {
            s.texture_mode[k] = TextureMode::Raw;
        }
        s
    }

    /// Draws a random but valid settings layout: bit counts within their ranges
    /// and the boolean flags coin-flipped.
    fn random_settings(rng: &mut ChaCha8Rng) -> ([i32; 36], [f32; 2]) {
        let mut fi = [0i32; 36];
        fi[0] = rng.gen_range(1..16);
        fi[1] = rng.gen_range(1..16);
        fi[2] = rng.gen_range(2..16);
        fi[3] = rng.gen_range(2..16);
        fi[8] = rng.gen_range(1..24);
        fi[9] = rng.gen_range(4..16);
        fi[10] = rng.gen_range(1..24);
        fi[11] = rng.gen_range(1..60);
        for k in [
            4usize, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 31, 32,
            33, 34, 35,
        ] {
            fi[k] = rng.gen_bool(0.5) as i32;
        }
        let ff = [
            [1.0f32, 0.5, 0.25][rng.gen_range(0..3)],
            [0.0f32, 0.01][rng.gen_range(0..2)],
        ];
        (fi, ff)
    }

    /// A minimal PNG header (signature + IHDR) that the image analyzers can
    /// parse for dimensions and alpha; `color_type` 2 is RGB, 6 is RGBA.
    fn fake_png(color_type: u8) -> Vec<u8> {
        let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&4u32.to_be_bytes());
        png.extend_from_slice(&4u32.to_be_bytes());
        png.extend_from_slice(&[8, color_type, 0, 0, 0]);
        png.extend_from_slice(&[0; 4]);
        png
    }

    /// A random .mtl whose materials cover the shapes `parse_materials_obj`
    /// distinguishes: diffuse color vs diffuse map, partial dissolve, dissolve
    /// maps (matching or not matching the diffuse map), and mask-mode illum
    /// values. Texture references use the absolute paths in `textures`.
    fn random_mtl(rng: &mut ChaCha8Rng, materials: usize, textures: &[String]) -> String {
        let mut s = String::new();
        for mi in 0..materials {
            s += &format!("newmtl mat{mi}\n");
            if rng.gen_bool(0.7) {
                s += &format!(
                    "Kd {:.3} {:.3} {:.3}\n",
                    rng.gen_range(0.0f64..1.0),
                    rng.gen_range(0.0f64..1.0),
                    rng.gen_range(0.0f64..1.0)
                );
            }
            if rng.gen_bool(0.5) {
                s += &format!("map_Kd {}\n", textures[rng.gen_range(0..textures.len())]);
            }
            if rng.gen_bool(0.3) {
                s += &format!("d {:.3}\n", rng.gen_range(0.0f64..1.2));
            }
            if rng.gen_bool(0.3) {
                s += &format!("map_d {}\n", textures[rng.gen_range(0..textures.len())]);
            }
            if rng.gen_bool(0.3) {
                s += &format!("illum {}\n", rng.gen_range(0..10));
            }
        }
        s
    }

    /// A random OBJ with positions/normals/texcoords and triangle faces (some
    /// objects/groups), using valid 1-based indices, optionally referencing the
    /// .mtl library's materials.
    fn random_obj(rng: &mut ChaCha8Rng, materials: usize) -> String {
        let mut s = String::new();
        if materials > 0 {
            s += "mtllib lib.mtl\n";
        }
        let n = rng.gen_range(3..12);
        for _ in 0..n {
            s += &format!(
                "v {:.3} {:.3} {:.3}\n",
                rng.gen_range(-5.0f64..5.0),
                rng.gen_range(-5.0f64..5.0),
                rng.gen_range(-5.0f64..5.0)
            );
        }
        for _ in 0..n {
            s += &format!(
                "vn {:.3} {:.3} {:.3}\n",
                rng.gen_range(-1.0f64..1.0),
                rng.gen_range(-1.0f64..1.0),
                rng.gen_range(-1.0f64..1.0)
            );
        }
        for _ in 0..n {
            s += &format!(
                "vt {:.3} {:.3}\n",
                rng.gen_range(0.0f64..1.0),
                rng.gen_range(0.0f64..1.0)
            );
        }
        for o in 0..rng.gen_range(1..3) {
            if rng.gen_bool(0.5) {
                s += &format!("o object{o}\n");
            }
            for _ in 0..rng.gen_range(1..6) {
                if materials > 0 && rng.gen_bool(0.5) {
                    // One undefined name past the end exercises fallbacks.
                    s += &format!("usemtl mat{}\n", rng.gen_range(0..=materials));
                }
                let mut line = String::from("f");
                for _ in 0..3 {
                    let v = rng.gen_range(1..=n);
                    line += &format!(" {v}/{v}/{v}");
                }
                s += &line;
                s += "\n";
            }
        }
        s
    }

    /// Drives random OBJ and .mtl inputs through both pipelines and asserts the
    /// JSON, binary, and fallback outputs are identical.
    #[test]
    fn process_obj_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(4000);
        // Process-unique dir so concurrent test binaries cannot race on files.
        let dir = std::env::temp_dir().join(format!("gltfpack_rs_proc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.obj");
        let mut cpath = path.to_str().unwrap().as_bytes().to_vec();
        cpath.push(0);

        // Texture pool: real (header-only) PNGs with and without alpha, plus a
        // path that stays missing, referenced absolutely so both sides resolve
        // them identically without an input directory.
        let textures: Vec<String> = ["rgb.png", "rgba.png", "missing.png"]
            .iter()
            .map(|n| dir.join(n).to_str().unwrap().to_string())
            .collect();
        std::fs::write(&textures[0], fake_png(2)).unwrap();
        std::fs::write(&textures[1], fake_png(6)).unwrap();

        for _ in 0..2000 {
            let materials = if rng.gen_bool(0.6) {
                rng.gen_range(1usize..4)
            } else {
                0
            };
            if materials > 0 {
                std::fs::write(
                    dir.join("lib.mtl"),
                    random_mtl(&mut rng, materials, &textures),
                )
                .unwrap();
            } else {
                std::fs::remove_file(dir.join("lib.mtl")).ok();
            }
            let obj = random_obj(&mut rng, materials);
            std::fs::write(&path, &obj).unwrap();
            let (fi, ff) = random_settings(&mut rng);
            let settings = build_settings(&fi, &ff);

            let (mut doc, mut meshes) = parse_obj(obj.as_bytes(), path.to_str());
            let out = process(
                &mut doc,
                &mut meshes,
                &mut [],
                &settings,
                None,
                None,
                "EXT_meshopt_compression",
            );

            let mut o_json = vec![0u8; 1 << 18];
            let mut o_json_len = 0i32;
            let mut o_bin = vec![0u8; 1 << 18];
            let mut o_bin_len = 0i32;
            let mut o_fb = vec![0u8; 1 << 18];
            let mut o_fb_len = 0i32;
            let mut o_fb_size = 0i32;
            let mut o_bufferspec = 0i32;
            let rc = unsafe {
                gp_process_obj(
                    cpath.as_ptr(),
                    fi.as_ptr(),
                    ff.as_ptr(),
                    o_json.as_mut_ptr(),
                    &mut o_json_len,
                    o_bin.as_mut_ptr(),
                    &mut o_bin_len,
                    o_fb.as_mut_ptr(),
                    &mut o_fb_len,
                    &mut o_fb_size,
                    &mut o_bufferspec,
                )
            };
            assert_eq!(rc, 0, "oracle parseObj/process failed\n{obj}");
            assert_eq!(
                out.json,
                std::str::from_utf8(&o_json[..o_json_len as usize]).unwrap(),
                "json\n{obj}"
            );
            assert_eq!(out.bin, &o_bin[..o_bin_len as usize], "bin\n{obj}");
            assert_eq!(out.fallback, &o_fb[..o_fb_len as usize], "fallback\n{obj}");
            assert_eq!(out.bufferspec_pos as i32, o_bufferspec, "bufferspec\n{obj}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
