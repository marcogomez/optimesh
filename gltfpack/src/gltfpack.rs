//! Top-level document assembly: running the optimization pipeline over a parsed
//! document and serializing the result into the glTF JSON and binary chunks.

use crate::animation::process_animation;
use crate::cgltf::Document;
use crate::data::{
    Animation, BufferView, Compression, ImageInfo, MaterialInfo, Mesh, NodeInfo,
    QuantizationTexture, Settings, TextureInfo, TextureMode,
};
use crate::json::{comma, floats, number};
use crate::material::{
    analyze_materials, mark_needed_materials, merge_mesh_materials, merge_textures,
    optimize_materials,
};
use crate::mesh::{
    compare_mesh_nodes, compare_mesh_targets, compute_mesh_quality, dedup_meshes, detach_mesh,
    filter_empty_meshes, filter_streams, generate_tangents, has_instance_alpha, has_vertex_alpha,
    hash_mesh, merge_meshes_list, process_mesh,
};
use crate::node::{mark_animated, mark_needed_nodes, mark_scenes, remap_nodes};
use crate::stream::{
    compress_index_sequence, compress_index_stream, compress_vertex_stream,
    prepare_quantization_position, prepare_quantization_texture,
};
use crate::write::{
    write_animation, write_array, write_buffer_view, write_camera, write_extensions, write_extras,
    write_image, write_instances, write_joint_bind_matrices, write_light, write_material,
    write_mesh_geometry, write_mesh_node, write_mesh_node_instanced, write_node, write_sampler,
    write_scene, write_skin, write_texture, AccessorWriter, BufferViewWrite, ExtensionInfo,
    ImageSink, MeshGeom,
};
use std::collections::HashMap;

/// Library version as major*1000 + minor*10 + patch; [`version`] formats its
/// major.minor part.
const MESHOPTIMIZER_VERSION: u32 = 1010;

/// The version string embedded in the asset generator field, e.g. "1.1".
pub fn version() -> String {
    format!(
        "{}.{}",
        MESHOPTIMIZER_VERSION / 1000,
        (MESHOPTIMIZER_VERSION % 1000) / 10
    )
}

/// Output of [`process`]: the glTF JSON, binary chunk, the meshopt fallback
/// buffer (and its logical size), and the byte offset in `json` where the
/// caller must splice the `buffers` array.
pub struct ProcessOutput {
    /// The glTF JSON, without the enclosing object braces or the `buffers` array.
    pub json: String,
    /// The primary binary buffer (the GLB BIN chunk).
    pub bin: Vec<u8>,
    /// The uncompressed fallback buffer, empty unless a fallback was requested.
    pub fallback: Vec<u8>,
    /// Logical byte size of the uncompressed data, accumulated even when no
    /// fallback buffer is written.
    pub fallback_size: usize,
    /// Byte offset into `json` where the caller splices the `buffers` array.
    pub bufferspec_pos: usize,
}

/// Runs the full optimization pipeline over a parsed document and serializes
/// the result: dedups/merges/quantizes geometry, analyzes and prunes materials,
/// then emits every glTF section and the binary buffer. The document's
/// materials may be mutated (alpha modes reset).
pub fn process(
    doc: &mut Document,
    meshes: &mut Vec<Mesh>,
    animations: &mut [Animation],
    settings: &Settings,
    input_path: Option<&str>,
    output_path: Option<&str>,
    meshopt_ext: &str,
) -> ProcessOutput {
    for animation in animations.iter_mut() {
        process_animation(doc, animation, settings);
    }

    let mut nodes: Vec<NodeInfo> = vec![NodeInfo::default(); doc.nodes.len()];
    mark_scenes(doc, &mut nodes);
    mark_animated(doc, &mut nodes, animations);

    merge_mesh_materials(doc, meshes, settings);
    if settings.mesh_dedup {
        dedup_meshes(meshes, settings);
    }

    for mesh in meshes.iter_mut() {
        detach_mesh(doc, mesh, &nodes, settings);
    }

    let mut materials: Vec<MaterialInfo> = vec![MaterialInfo::default(); doc.materials.len()];
    let mut textures: Vec<TextureInfo> = vec![TextureInfo::default(); doc.textures.len()];
    let mut images: Vec<ImageInfo> = vec![ImageInfo::default(); doc.images.len()];

    // Mark materials that must keep blending because of per-vertex/instance alpha.
    for mesh in meshes.iter() {
        let mat_blend = mesh
            .material
            .is_some_and(|m| doc.materials[m].alpha_mode != crate::cgltf::AlphaMode::Opaque);
        if ((mat_blend || !mesh.variants.is_empty()) && has_vertex_alpha(mesh))
            || has_instance_alpha(&mesh.instances)
        {
            if let Some(m) = mesh.material {
                materials[m].mesh_alpha = true;
            }
            for variant in &mesh.variants {
                materials[variant.material.unwrap()].mesh_alpha = true;
            }
        }
    }

    analyze_materials(doc, &mut materials, &mut textures, &mut images);
    merge_textures(doc, &mut textures);
    optimize_materials(doc, &materials, &mut images, input_path);

    // Filter streams before merging so meshes with redundant streams can merge.
    for mesh in meshes.iter_mut() {
        let mut mi = mesh
            .material
            .map_or(MaterialInfo::default(), |m| materials[m].clone());
        for variant in &mesh.variants {
            let vi = &materials[variant.material.unwrap()];
            mi.needs_tangents |= vi.needs_tangents;
            mi.texture_set_mask |= vi.texture_set_mask;
            mi.unlit &= vi.unlit;
        }

        if !settings.keep_attributes {
            filter_streams(mesh, &mi);
        }
        if settings.mesh_tangents && (mi.needs_tangents || settings.keep_attributes) {
            generate_tangents(doc, mesh);
        }
    }

    merge_meshes_list(doc, meshes, settings);
    filter_empty_meshes(meshes);

    mark_needed_nodes(doc, &mut nodes, meshes, animations, settings);
    mark_needed_materials(doc, &mut materials, meshes, settings);

    if settings.simplify_scaled && settings.simplify_ratio < 1.0 {
        compute_mesh_quality(doc, meshes);
    }

    for mesh in meshes.iter_mut() {
        process_mesh(mesh, settings);
        if mesh.geometry_duplicate {
            hash_mesh(mesh);
        }
    }

    filter_empty_meshes(meshes); // some meshes may become empty after processing

    let qp = prepare_quantization_position(meshes, settings);
    let (qt_materials, qt_meshes) = prepare_quantization_texture(meshes, materials.len(), settings);
    let qt_dummy = QuantizationTexture {
        bits: settings.tex_bits,
        ..Default::default()
    };

    let mut json_images = String::new();
    let mut json_samplers = String::new();
    let mut json_textures = String::new();
    let mut json_materials = String::new();
    let mut json_accessors = String::new();
    let mut json_meshes = String::new();
    let mut json_nodes = String::new();
    let mut json_skins = String::new();
    let mut json_roots: Vec<String> = vec![String::new(); doc.scenes.len()];
    let mut json_animations = String::new();
    let mut json_cameras = String::new();
    let mut json_extensions = String::new();

    let mut views: Vec<BufferView> = Vec::new();

    let mut ext = ExtFlags::default();

    let mut accr_offset = 0usize;
    let mut node_offset = 0usize;
    let mut mesh_offset = 0usize;
    let mut texture_offset = 0usize;
    let mut material_offset = 0usize;

    for sampler in &doc.samplers {
        comma(&mut json_samplers);
        json_samplers.push('{');
        write_sampler(&mut json_samplers, sampler);
        json_samplers.push('}');
    }

    // No Basis or WebP encoder is available, so images are never pre-encoded.
    for image in &doc.images {
        let index = doc
            .images
            .iter()
            .position(|p| std::ptr::eq(p, image))
            .unwrap();
        let info = &images[index];
        comma(&mut json_images);
        json_images.push('{');
        let mut sink = ImageSink {
            json: &mut json_images,
            views: &mut views,
            output_path,
        };
        write_image(
            &mut sink, doc, image, info, None, index, input_path, settings,
        );
        json_images.push('}');
    }

    for (i, texture) in doc.textures.iter().enumerate() {
        if !textures[i].keep {
            continue;
        }
        comma(&mut json_textures);
        json_textures.push('{');
        let info = texture.image.map(|img| &images[img]);
        write_texture(&mut json_textures, texture, info, settings);
        json_textures.push('}');

        debug_assert_eq!(textures[i].remap, texture_offset as i32);
        texture_offset += 1;
        ext.texture_basisu |= texture.has_basisu;
        ext.texture_webp |= texture.has_webp;
    }

    for i in 0..doc.materials.len() {
        if !materials[i].keep {
            continue;
        }
        let material = &doc.materials[i];
        comma(&mut json_materials);
        json_materials.push('{');
        write_material(
            &mut json_materials,
            material,
            if settings.quantize && !settings.pos_float {
                Some(&qp)
            } else {
                None
            },
            if settings.quantize && !settings.tex_float {
                Some(&qt_materials[i])
            } else {
                None
            },
            &textures,
        );
        if settings.keep_extras {
            write_extras(&mut json_materials, &material.extras);
        }
        json_materials.push('}');

        materials[i].remap = material_offset as i32;
        material_offset += 1;
        ext.note_material(material, materials[i].uses_texture_transform);
    }

    let mut primitive_cache: HashMap<(u64, u64), (usize, usize)> = HashMap::new();

    let mut i = 0;
    while i < meshes.len() {
        let mesh_scene = meshes[i].scene;
        let mesh_skin = meshes[i].skin;
        let mesh_targets = meshes[i].targets;

        comma(&mut json_meshes);
        json_meshes.push_str("{\"primitives\":[");

        let mut pi = i;
        while pi < meshes.len() {
            if meshes[pi].scene != mesh_scene
                || meshes[pi].skin != mesh_skin
                || meshes[pi].targets != mesh_targets
            {
                break;
            }
            if pi > i && (!meshes[i].instances.is_empty() || !meshes[pi].instances.is_empty()) {
                break;
            }
            if !compare_mesh_nodes(&meshes[i], &meshes[pi]) {
                break;
            }
            if !compare_mesh_targets(&meshes[i], &meshes[pi]) {
                break;
            }

            let qt = if qt_meshes[pi] == usize::MAX {
                &qt_dummy
            } else {
                &qt_materials[qt_meshes[pi]]
            };

            comma(&mut json_meshes);

            if meshes[pi].geometry_duplicate {
                let key = (meshes[pi].geometry_hash[0], meshes[pi].geometry_hash[1]);
                if let Some(&(first, len)) = primitive_cache.get(&key) {
                    // Reuse previously written accessors.
                    let cached = json_meshes[first..first + len].to_string();
                    json_meshes.push_str(&cached);
                } else {
                    let first = json_meshes.len();
                    let mut geom = MeshGeom {
                        views: &mut views,
                        accessors: &mut json_accessors,
                        accr_offset: &mut accr_offset,
                        qp: &qp,
                        qt,
                        settings,
                    };
                    write_mesh_geometry(&mut json_meshes, &mut geom, &meshes[pi]);
                    primitive_cache.insert(key, (first, json_meshes.len() - first));
                }
            } else {
                let mut geom = MeshGeom {
                    views: &mut views,
                    accessors: &mut json_accessors,
                    accr_offset: &mut accr_offset,
                    qp: &qp,
                    qt,
                    settings,
                };
                write_mesh_geometry(&mut json_meshes, &mut geom, &meshes[pi]);
            }

            if let Some(m) = meshes[pi].material {
                json_meshes.push_str(",\"material\":");
                number(&mut json_meshes, materials[m].remap as usize);
            }

            if !meshes[pi].variants.is_empty() {
                json_meshes.push_str(",\"extensions\":{\"KHR_materials_variants\":{\"mappings\":[");
                for variant in &meshes[pi].variants {
                    let m = variant.material.unwrap();
                    comma(&mut json_meshes);
                    json_meshes.push_str("{\"material\":");
                    number(&mut json_meshes, materials[m].remap as usize);
                    json_meshes.push_str(",\"variants\":[");
                    number(&mut json_meshes, variant.variant);
                    json_meshes.push_str("]}");
                }
                json_meshes.push_str("]}}");
            }

            if settings.keep_extras {
                write_extras(&mut json_meshes, &meshes[pi].extras);
            }

            json_meshes.push('}');
            pi += 1;
        }

        json_meshes.push(']');

        if !meshes[i].target_weights.is_empty() {
            json_meshes.push_str(",\"weights\":");
            floats(&mut json_meshes, &meshes[i].target_weights);
        }

        if !meshes[i].target_names.is_empty() {
            json_meshes.push_str(",\"extras\":{\"targetNames\":[");
            for name in &meshes[i].target_names {
                comma(&mut json_meshes);
                json_meshes.push('"');
                json_meshes.push_str(name);
                json_meshes.push('"');
            }
            json_meshes.push_str("]}");
        }

        json_meshes.push('}');

        if !meshes[i].nodes.is_empty() {
            let mesh_nodes = meshes[i].nodes.clone();
            for &node_idx in &mesh_nodes {
                // Attach the mesh directly to its node when position quantization is identity.
                let identity = !settings.quantize
                    || settings.pos_float
                    || (qp.offset[0] == 0.0
                        && qp.offset[1] == 0.0
                        && qp.offset[2] == 0.0
                        && qp.node_scale == 1.0);
                if !nodes[node_idx].has_mesh && identity {
                    nodes[node_idx].has_mesh = true;
                    nodes[node_idx].mesh_index = mesh_offset;
                    nodes[node_idx].mesh_skin = mesh_skin;
                } else {
                    nodes[node_idx].mesh_nodes.push(node_offset);
                    write_mesh_node(
                        &mut json_nodes,
                        mesh_offset,
                        Some(&doc.nodes[node_idx]),
                        mesh_skin,
                        if settings.quantize && !settings.pos_float {
                            Some(&qp)
                        } else {
                            None
                        },
                    );
                    node_offset += 1;
                }
            }
        }

        if !meshes[i].instances.is_empty() {
            let scene = mesh_scene;
            comma(&mut json_roots[scene as usize]);
            number(&mut json_roots[scene as usize], node_offset);

            let has_color = meshes[i]
                .instances
                .iter()
                .any(|inst| inst.color != [1.0, 1.0, 1.0, 1.0]);
            let mut aw = AccessorWriter {
                views: &mut views,
                accessors: &mut json_accessors,
                accr_offset: &mut accr_offset,
                settings,
            };
            let instance_accr = write_instances(&mut aw, &meshes[i].instances, &qp, has_color);
            write_mesh_node_instanced(&mut json_nodes, mesh_offset, instance_accr, has_color);
            node_offset += 1;
        }

        if meshes[i].nodes.is_empty() && meshes[i].instances.is_empty() {
            let scene = mesh_scene;
            comma(&mut json_roots[scene as usize]);
            number(&mut json_roots[scene as usize], node_offset);
            write_mesh_node(
                &mut json_nodes,
                mesh_offset,
                None,
                mesh_skin,
                if settings.quantize && !settings.pos_float {
                    Some(&qp)
                } else {
                    None
                },
            );
            node_offset += 1;
        }

        mesh_offset += 1;
        ext.instancing |= !meshes[i].instances.is_empty();

        i = pi;
    }

    remap_nodes(doc, &mut nodes, &mut node_offset);

    for i in 0..doc.nodes.len() {
        if !nodes[i].keep {
            continue;
        }
        comma(&mut json_nodes);
        json_nodes.push('{');
        write_node(&mut json_nodes, &doc.nodes[i], i, &nodes);
        if settings.keep_extras {
            write_extras(&mut json_nodes, &doc.nodes[i].extras);
        }
        json_nodes.push('}');
    }

    for (i, scene) in doc.scenes.iter().enumerate() {
        for &n in &scene.nodes {
            if nodes[n].keep {
                comma(&mut json_roots[i]);
                number(&mut json_roots[i], nodes[n].remap as usize);
            }
        }
    }

    for skin in &doc.skins {
        let mut aw = AccessorWriter {
            views: &mut views,
            accessors: &mut json_accessors,
            accr_offset: &mut accr_offset,
            settings,
        };
        let matrix_accr = write_joint_bind_matrices(&mut aw, doc, skin, &qp);
        write_skin(&mut json_skins, skin, matrix_accr, &nodes);
    }

    for animation in animations.iter() {
        let mut aw = AccessorWriter {
            views: &mut views,
            accessors: &mut json_accessors,
            accr_offset: &mut accr_offset,
            settings,
        };
        write_animation(&mut json_animations, &mut aw, animation, &nodes);
    }

    for camera in &doc.cameras {
        write_camera(&mut json_cameras, camera);
    }

    if !doc.lights.is_empty() {
        comma(&mut json_extensions);
        json_extensions.push_str("\"KHR_lights_punctual\":{\"lights\":[");
        for light in &doc.lights {
            write_light(&mut json_extensions, light);
        }
        json_extensions.push_str("]}");
    }

    if !doc.variants.is_empty() {
        comma(&mut json_extensions);
        json_extensions.push_str("\"KHR_materials_variants\":{\"variants\":[");
        for variant in &doc.variants {
            comma(&mut json_extensions);
            json_extensions.push_str("{\"name\":\"");
            json_extensions.push_str(variant.name.as_deref().unwrap_or(""));
            json_extensions.push_str("\"}");
        }
        json_extensions.push_str("]}");
    }

    let mut json = String::new();
    json.push_str("\"asset\":{");
    json.push_str("\"version\":\"2.0\",\"generator\":\"gltfpack ");
    json.push_str(&version());
    json.push('"');
    write_extras(&mut json, &doc.asset.extras);
    json.push('}');

    let extensions = [
        ExtensionInfo {
            name: "KHR_mesh_quantization",
            used: settings.quantize,
            required: true,
        },
        ExtensionInfo {
            name: meshopt_ext,
            used: settings.compress,
            required: !settings.fallback,
        },
        ExtensionInfo {
            name: "KHR_texture_transform",
            used: (settings.quantize && !settings.tex_float && !json_textures.is_empty())
                || ext.texture_transform,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_pbrSpecularGlossiness",
            used: ext.pbr_specular_glossiness,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_clearcoat",
            used: ext.clearcoat,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_transmission",
            used: ext.transmission,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_ior",
            used: ext.ior,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_specular",
            used: ext.specular,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_sheen",
            used: ext.sheen,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_volume",
            used: ext.volume,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_emissive_strength",
            used: ext.emissive_strength,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_iridescence",
            used: ext.iridescence,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_anisotropy",
            used: ext.anisotropy,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_dispersion",
            used: ext.dispersion,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_diffuse_transmission",
            used: ext.diffuse_transmission,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_unlit",
            used: ext.unlit,
            required: false,
        },
        ExtensionInfo {
            name: "KHR_materials_variants",
            used: !doc.variants.is_empty(),
            required: false,
        },
        ExtensionInfo {
            name: "KHR_lights_punctual",
            used: !doc.lights.is_empty(),
            required: false,
        },
        ExtensionInfo {
            name: "KHR_texture_basisu",
            used: (!json_textures.is_empty() && settings.texture_ktx2) || ext.texture_basisu,
            required: true,
        },
        ExtensionInfo {
            name: "EXT_texture_webp",
            used: (!json_textures.is_empty() && settings.texture_webp) || ext.texture_webp,
            required: true,
        },
        ExtensionInfo {
            name: "EXT_mesh_gpu_instancing",
            used: ext.instancing,
            required: true,
        },
    ];

    write_extensions(&mut json, &extensions);

    // The caller splices the buffers[] array in at this offset.
    let bufferspec_pos = json.len();

    let mut bin = Vec::new();
    let mut fallback = Vec::new();
    let mut fallback_size = 0usize;
    let attribute_level = if settings.compresskhr {
        if settings.compressmore {
            3
        } else {
            2
        }
    } else {
        0
    };
    let mut json_views = String::new();
    finalize_buffer_views(
        &mut json_views,
        &mut views,
        &mut bin,
        if settings.fallback {
            Some(&mut fallback)
        } else {
            None
        },
        &mut fallback_size,
        meshopt_ext,
        attribute_level,
    );

    write_array(&mut json, "bufferViews", &json_views);
    write_array(&mut json, "accessors", &json_accessors);
    write_array(&mut json, "samplers", &json_samplers);
    write_array(&mut json, "images", &json_images);
    write_array(&mut json, "textures", &json_textures);
    write_array(&mut json, "materials", &json_materials);
    write_array(&mut json, "meshes", &json_meshes);
    write_array(&mut json, "skins", &json_skins);
    write_array(&mut json, "animations", &json_animations);
    write_array(&mut json, "nodes", &json_nodes);

    if !json_roots.is_empty() {
        json.push_str(",\"scenes\":[");
        for (i, scene) in doc.scenes.iter().enumerate() {
            write_scene(&mut json, scene, &json_roots[i], settings);
        }
        json.push(']');
    }

    write_array(&mut json, "cameras", &json_cameras);

    if let Some(scene) = doc.scene {
        json.push_str(",\"scene\":");
        number(&mut json, scene);
    }

    if !json_extensions.is_empty() {
        json.push_str(",\"extensions\":{");
        json.push_str(&json_extensions);
        json.push('}');
    }

    ProcessOutput {
        json,
        bin,
        fallback,
        fallback_size,
        bufferspec_pos,
    }
}

/// The default optimization settings, before any command-line overrides.
pub fn defaults() -> Settings {
    let mut s = Settings {
        quantize: true,
        pos_bits: 14,
        tex_bits: 12,
        nrm_bits: 8,
        col_bits: 8,
        trn_bits: 16,
        rot_bits: 12,
        scl_bits: 16,
        anim_freq: 30,
        mesh_dedup: true,
        simplify_ratio: 1.0,
        simplify_error: 1e-2,
        simplify_attributes: true,
        simplify_scaled: true,
        ..Default::default()
    };
    for k in 0..crate::data::TEXTURE_KIND_COUNT {
        s.texture_mode[k] = TextureMode::Raw;
        s.texture_scale[k] = 1.0;
        s.texture_quality[k] = 8;
    }
    s
}

/// The final path component (after the last `/` or `\`), keeping its extension.
fn base_name(path: &str) -> &str {
    let start = path.rfind(['/', '\\']).map_or(0, |p| p + 1);
    &path[start..]
}

/// Optimizes a glTF/GLB file and writes the result. The output extension selects
/// the container: `.glb` writes one binary file (plus a `.fallback.bin` sidecar
/// when meshopt compression and `fallback` are both on); `.gltf` writes the JSON
/// document alongside `.bin` (and `.fallback.bin`) sidecars.
pub fn gltfpack(input_path: &str, output_path: &str, settings: &Settings) -> Result<(), String> {
    use crate::fileio::{extension, read_file, write_file};

    let input = read_file(input_path).ok_or_else(|| format!("cannot read {input_path}"))?;
    let oext = extension(output_path);
    let is_obj = extension(input_path) == ".obj";

    if oext == ".glb" {
        let fb_path = format!("{}.fallback.bin", &output_path[..output_path.len() - 4]);
        let (glb, fallback) = run_glb(
            &input,
            settings,
            Some(base_name(&fb_path)),
            is_obj,
            Some(input_path),
        )
        .map_err(|e| format!("{e:?}"))?;
        if !write_file(output_path, &glb) {
            return Err(format!("cannot write {output_path}"));
        }
        if settings.fallback && !write_file(&fb_path, &fallback) {
            return Err(format!("cannot write {fb_path}"));
        }
    } else if oext == ".gltf" {
        let stem = &output_path[..output_path.len() - 5];
        let bin_path = format!("{stem}.bin");
        let fb_path = format!("{stem}.fallback.bin");
        let (json, bin, fallback) = run_gltf(
            &input,
            settings,
            base_name(&bin_path),
            Some(base_name(&fb_path)),
            is_obj,
            Some(input_path),
            Some(output_path),
        )
        .map_err(|e| format!("{e:?}"))?;
        if !write_file(output_path, json.as_bytes()) || !write_file(&bin_path, &bin) {
            return Err(format!("cannot write {output_path}"));
        }
        if settings.fallback && !write_file(&fb_path, &fallback) {
            return Err(format!("cannot write {fb_path}"));
        }
    } else {
        return Err(format!(
            "unsupported output extension '{oext}' (expected .gltf or .glb)"
        ));
    }

    Ok(())
}

/// Builds the `buffers` array: the primary binary buffer plus, when meshopt
/// compression is on, the uncompressed fallback buffer carrying the
/// `<ext>.fallback` marker.
pub fn get_buffer_spec(
    bin_path: Option<&str>,
    bin_size: usize,
    fallback_path: Option<&str>,
    fallback_size: usize,
    fallback_ref: bool,
    meshopt_ext: &str,
) -> String {
    let mut json = String::new();
    json.push_str("\"buffers\":[{");
    if let Some(p) = bin_path {
        json.push_str("\"uri\":\"");
        json.push_str(p);
        json.push('"');
    }
    comma(&mut json);
    json.push_str("\"byteLength\":");
    number(&mut json, bin_size);
    json.push('}');

    if fallback_ref {
        comma(&mut json);
        json.push('{');
        if let Some(p) = fallback_path {
            json.push_str("\"uri\":\"");
            json.push_str(p);
            json.push('"');
        }
        comma(&mut json);
        json.push_str("\"byteLength\":");
        number(&mut json, fallback_size);
        json.push_str(",\"extensions\":{\"");
        json.push_str(meshopt_ext);
        json.push_str("\":{\"fallback\":true}}}");
    }

    json.push(']');
    json
}

/// Packs a JSON document and binary buffer into a binary glTF (GLB) container:
/// the 12-byte header followed by the 4-byte-aligned JSON and BIN chunks.
pub fn write_glb(json: &mut String, bin: &mut Vec<u8>) -> Vec<u8> {
    while !json.len().is_multiple_of(4) {
        json.push(' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let size = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(size as u32).to_le_bytes());

    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(json.as_bytes());

    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(bin);
    out
}

/// Parses an input file into the document/mesh/animation model, dispatching on
/// whether it is an OBJ (geometry + .mtl materials) or a glTF/GLB document.
/// `input_path` locates the input on disk so OBJ material libraries resolve;
/// in-memory callers may pass `None`.
fn parse_input(
    input: &[u8],
    is_obj: bool,
    input_path: Option<&str>,
) -> Result<(Document, Vec<Mesh>, Vec<Animation>), crate::cgltf::Error> {
    if is_obj {
        let (doc, meshes) = crate::parseobj::parse_obj(input, input_path);
        Ok((doc, meshes, Vec::new()))
    } else {
        let mut doc = crate::cgltf::parse(input)?;
        crate::cgltf::load_buffers(&mut doc, None)?;
        let (mut meshes, remap) = crate::parsegltf::parse_meshes(&doc);
        crate::parsegltf::parse_mesh_nodes(&doc, &mut meshes, &remap);
        let animations = crate::parsegltf::parse_animations(&doc);
        Ok((doc, meshes, animations))
    }
}

/// Runs the pipeline on an in-memory glTF/GLB or OBJ and assembles a binary
/// glTF (GLB): the in-memory counterpart of `gltfpack()` writing `.glb`.
/// Images are embedded, the buffer spec is spliced in, and the result is
/// packed into a GLB container. `fallback_uri` names the sidecar fallback
/// buffer (only referenced when meshopt compression is on and
/// `settings.fallback` is set); `input_path` locates the input on disk so
/// .mtl libraries and external images resolve against its directory.
pub fn run_glb(
    input: &[u8],
    settings: &Settings,
    fallback_uri: Option<&str>,
    is_obj: bool,
    input_path: Option<&str>,
) -> Result<(Vec<u8>, Vec<u8>), crate::cgltf::Error> {
    let mut settings = settings.clone();
    settings.texture_embed = true; // GLB always embeds images
    let meshopt_ext = if settings.compresskhr {
        "KHR_meshopt_compression"
    } else {
        "EXT_meshopt_compression"
    };

    let (mut doc, mut meshes, mut animations) = parse_input(input, is_obj, input_path)?;
    let out = process(
        &mut doc,
        &mut meshes,
        &mut animations,
        &settings,
        input_path,
        None,
        meshopt_ext,
    );

    let mut json = String::with_capacity(out.json.len() + 2);
    json.push('{');
    json.push_str(&out.json);
    json.push('}');

    let fb = if settings.fallback {
        fallback_uri
    } else {
        None
    };
    let bufferspec = get_buffer_spec(
        None,
        out.bin.len(),
        fb,
        out.fallback_size,
        settings.compress,
        meshopt_ext,
    );
    json.insert_str(out.bufferspec_pos + 1, &format!(",{bufferspec}"));

    let mut bin = out.bin;
    Ok((write_glb(&mut json, &mut bin), out.fallback))
}

/// Runs the pipeline on an in-memory glTF/GLB or OBJ and assembles a text
/// glTF: the JSON document plus the raw binary and fallback buffers (written
/// by the caller to the sidecar files named by `bin_uri`/`fallback_uri`): the
/// in-memory counterpart of `gltfpack()` writing `.gltf`. `input_path` locates
/// the input on disk so .mtl libraries and external images resolve against its
/// directory; non-embedded images are saved beside `output_path`.
pub fn run_gltf(
    input: &[u8],
    settings: &Settings,
    bin_uri: &str,
    fallback_uri: Option<&str>,
    is_obj: bool,
    input_path: Option<&str>,
    output_path: Option<&str>,
) -> Result<(String, Vec<u8>, Vec<u8>), crate::cgltf::Error> {
    let meshopt_ext = if settings.compresskhr {
        "KHR_meshopt_compression"
    } else {
        "EXT_meshopt_compression"
    };

    let (mut doc, mut meshes, mut animations) = parse_input(input, is_obj, input_path)?;
    let out = process(
        &mut doc,
        &mut meshes,
        &mut animations,
        settings,
        input_path,
        output_path,
        meshopt_ext,
    );

    let mut json = String::with_capacity(out.json.len() + 2);
    json.push('{');
    json.push_str(&out.json);
    json.push('}');

    let fb = if settings.fallback {
        fallback_uri
    } else {
        None
    };
    let bufferspec = get_buffer_spec(
        Some(bin_uri),
        out.bin.len(),
        fb,
        out.fallback_size,
        settings.compress,
        meshopt_ext,
    );
    json.insert_str(out.bufferspec_pos + 1, &format!(",{bufferspec}"));

    Ok((json, out.bin, out.fallback))
}

/// Tracks which optional glTF extensions the document uses.
#[derive(Default)]
struct ExtFlags {
    pbr_specular_glossiness: bool,
    clearcoat: bool,
    transmission: bool,
    ior: bool,
    specular: bool,
    sheen: bool,
    volume: bool,
    emissive_strength: bool,
    iridescence: bool,
    anisotropy: bool,
    dispersion: bool,
    diffuse_transmission: bool,
    unlit: bool,
    instancing: bool,
    texture_transform: bool,
    texture_basisu: bool,
    texture_webp: bool,
}

impl ExtFlags {
    /// Records the extension blocks one kept material uses into the flags.
    fn note_material(&mut self, material: &crate::cgltf::Material, uses_texture_transform: bool) {
        self.pbr_specular_glossiness |= material.has_pbr_specular_glossiness;
        self.clearcoat |= material.has_clearcoat;
        self.transmission |= material.has_transmission;
        self.ior |= material.has_ior;
        self.specular |= material.has_specular;
        self.sheen |= material.has_sheen;
        self.volume |= material.has_volume;
        self.emissive_strength |= material.has_emissive_strength;
        self.iridescence |= material.has_iridescence;
        self.diffuse_transmission |= material.has_diffuse_transmission;
        self.anisotropy |= material.has_anisotropy;
        self.dispersion |= material.has_dispersion;
        self.unlit |= material.unlit;
        self.texture_transform |= uses_texture_transform;
    }
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use crate::data::{BufferViewKind, Filter};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn gp_finalize_buffer_views(
            num_views: i32,
            kinds: *const i32,
            filters: *const i32,
            compressions: *const i32,
            strides: *const i32,
            data_sizes: *const i32,
            data: *const u8,
            attribute_level: i32,
            meshopt_ext: *const u8,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_bin: *mut u8,
            out_bin_len: *mut i32,
            out_fallback: *mut u8,
            out_fallback_len: *mut i32,
            out_fallback_size: *mut i32,
            out_view_bytes: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_process(
            gltf_json: *const u8,
            len: i32,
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
        fn gp_gltfpack_glb(
            gltf_json: *const u8,
            len: i32,
            fi: *const i32,
            ff: *const f32,
            fallback_uri: *const u8,
            out: *mut u8,
            out_len: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn gp_gltfpack_gltf(
            gltf_json: *const u8,
            len: i32,
            fi: *const i32,
            ff: *const f32,
            bin_uri: *const u8,
            fallback_uri: *const u8,
            out_json: *mut u8,
            out_json_len: *mut i32,
            out_bin: *mut u8,
            out_bin_len: *mut i32,
            out_fb: *mut u8,
            out_fb_len: *mut i32,
        ) -> i32;
    }

    /// Random valid settings as the shared 36-int/2-float layout.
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

    /// Checks that the `gltfpack` file entry writing a `.gltf` derives the bin and
    /// fallback buffer uris from their base names (not the full output paths) and
    /// writes both sidecars, matching `run_gltf` given those base names.
    #[test]
    fn gltfpack_gltf_entry_uses_basenames() {
        let mut rng = ChaCha8Rng::seed_from_u64(2004);
        let gltf = build_gltf(&mut rng);
        // Process-unique dir so concurrent test binaries cannot race on files.
        let dir = std::env::temp_dir().join(format!("gp_sub_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let inp = dir.join("gp_sub_in.gltf");
        let outp = dir.join("gp_sub_out.gltf");
        std::fs::write(&inp, &gltf).unwrap();

        let mut settings = defaults();
        settings.compress = true;
        settings.fallback = true; // exercise the fallback sidecar

        super::gltfpack(inp.to_str().unwrap(), outp.to_str().unwrap(), &settings)
            .expect("gltfpack");

        // The written JSON must equal run_gltf with the sidecar basenames (not the
        // full temp-dir paths), confirming the uris are derived from the file names.
        let json = std::fs::read_to_string(&outp).unwrap();
        let (expected, _bin, _fb) = run_gltf(
            gltf.as_bytes(),
            &settings,
            "gp_sub_out.bin",
            Some("gp_sub_out.fallback.bin"),
            false,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            json, expected,
            "entry json must match run_gltf with basenames"
        );
        assert!(dir.join("gp_sub_out.bin").exists(), "bin sidecar written");
        assert!(
            dir.join("gp_sub_out.fallback.bin").exists(),
            "fallback sidecar written"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Checks that the `gltfpack` file entry writing a `.glb` produces exactly the
    /// bytes of the in-memory `run_glb`, starting with the `glTF` magic.
    #[test]
    fn gltfpack_file_entry_roundtrips() {
        let mut rng = ChaCha8Rng::seed_from_u64(2003);
        let gltf = build_gltf(&mut rng);
        // Process-unique dir so concurrent test binaries cannot race on files.
        let dir = std::env::temp_dir().join(format!("gltfpack_rs_entry_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let inp = dir.join("gltfpack_rs_in.gltf");
        let outp = dir.join("gltfpack_rs_out.glb");
        std::fs::write(&inp, &gltf).unwrap();

        let settings = defaults();
        super::gltfpack(inp.to_str().unwrap(), outp.to_str().unwrap(), &settings)
            .expect("gltfpack");

        let file_bytes = std::fs::read(&outp).unwrap();
        let (expected, _) = run_glb(
            gltf.as_bytes(),
            &settings,
            Some("gltfpack_rs_out.fallback.bin"),
            false,
            None,
        )
        .unwrap();
        assert_eq!(file_bytes, expected, "file entry output must equal run_glb");
        assert_eq!(&file_bytes[0..4], b"glTF", "valid GLB magic");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Checks `run_gltf`'s json, binary buffer, and fallback buffer against the
    /// oracle over random documents and settings.
    #[test]
    fn run_gltf_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(2002);
        let bin_uri = b"out.bin\0";
        let fb_uri = b"out.fallback.bin\0";

        for _ in 0..2000 {
            let gltf = build_gltf(&mut rng);
            let bytes = gltf.as_bytes();
            let (fi, ff) = random_settings(&mut rng);
            let settings = build_settings(&fi, &ff);

            let (rjson, rbin, rfb) = run_gltf(
                bytes,
                &settings,
                "out.bin",
                Some("out.fallback.bin"),
                false,
                None,
                None,
            )
            .expect("run_gltf");

            let mut o_json = vec![0u8; 1 << 18];
            let mut o_json_len = 0i32;
            let mut o_bin = vec![0u8; 1 << 18];
            let mut o_bin_len = 0i32;
            let mut o_fb = vec![0u8; 1 << 18];
            let mut o_fb_len = 0i32;
            let rc = unsafe {
                gp_gltfpack_gltf(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    fi.as_ptr(),
                    ff.as_ptr(),
                    bin_uri.as_ptr(),
                    fb_uri.as_ptr(),
                    o_json.as_mut_ptr(),
                    &mut o_json_len,
                    o_bin.as_mut_ptr(),
                    &mut o_bin_len,
                    o_fb.as_mut_ptr(),
                    &mut o_fb_len,
                )
            };
            assert_eq!(rc, 0, "oracle gltf failed\n{gltf}");
            assert_eq!(
                rjson,
                std::str::from_utf8(&o_json[..o_json_len as usize]).unwrap(),
                "gltf json\n{gltf}"
            );
            assert_eq!(rbin, &o_bin[..o_bin_len as usize], "gltf bin\n{gltf}");
            assert_eq!(rfb, &o_fb[..o_fb_len as usize], "gltf fallback\n{gltf}");
        }
    }

    /// Checks `run_glb`'s packed GLB bytes against the oracle over random documents
    /// and settings.
    #[test]
    fn run_glb_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(2001);
        let fb_uri = b"out.fallback.bin\0";

        for _ in 0..2000 {
            let gltf = build_gltf(&mut rng);
            let bytes = gltf.as_bytes();
            let (fi, ff) = random_settings(&mut rng);
            let settings = build_settings(&fi, &ff);

            let (rust, _fb) =
                run_glb(bytes, &settings, Some("out.fallback.bin"), false, None).expect("run_glb");

            let mut out = vec![0u8; 1 << 19];
            let mut out_len = 0i32;
            let rc = unsafe {
                gp_gltfpack_glb(
                    bytes.as_ptr(),
                    bytes.len() as i32,
                    fi.as_ptr(),
                    ff.as_ptr(),
                    fb_uri.as_ptr(),
                    out.as_mut_ptr(),
                    &mut out_len,
                )
            };
            assert_eq!(rc, 0, "oracle glb failed\n{gltf}");
            assert_eq!(rust, &out[..out_len as usize], "glb bytes\n{gltf}");
        }
    }

    /// Standard base64 encoding for the buffer's `data:` uri.
    fn base64(data: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
            out.push(A[(n >> 18 & 63) as usize] as char);
            out.push(A[(n >> 12 & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                A[(n >> 6 & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                A[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    /// Builds a complete single-mesh glTF (position/normal/texcoord + indices,
    /// one material, one node, one scene) from random geometry.
    fn build_gltf(rng: &mut ChaCha8Rng) -> String {
        let n: usize = rng.gen_range(3..12);
        let tris: usize = rng.gen_range(1..6);
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        for _ in 0..n {
            let p = [
                rng.gen_range(-5.0f32..5.0),
                rng.gen_range(-5.0f32..5.0),
                rng.gen_range(-5.0f32..5.0),
            ];
            for k in 0..3 {
                pmin[k] = pmin[k].min(p[k]);
                pmax[k] = pmax[k].max(p[k]);
                pos.extend_from_slice(&p[k].to_le_bytes());
            }
            for _ in 0..3 {
                nrm.extend_from_slice(&rng.gen_range(-1.0f32..1.0).to_le_bytes());
            }
            for _ in 0..2 {
                uv.extend_from_slice(&rng.gen_range(0.0f32..1.0).to_le_bytes());
            }
        }
        let mut idx = Vec::new();
        for _ in 0..tris * 3 {
            idx.extend_from_slice(&(rng.gen_range(0..n as u16)).to_le_bytes());
        }

        let mut buffer = Vec::new();
        let (po, no, uo, io) = (
            0,
            pos.len(),
            pos.len() + nrm.len(),
            pos.len() + nrm.len() + uv.len(),
        );
        buffer.extend_from_slice(&pos);
        buffer.extend_from_slice(&nrm);
        buffer.extend_from_slice(&uv);
        buffer.extend_from_slice(&idx);

        let alpha = ["OPAQUE", "MASK", "BLEND"][rng.gen_range(0..3)];
        let bc = [
            rng.gen_range(0.0f32..1.0),
            rng.gen_range(0.0..1.0),
            rng.gen_range(0.0..1.0),
            [1.0f32, 0.5][rng.gen_range(0..2)],
        ];

        // Several nodes can reference the mesh, exercising instancing/merge.
        let num_nodes = rng.gen_range(1..4);
        let node_json: Vec<String> = (0..num_nodes)
            .map(|_| {
                format!(
                    "{{\"mesh\":0,\"translation\":[{},{},{}]}}",
                    rng.gen_range(-2.0f32..2.0),
                    rng.gen_range(-2.0f32..2.0),
                    rng.gen_range(-2.0f32..2.0)
                )
            })
            .collect();
        let scene_nodes: Vec<String> = (0..num_nodes).map(|i| i.to_string()).collect();

        format!(
            r#"{{"asset":{{"version":"2.0"}},
            "buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],
            "bufferViews":[
                {{"buffer":0,"byteOffset":{},"byteLength":{}}},
                {{"buffer":0,"byteOffset":{},"byteLength":{}}},
                {{"buffer":0,"byteOffset":{},"byteLength":{}}},
                {{"buffer":0,"byteOffset":{},"byteLength":{}}}],
            "accessors":[
                {{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},
                {{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},
                {{"bufferView":2,"componentType":5126,"count":{},"type":"VEC2"}},
                {{"bufferView":3,"componentType":5123,"count":{},"type":"SCALAR"}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}]}},"alphaMode":"{}"}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],
            "nodes":[{}],
            "scenes":[{{"nodes":[{}]}}],"scene":0}}"#,
            buffer.len(),
            base64(&buffer),
            po,
            pos.len(),
            no,
            nrm.len(),
            uo,
            uv.len(),
            io,
            idx.len(),
            n,
            pmin[0],
            pmin[1],
            pmin[2],
            pmax[0],
            pmax[1],
            pmax[2],
            n,
            n,
            tris * 3,
            bc[0],
            bc[1],
            bc[2],
            bc[3],
            alpha,
            node_json.join(","),
            scene_nodes.join(","),
        )
    }

    /// The 36-int / 2-float settings layout shared with the oracle wrapper.
    fn build_settings(fi: &[i32; 36], ff: &[f32; 2]) -> Settings {
        Settings {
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
        }
    }

    /// Checks every field of `process`'s output (json, bin, fallback buffer,
    /// fallback size, and buffer-spec offset) against the oracle over random
    /// documents and settings.
    #[test]
    fn process_matches_oracle() {
        use crate::cgltf::{load_buffers, parse};
        use crate::parsegltf::{parse_animations, parse_mesh_nodes, parse_meshes};
        let mut rng = ChaCha8Rng::seed_from_u64(2000);

        for _ in 0..2000 {
            let gltf = build_gltf(&mut rng);
            let bytes = gltf.as_bytes();

            let (fi, ff) = random_settings(&mut rng);
            let settings = build_settings(&fi, &ff);

            // Rust pipeline.
            let mut doc = parse(bytes).expect("parse");
            load_buffers(&mut doc, None).expect("load_buffers");
            let (mut meshes, remap) = parse_meshes(&doc);
            parse_mesh_nodes(&doc, &mut meshes, &remap);
            let mut animations = parse_animations(&doc);
            let out = process(
                &mut doc,
                &mut meshes,
                &mut animations,
                &settings,
                None,
                None,
                "EXT_meshopt_compression",
            );

            // Oracle pipeline.
            let mut o_json = vec![0u8; 1 << 18];
            let mut o_json_len = 0i32;
            let mut o_bin = vec![0u8; 1 << 18];
            let mut o_bin_len = 0i32;
            let mut o_fb = vec![0u8; 1 << 18];
            let mut o_fb_len = 0i32;
            let mut o_fb_size = 0i32;
            let mut o_bufferspec = 0i32;
            let rc = unsafe {
                gp_process(
                    bytes.as_ptr(),
                    bytes.len() as i32,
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
            assert_eq!(rc, 0, "oracle process failed\n{gltf}");

            assert_eq!(
                out.json,
                std::str::from_utf8(&o_json[..o_json_len as usize]).unwrap(),
                "json\n{gltf}"
            );
            assert_eq!(out.bin, &o_bin[..o_bin_len as usize], "bin\n{gltf}");
            assert_eq!(out.fallback, &o_fb[..o_fb_len as usize], "fallback\n{gltf}");
            assert_eq!(out.fallback_size as i32, o_fb_size, "fallback_size\n{gltf}");
            assert_eq!(
                out.bufferspec_pos as i32, o_bufferspec,
                "bufferspec_pos\n{gltf}"
            );
        }
    }

    /// The Compression value in the C enum encoding the oracle uses (None = -1).
    fn comp_c(c: Compression) -> i32 {
        match c {
            Compression::None => -1,
            Compression::Attribute => 0,
            Compression::Index => 1,
            Compression::IndexSequence => 2,
        }
    }

    /// Checks `finalize_buffer_views`'s json, packed bin, fallback buffer, fallback
    /// size, and per-view byte counts against the oracle over random views spanning
    /// every compression mode.
    #[test]
    fn finalize_buffer_views_matches_oracle() {
        let mut rng = ChaCha8Rng::seed_from_u64(1100);
        let kinds = [
            BufferViewKind::Vertex,
            BufferViewKind::Index,
            BufferViewKind::Skin,
            BufferViewKind::Time,
            BufferViewKind::Keyframe,
            BufferViewKind::Instance,
            BufferViewKind::Image,
        ];

        for _ in 0..4000 {
            let num_views = rng.gen_range(1..6);
            let attribute_level = rng.gen_range(0..10);
            let mut views: Vec<BufferView> = Vec::new();
            let mut data = Vec::new();

            for _ in 0..num_views {
                let compression = match rng.gen_range(0..4) {
                    0 => Compression::None,
                    1 => Compression::Attribute,
                    2 => Compression::Index,
                    _ => Compression::IndexSequence,
                };
                let (stride, count): (usize, usize) = match compression {
                    Compression::None => (rng.gen_range(1..16), rng.gen_range(0..20)),
                    Compression::Attribute => (4 * rng.gen_range(1..8), rng.gen_range(1..20)),
                    Compression::Index => {
                        ([2usize, 4][rng.gen_range(0..2)], 3 * rng.gen_range(1..7))
                    }
                    Compression::IndexSequence => {
                        ([2usize, 4][rng.gen_range(0..2)], rng.gen_range(1..20))
                    }
                };
                let bytes: Vec<u8> =
                    if matches!(compression, Compression::Index | Compression::IndexSequence) {
                        // Index data: in-range vertex indices encoded at `stride`.
                        (0..count)
                            .flat_map(|_| {
                                let v: u32 = rng.gen_range(0..count.max(1) as u32);
                                if stride == 2 {
                                    v.to_le_bytes()[..2].to_vec()
                                } else {
                                    v.to_le_bytes().to_vec()
                                }
                            })
                            .collect()
                    } else {
                        (0..count * stride).map(|_| rng.gen()).collect()
                    };
                data.extend_from_slice(&bytes);
                views.push(BufferView {
                    kind: kinds[rng.gen_range(0..7)],
                    filter: Filter::None,
                    compression,
                    stride,
                    variant: 0,
                    data: bytes,
                    bytes: 0,
                });
            }

            let ext = b"EXT_meshopt_compression\0";
            let mut json = String::new();
            let mut bin = Vec::new();
            let mut fallback = Vec::new();
            let mut fallback_size = 0usize;
            finalize_buffer_views(
                &mut json,
                &mut views,
                &mut bin,
                Some(&mut fallback),
                &mut fallback_size,
                "EXT_meshopt_compression",
                attribute_level,
            );

            let kinds_i: Vec<i32> = views.iter().map(|v| v.kind as i32).collect();
            let filters_i: Vec<i32> = views.iter().map(|v| v.filter as i32).collect();
            let comps_i: Vec<i32> = views.iter().map(|v| comp_c(v.compression)).collect();
            let strides_i: Vec<i32> = views.iter().map(|v| v.stride as i32).collect();
            // data sizes from the regenerated views (data field still holds the original)
            let data_sizes: Vec<i32> = views.iter().map(|v| v.data.len() as i32).collect();

            let mut out_json = vec![0u8; 8192];
            let mut out_json_len = 0i32;
            let mut out_bin = vec![0u8; 1 << 18];
            let mut out_bin_len = 0i32;
            let mut out_fb = vec![0u8; 1 << 18];
            let mut out_fb_len = 0i32;
            let mut out_fb_size = 0i32;
            let mut out_view_bytes = vec![0i32; num_views];
            unsafe {
                gp_finalize_buffer_views(
                    num_views as i32,
                    kinds_i.as_ptr(),
                    filters_i.as_ptr(),
                    comps_i.as_ptr(),
                    strides_i.as_ptr(),
                    data_sizes.as_ptr(),
                    data.as_ptr(),
                    attribute_level,
                    ext.as_ptr(),
                    out_json.as_mut_ptr(),
                    &mut out_json_len,
                    out_bin.as_mut_ptr(),
                    &mut out_bin_len,
                    out_fb.as_mut_ptr(),
                    &mut out_fb_len,
                    &mut out_fb_size,
                    out_view_bytes.as_mut_ptr(),
                );
            }

            assert_eq!(
                json,
                std::str::from_utf8(&out_json[..out_json_len as usize]).unwrap(),
                "json"
            );
            assert_eq!(bin, &out_bin[..out_bin_len as usize], "bin");
            assert_eq!(fallback, &out_fb[..out_fb_len as usize], "fallback");
            assert_eq!(fallback_size as i32, out_fb_size, "fallback size");
            for (v, view) in views.iter().enumerate() {
                assert_eq!(view.bytes as i32, out_view_bytes[v], "view {v} bytes");
            }
        }
    }
}

/// Appends every buffer view's bytes to `bin` (meshopt-compressing the views
/// that request it, with the uncompressed bytes mirrored into `fallback`),
/// emits each view's JSON, and 4-byte-aligns the buffers.
pub fn finalize_buffer_views(
    json: &mut String,
    views: &mut [BufferView],
    bin: &mut Vec<u8>,
    mut fallback: Option<&mut Vec<u8>>,
    fallback_size: &mut usize,
    meshopt_ext: &str,
    attribute_level: i32,
) {
    for view in views.iter_mut() {
        let bin_offset = bin.len();
        let fallback_offset = *fallback_size;
        let count = view.data.len() / view.stride;

        if view.compression == Compression::None {
            bin.extend_from_slice(&view.data);
        } else {
            match view.compression {
                Compression::Attribute => {
                    compress_vertex_stream(bin, &view.data, count, view.stride, attribute_level)
                }
                Compression::Index => compress_index_stream(bin, &view.data, count, view.stride),
                Compression::IndexSequence => {
                    compress_index_sequence(bin, &view.data, count, view.stride)
                }
                Compression::None => unreachable!(),
            }
            if let Some(fb) = fallback.as_deref_mut() {
                fb.extend_from_slice(&view.data);
            }
            *fallback_size += view.data.len();
        }

        let raw_offset = if view.compression != Compression::None {
            fallback_offset
        } else {
            bin_offset
        };

        comma(json);
        let bvw = BufferViewWrite {
            kind: view.kind,
            filter: view.filter,
            count,
            stride: view.stride,
            bin_offset: raw_offset,
            bin_size: view.data.len(),
            compression: view.compression,
            compressed_offset: bin_offset,
            compressed_size: bin.len() - bin_offset,
            meshopt_ext,
        };
        write_buffer_view(json, &bvw);

        view.bytes = bin.len() - bin_offset;

        // Align each buffer view to 4 bytes.
        bin.resize((bin.len() + 3) & !3, 0);
        if let Some(fb) = fallback.as_deref_mut() {
            fb.resize((fb.len() + 3) & !3, 0);
        }
        *fallback_size = (*fallback_size + 3) & !3;
    }
}
