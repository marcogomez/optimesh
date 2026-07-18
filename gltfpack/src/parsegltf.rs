//! Lifts a parsed [`Document`] into the [`Mesh`]/[`Animation`] working
//! model: one mesh per primitive, attributes read into float streams, indices
//! normalized to triangle/line lists, and node and instance associations
//! resolved.

use crate::cgltf::{
    accessor_read_float, accessor_unpack_floats, accessor_unpack_indices, node_transform_world_of,
    num_components, Accessor, AnimationPathType, AttributeType, Document, Node, PrimitiveType,
    Type,
};
use crate::data::{Animation, Attr, Instance, Mesh, Stream, Track};

/// Maximum number of attribute streams kept per primitive.
const MAX_STREAMS: usize = 16;

/// Reads a scalar accessor into a float vector.
fn read_scalar(doc: &Document, accessor: &Accessor) -> Vec<f32> {
    let mut data = vec![0.0f32; accessor.count];
    accessor_unpack_floats(
        accessor,
        &doc.buffer_views,
        &doc.buffers,
        Some(&mut data),
        accessor.count,
    );
    data
}

/// Reads an accessor into per-vertex attribute values.
fn read_attrs(doc: &Document, accessor: &Accessor) -> Vec<Attr> {
    let components = num_components(accessor.ty);
    let mut temp = vec![0.0f32; accessor.count * components];
    let len = temp.len();
    accessor_unpack_floats(
        accessor,
        &doc.buffer_views,
        &doc.buffers,
        Some(&mut temp),
        len,
    );

    let mut data = vec![Attr::default(); accessor.count];
    for (i, attr) in data.iter_mut().enumerate() {
        for k in 0..components.min(4) {
            attr.f[k] = temp[i * components + k];
        }
    }
    data
}

/// Reads a sparse selection of accessor elements (deindexing on the fly).
fn read_attrs_sparse(doc: &Document, accessor: &Accessor, sparse: &[u32]) -> Vec<Attr> {
    let mut data = vec![Attr::default(); sparse.len()];
    for (out, &index) in data.iter_mut().zip(sparse) {
        accessor_read_float(
            accessor,
            &doc.buffer_views,
            &doc.buffers,
            index as usize,
            &mut out.f,
        );
    }
    data
}

/// Converts strip/loop/fan topologies to plain lists and trims list lengths to
/// whole primitives.
fn fixup_indices(indices: &mut Vec<u32>, ty: &mut PrimitiveType) {
    match *ty {
        PrimitiveType::LineLoop => {
            let n = indices.len();
            let mut result = Vec::with_capacity(n * 2 + 2);
            for i in 1..=n {
                result.push(indices[i - 1]);
                result.push(indices[i % n]);
            }
            *indices = result;
            *ty = PrimitiveType::Lines;
        }
        PrimitiveType::LineStrip => {
            let mut result = Vec::with_capacity(indices.len() * 2);
            for i in 1..indices.len() {
                result.push(indices[i - 1]);
                result.push(indices[i]);
            }
            *indices = result;
            *ty = PrimitiveType::Lines;
        }
        PrimitiveType::TriangleStrip => {
            let mut result = Vec::with_capacity(indices.len() * 3);
            for i in 2..indices.len() {
                let flip = i & 1;
                result.push(indices[i - 2 + flip]);
                result.push(indices[i - 1 - flip]);
                result.push(indices[i]);
            }
            *indices = result;
            *ty = PrimitiveType::Triangles;
        }
        PrimitiveType::TriangleFan => {
            let mut result = Vec::with_capacity(indices.len() * 3);
            for i in 2..indices.len() {
                result.push(indices[0]);
                result.push(indices[i - 1]);
                result.push(indices[i]);
            }
            *indices = result;
            *ty = PrimitiveType::Triangles;
        }
        PrimitiveType::Lines => {
            indices.truncate(indices.len() / 2 * 2);
        }
        PrimitiveType::Triangles => {
            indices.truncate(indices.len() / 3 * 3);
        }
        _ => {}
    }
}

/// Whether `name` is a recognized per-vertex id attribute kept on output.
fn is_id_attribute(name: &str) -> bool {
    name == "_ID" || name == "_BATCHID" || name.starts_with("_FEATURE_ID_")
}

/// Maps a document mesh index to the half-open range of output meshes it
/// produced.
pub type MeshRange = (usize, usize);

/// Lifts every primitive of every mesh into the working model, returning the
/// meshes and a per-document-mesh output range map.
pub fn parse_meshes(doc: &Document) -> (Vec<Mesh>, Vec<MeshRange>) {
    let total: usize = doc.meshes.iter().map(|m| m.primitives.len()).sum();
    let mut meshes = Vec::with_capacity(total);
    let mut mesh_remap = vec![(0usize, 0usize); doc.meshes.len()];

    for (mi, mesh) in doc.meshes.iter().enumerate() {
        let remap_offset = meshes.len();

        for primitive in &mesh.primitives {
            // indexed points are unsupported and dropped
            if primitive.ty == PrimitiveType::Points && primitive.indices.is_some() {
                continue;
            }

            let mut result = Mesh {
                scene: -1,
                material: primitive.material,
                extras: primitive.extras.clone(),
                ty: primitive.ty,
                ..Default::default()
            };

            let vertex_count = primitive
                .attributes
                .first()
                .map_or(0, |a| doc.accessors[a.data].count);

            if let Some(indices) = primitive.indices {
                let accessor = &doc.accessors[indices];
                if accessor.count != 0 {
                    let mut bytes = vec![0u8; accessor.count * 4];
                    accessor_unpack_indices(
                        accessor,
                        &doc.buffer_views,
                        &doc.buffers,
                        Some(&mut bytes),
                        4,
                        accessor.count,
                    );
                    result.indices = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                }
            } else if primitive.ty != PrimitiveType::Points {
                result.indices = (0..vertex_count as u32).collect();
            }

            fixup_indices(&mut result.indices, &mut result.ty);

            // if the index buffer is very sparse, deindex on the fly to avoid
            // reading huge attribute accessors
            let mut sparse: Vec<u32> = Vec::new();
            if !result.indices.is_empty() && result.indices.len() < vertex_count / 2 {
                sparse = result.indices.clone();
                result.indices = (0..result.indices.len() as u32).collect();
            }

            for attr in &primitive.attributes {
                let name = attr.name.as_deref().unwrap_or("");
                if attr.ty == AttributeType::Invalid
                    || (attr.ty == AttributeType::Custom && !is_id_attribute(name))
                {
                    continue;
                }
                if result.streams.len() == MAX_STREAMS {
                    continue;
                }

                let accessor = &doc.accessors[attr.data];
                let mut stream = Stream {
                    ty: attr.ty,
                    index: attr.index,
                    custom_name: if attr.ty == AttributeType::Custom {
                        attr.name.clone()
                    } else {
                        None
                    },
                    data: if sparse.is_empty() {
                        read_attrs(doc, accessor)
                    } else {
                        read_attrs_sparse(doc, accessor, &sparse)
                    },
                    ..Default::default()
                };

                // promote vec3 colors to opaque vec4
                if attr.ty == AttributeType::Color && accessor.ty == Type::Vec3 {
                    for v in &mut stream.data {
                        v.f[3] = 1.0;
                    }
                }

                result.streams.push(stream);
            }

            for (ti, target) in primitive.targets.iter().enumerate() {
                for attr in &target.attributes {
                    if attr.ty == AttributeType::Invalid || attr.ty == AttributeType::Custom {
                        continue;
                    }
                    let accessor = &doc.accessors[attr.data];
                    result.streams.push(Stream {
                        ty: attr.ty,
                        index: attr.index,
                        target: (ti + 1) as i32,
                        data: if sparse.is_empty() {
                            read_attrs(doc, accessor)
                        } else {
                            read_attrs_sparse(doc, accessor, &sparse)
                        },
                        ..Default::default()
                    });
                }
            }

            result.targets = primitive.targets.len();
            result.target_weights = mesh.weights.clone();
            result.target_names = mesh.target_names.clone();
            result.variants = primitive.mappings.clone();

            meshes.push(result);
        }

        mesh_remap[mi] = (remap_offset, meshes.len());
    }

    (meshes, mesh_remap)
}

/// Builds the instance list for a GPU-instanced node (at index `node_index`).
fn parse_mesh_instances(doc: &Document, instances: &mut Vec<Instance>, node_index: usize) {
    let gi = &doc.nodes[node_index].mesh_gpu_instancing;
    let mut translation = None;
    let mut rotation = None;
    let mut scale = None;
    let mut color = None;

    for attr in &gi.attributes {
        let name = attr.name.as_deref().unwrap_or("");
        let accessor = &doc.accessors[attr.data];
        match name {
            "TRANSLATION" if accessor.ty == Type::Vec3 => translation = Some(attr.data),
            "ROTATION" if accessor.ty == Type::Vec4 => rotation = Some(attr.data),
            "SCALE" if accessor.ty == Type::Vec3 => scale = Some(attr.data),
            "_COLOR_0" if accessor.ty == Type::Vec3 || accessor.ty == Type::Vec4 => {
                color = Some(attr.data)
            }
            _ => {}
        }
    }

    let count = doc.accessors[gi.attributes[0].data].count;
    instances.reserve(count);

    // a synthetic node parented to the instanced node carries each transform
    let mut instance = Node {
        parent: Some(node_index),
        has_translation: translation.is_some(),
        has_rotation: rotation.is_some(),
        has_scale: scale.is_some(),
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
        ..Default::default()
    };

    for i in 0..count {
        if let Some(a) = translation {
            accessor_read_float(
                &doc.accessors[a],
                &doc.buffer_views,
                &doc.buffers,
                i,
                &mut instance.translation,
            );
        }
        if let Some(a) = rotation {
            accessor_read_float(
                &doc.accessors[a],
                &doc.buffer_views,
                &doc.buffers,
                i,
                &mut instance.rotation,
            );
        }
        if let Some(a) = scale {
            accessor_read_float(
                &doc.accessors[a],
                &doc.buffer_views,
                &doc.buffers,
                i,
                &mut instance.scale,
            );
        }

        let mut obj = Instance::default();
        node_transform_world_of(&instance, &doc.nodes, &mut obj.transform);

        obj.color = [1.0; 4];
        if let Some(a) = color {
            accessor_read_float(
                &doc.accessors[a],
                &doc.buffer_views,
                &doc.buffers,
                i,
                &mut obj.color,
            );
        }

        instances.push(obj);
    }
}

/// Associates nodes (and instances) with the meshes they reference.
pub fn parse_mesh_nodes(doc: &Document, meshes: &mut Vec<Mesh>, mesh_remap: &[MeshRange]) {
    for (ni, node) in doc.nodes.iter().enumerate() {
        let Some(mesh_index) = node.mesh else {
            continue;
        };
        let (start, end) = mesh_remap[mesh_index];

        for mi in start..end {
            let mut target = mi;
            if meshes[target].skin != node.skin
                && (!meshes[target].nodes.is_empty() || !meshes[target].instances.is_empty())
            {
                // the same mesh used with different skins: duplicate it (rare)
                let clone = meshes[target].clone();
                meshes.push(clone);
                target = meshes.len() - 1;
            }

            if node.has_mesh_gpu_instancing {
                meshes[target].scene = 0;
                let mut instances = std::mem::take(&mut meshes[target].instances);
                parse_mesh_instances(doc, &mut instances, ni);
                meshes[target].instances = instances;
            } else {
                meshes[target].skin = node.skin;
                meshes[target].nodes.push(ni);
            }
        }
    }

    // a mesh with no nodes and no instances is world-space-only and unused here
    for mesh in meshes.iter_mut() {
        if mesh.nodes.is_empty() && mesh.instances.is_empty() {
            mesh.streams.clear();
            mesh.indices.clear();
        }
    }
}

/// Lifts animations, keeping channels that have a target node.
pub fn parse_animations(doc: &Document) -> Vec<Animation> {
    let mut animations = Vec::with_capacity(doc.animations.len());

    for animation in &doc.animations {
        let mut result = Animation {
            name: animation.name.clone(),
            ..Default::default()
        };

        for channel in &animation.channels {
            let Some(node) = channel.target_node else {
                continue;
            };
            let Some(sampler_index) = channel.sampler else {
                continue;
            };
            let sampler = &animation.samplers[sampler_index];

            let components = if channel.target_path == AnimationPathType::Weights {
                doc.nodes[node]
                    .mesh
                    .map_or(1, |m| doc.meshes[m].primitives[0].targets.len())
            } else {
                1
            };

            let mut track = Track {
                node,
                path: channel.target_path,
                components,
                interpolation: sampler.interpolation,
                ..Default::default()
            };
            if let Some(input) = sampler.input {
                track.time = read_scalar(doc, &doc.accessors[input]);
            }
            if let Some(output) = sampler.output {
                track.data = read_attrs(doc, &doc.accessors[output]);
            }
            result.tracks.push(track);
        }

        if !result.tracks.is_empty() {
            animations.push(result);
        }
    }

    animations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cgltf::{load_buffers, parse};

    /// Standard base64 encoding for building `data:` buffer URIs in tests.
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

    /// Lifts a single indexed-triangle primitive and checks the mesh topology,
    /// index list, node link, and position stream.
    #[test]
    fn parse_meshes_lifts_a_triangle() {
        // a triangle: 3 vec3 positions (f32) followed by 3 u16 indices
        let positions = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut buffer = Vec::new();
        for p in positions {
            buffer.extend_from_slice(&p.to_le_bytes());
        }
        for idx in [0u16, 1, 2] {
            buffer.extend_from_slice(&idx.to_le_bytes());
        }

        let gltf = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "buffers": [ {{ "byteLength": {}, "uri": "data:application/octet-stream;base64,{}" }} ],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }}
                ],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "meshes": [ {{ "primitives": [ {{ "attributes": {{ "POSITION": 0 }}, "indices": 1 }} ] }} ],
                "nodes": [ {{ "mesh": 0 }} ]
            }}"#,
            buffer.len(),
            base64(&buffer),
        );

        let mut doc = parse(gltf.as_bytes()).unwrap();
        load_buffers(&mut doc, None).unwrap();
        let (mut meshes, remap) = parse_meshes(&doc);
        parse_mesh_nodes(&doc, &mut meshes, &remap);

        assert_eq!(meshes.len(), 1);
        let mesh = &meshes[0];
        assert_eq!(mesh.ty, PrimitiveType::Triangles);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_eq!(mesh.nodes, vec![0]);
        assert_eq!(mesh.streams.len(), 1);
        assert_eq!(mesh.streams[0].ty, AttributeType::Position);
        assert_eq!(
            mesh.streams[0].data,
            vec![
                Attr {
                    f: [0.0, 0.0, 0.0, 0.0]
                },
                Attr {
                    f: [1.0, 0.0, 0.0, 0.0]
                },
                Attr {
                    f: [0.0, 1.0, 0.0, 0.0]
                },
            ]
        );
    }

    /// Checks that `fixup_indices` expands a triangle strip into the expected
    /// triangle list with the correct winding.
    #[test]
    fn fixup_converts_triangle_strip() {
        let mut indices = vec![0, 1, 2, 3, 4];
        let mut ty = PrimitiveType::TriangleStrip;
        fixup_indices(&mut indices, &mut ty);
        assert_eq!(ty, PrimitiveType::Triangles);
        // strip [0,1,2,3,4] -> triangles (0,1,2), (2,1,3), (2,3,4)
        assert_eq!(indices, vec![0, 1, 2, 2, 1, 3, 2, 3, 4]);
    }
}
